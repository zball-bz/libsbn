// Same-input precision: v4's production PQ16 recipes on the operand words y-cruncher's FFTv4
// multiplied in the 2026-09-08 sweep (dumps case<c>_a.bin / case<c>_b.bin), at the same
// (bits, radix, complex length, balanced) shape. Every coefficient is observed before
// rounding (the envelope gate's hooks) and compared with the exact convolution of our
// codec's digits. Input: lines "case an bn radix nreal bits flag pattern" on stdin, the
// dump directory as argv[1]. Output: one JSON line per (case, recipe).
#include <cstddef>
static void observe_pairs(size_t limb, const double *o0, const double *o1);
static void observe_one(size_t k, double x);
#define PQ16_COEFFICIENT_OBSERVER ::observe_pairs
#define VX_COEFFICIENT_OBSERVER ::observe_one
#define RAC_COEFFICIENT_OBSERVER ::observe_one
#include "core/pq16.cpp"
#include "support/oracle.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using sbn4::core::pq16_shape;
using sbn4::core::pq16::Recipe;
std::vector<int64_t> exact;
std::vector<unsigned char> seen;
double worst_error = 0;
size_t bad = 0, out_of_range = 0;
void record(size_t k, double x) {
    if (k >= exact.size()) { ++out_of_range; return; }
    ++seen[k];
    const double e = std::isfinite(x) ? std::fabs(x - double(exact[k])) : INFINITY;
    if (e > worst_error) worst_error = e;
    bad += !(e < 0.5);
}
uint64_t digit(const uint64_t *a, size_t n, size_t j, unsigned B) {
    const size_t bit = j * B, k = bit / 64;
    const unsigned s = bit % 64;
    if (k >= n) return 0;
    uint64_t v = a[k] >> s;
    if (s && k + 1 < n) v |= a[k + 1] << (64 - s);
    return v & ((uint64_t(1) << B) - 1);
}
std::vector<int64_t> digits(const uint64_t *a, size_t n, unsigned B, bool balanced) {
    const size_t L = (64 * n + B - 1) / B;
    std::vector<int64_t> e(L);
    int64_t prev = 0;
    for (size_t i = 0; i < L; ++i) {
        const int64_t d = int64_t(digit(a, n, i, B));
        if (!balanced) { e[i] = d; continue; }
        const int64_t t = d >> (B - 1);
        e[i] = d - (t << B) + prev;
        prev = t;
    }
    if (balanced && prev) e.push_back(prev);
    return e;
}
std::vector<uint64_t> load(const char *dir, unsigned c, const char *tag, size_t n) {
    char path[1024];
    std::snprintf(path, sizeof path, "%s/case%u_%s.bin", dir, c, tag);
    std::vector<uint64_t> v(n);
    FILE *f = std::fopen(path, "rb");
    if (!f || std::fread(v.data(), 8, n, f) != n) { std::fprintf(stderr, "read %s\n", path); std::exit(2); }
    std::fclose(f);
    return v;
}
const char *recipe_name(Recipe r) { return r == Recipe::PfaPQ ? "pfa" : r == Recipe::CooleyTukeyPQ ? "ct" : "rac"; }
}  // namespace

static void observe_pairs(size_t limb, const double *o0, const double *o1) {
    for (unsigned t = 0; t < 2; ++t)
        for (unsigned lane = 0; lane < 8; ++lane)
            for (unsigned part = 0; part < 2; ++part) record(4 * limb + 16 * t + 2 * lane + part, (t ? o1 : o0)[8 * part + lane]);
}
static void observe_one(size_t k, double x) { record(k, x); }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    unsigned c, radix, bits, flag, pattern;
    size_t an, bn, nreal;
    while (std::scanf("%u %zu %zu %u %zu %u %u %u", &c, &an, &bn, &radix, &nreal, &bits, &flag, &pattern) == 8) {
        const auto a = load(argv[1], c, "a", an), b = load(argv[1], c, "b", bn);
        const uint32_t N = uint32_t(nreal / 2);
        for (Recipe rc : {Recipe::PfaPQ, Recipe::CooleyTukeyPQ, Recipe::RightAngle}) {
            pq16_shape s{N, N / radix, radix, false, rc, bits, flag != 0};
            if (!sbn4::core::pq16::supported(s, an, bn, 1)) continue;
            const auto da = digits(a.data(), an, bits, s.balanced), db = digits(b.data(), bn, bits, s.balanced);
            exact.assign(2 * size_t(N), 0);
            std::vector<int64_t> conv(da.size() + db.size() - 1);
            oracle::convolve(da.data(), da.size(), db.data(), db.size(), conv.data());
            for (size_t k = 0; k < conv.size() && k < exact.size(); ++k) exact[k] = conv[k];
            seen.assign(exact.size(), 0);
            worst_error = 0;
            bad = out_of_range = 0;
            const size_t tb = sbn4::core::pq16_table_bytes(s) + 4096, sb = sbn4::core::pq16_scratch_bytes(s, an, bn);
            void *tmem = std::aligned_alloc(4096, (tb + 4095) / 4096 * 4096), *smem = std::aligned_alloc(4096, (sb + 4095) / 4096 * 4096);
            sbn4::frame tf(tmem, tb);
            const auto *t = sbn4::core::pq16_prepare(tf, s);
            std::vector<uint64_t> r(an + bn);
            sbn4::core::mul_pq16(r.data(), a.data(), an, b.data(), bn, *t, smem, sb);
            std::free(tmem);
            std::free(smem);
            size_t missing = 0;
            for (auto v : seen) missing += v != 1;
            uint64_t state = c * 7919 + an;
            const bool equal = oracle::product_matches(a.data(), an, b.data(), bn, r.data(), an + bn, 2, state);
            std::printf("{\"case\":%u,\"recipe\":\"%s\",\"bits\":%u,\"M\":%u,\"N\":%u,\"balanced\":%s,\"an\":%zu,\"pattern\":%u,"
                        "\"max_error\":%.17g,\"bad\":%zu,\"missing\":%zu,\"extra\":%zu,\"equal\":%s}\n",
                        c, recipe_name(rc), bits, radix, N, flag ? "true" : "false", an, pattern, worst_error, bad, missing,
                        out_of_range, equal ? "true" : "false");
            std::fflush(stdout);
        }
    }
    return 0;
}
