// Small-product kernels by shape: GMP 6.3.0 mpn_mul_basecase (zen3 build: coreibwl) against
// libsbn v4's kernels and candidate loop kernels (cand.S, symbols cand<P>_mul_<N> as the rows
// kernels: rp, ap (an = N limbs), bp, bn; an >= bn). Hot, 16 operand sets in turn; per shape the
// arms interleaved in 9 rounds of about 20 us; ns = median. Also the core clock (a chain of
// dependent adds, 1 cycle each). NDJSON for bh run.
#include "core/word.hpp"
#include <gmp.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>

extern "C" {
void __gmpn_mul_basecase(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t);
#define C(P, N) void cand##P##_mul_##N(uint64_t *, const uint64_t *, const uint64_t *, uint64_t);
#define CS(P) C(P, 1) C(P, 2) C(P, 3) C(P, 4) C(P, 5) C(P, 6) C(P, 7) C(P, 8)
CS(0) CS(1) CS(2) CS(3) CS(4)
#undef CS
#undef C
}

namespace {
using limb = uint64_t;
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
uint64_t state = 0x9e3779b97f4a7c15ull;
uint64_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}
using cand_fn = void (*)(limb *, const limb *, const limb *, uint64_t);
#define T(P) {nullptr, cand##P##_mul_1, cand##P##_mul_2, cand##P##_mul_3, cand##P##_mul_4, \
              cand##P##_mul_5, cand##P##_mul_6, cand##P##_mul_7, cand##P##_mul_8}
const cand_fn cand[5][9] = {T(0), T(1), T(2), T(3), T(4)};
#undef T
size_t an, bn;
std::vector<limb> A, B, R;
enum Arm { gmp, cur, c0, c1, c2, c3, c4, NARM };
const char *name[] = {"gmp", "cur", "c0", "c1", "c2", "c3", "c4"};

template <Arm X> void run(size_t count) {
    for (size_t c = 0; c < count; ++c) {
        const unsigned i = unsigned(c & 15);
        limb *r = R.data() + i * 32;
        const limb *a = A.data() + i * 16, *b = B.data() + i * 16;
        if constexpr (X == gmp) __gmpn_mul_basecase(r, a, mp_size_t(an), b, mp_size_t(bn));
        else if constexpr (X == cur) {
            if (an <= 8) sbn4::core::mul_small[sbn4::core::small_index(an, bn)](r, a, b, bn);
            else sbn4_mul_basecase_le16(r, a, an, b, bn);
        } else cand[X - c0][an](r, a, b, bn);
    }
}

double ghz() {
    const int iters = 100000;
    uint64_t x = 0;
    const double t0 = now_ns();
    for (int i = 0; i < iters; ++i) asm volatile(".rept 200\n\taddq $1, %0\n\t.endr" : "+r"(x));
    return 200.0 * iters / (now_ns() - t0);
}

void point() {
    using fn = void (*)(size_t);
    const fn f[NARM] = {run<gmp>, run<cur>, run<c0>, run<c1>, run<c2>, run<c3>, run<c4>};
    const bool have[NARM] = {true, true, an <= 8, an <= 8, an <= 8, an <= 8, an <= 8};
    size_t k[NARM] = {};
    for (int x = 0; x < NARM; ++x) {
        if (!have[x]) continue;
        double t0 = now_ns();
        size_t w = 0;
        while (now_ns() - t0 < 1e5) { f[x](16); w += 16; }
        k[x] = std::max<size_t>(16, size_t(2e4 / std::max((now_ns() - t0) / double(w), 0.5)) / 16 * 16);
    }
    std::vector<double> reps[NARM];
    for (int round = 0; round < 9; ++round)
        for (int j = 0; j < NARM; ++j) {
            const int x = (round + j) % NARM;
            if (!have[x]) continue;
            const double s = now_ns();
            f[x](k[x]);
            reps[x].push_back((now_ns() - s) / double(k[x]));
        }
    for (int x = 0; x < NARM; ++x) {
        if (!have[x]) continue;
        std::vector<double> s = reps[x];
        std::sort(s.begin(), s.end());
        std::printf("{\"t\":\"m\",\"s\":\"mul.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"mulk\",\"lib\":\"%s\",\"ver\":\"%s\"},"
                    "\"x\":[%zu,%zu],\"ns\":%.4f,\"clk\":\"wall\",\"k\":%zu,\"reps\":[",
                    name[x], x == gmp ? "gmp" : "libsbn", name[x], an, bn, s[4], k[x]);
        for (size_t i = 0; i < reps[x].size(); ++i) std::printf("%s%.4f", i ? "," : "", reps[x][i]);
        std::printf("]}\n");
    }
}
}  // namespace

int main() {
    std::printf("{\"t\":\"run\",\"bench\":\"mulshape\",\"harness\":\"mulshape-1\",\"dims\":[\"an\",\"bn\"],\"units\":{},"
                "\"modes\":{\"hot\":\"16 operand sets in turn; per shape the arms interleaved in 9 rounds of about "
                "20 us; median ns per call\"}}\n");
    A.resize(256);
    B.resize(256);
    R.resize(16 * 32 + 8);
    for (auto &x : A) x = next();
    for (auto &x : B) x = next();
    const double g0 = ghz();
    std::vector<limb> ref(34), got(34);
    for (an = 1; an <= 16; ++an)
        for (bn = 1; bn <= an; ++bn) {
            // Every arm once against GMP's product.
            __gmpn_mul_basecase(ref.data(), A.data(), mp_size_t(an), B.data(), mp_size_t(bn));
            for (int x = 1; x < NARM; ++x) {
                if (x >= c0 && an > 8) continue;
                std::fill(got.begin(), got.end(), 0x5555);
                if (x == cur) {
                    if (an <= 8) sbn4::core::mul_small[sbn4::core::small_index(an, bn)](got.data(), A.data(), B.data(), bn);
                    else sbn4_mul_basecase_le16(got.data(), A.data(), an, B.data(), bn);
                } else cand[x - c0][an](got.data(), A.data(), B.data(), bn);
                if (std::memcmp(ref.data(), got.data(), 8 * (an + bn)) || got[an + bn] != 0x5555) {
                    std::fprintf(stderr, "mulshape: %s %zu x %zu wrong\n", name[x], an, bn);
                    return 1;
                }
            }
            point();
        }
    const double g1 = ghz();
    std::printf("{\"t\":\"m\",\"s\":\"clock\",\"mode\":\"hot\",\"a\":{\"op\":\"clock\",\"lib\":\"cpu\",\"ver\":\"ghz\"},"
                "\"x\":[0,0],\"ns\":%.4f,\"clk\":\"wall\",\"k\":1,\"reps\":[%.4f,%.4f]}\n", (g0 + g1) / 2, g0, g1);
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
