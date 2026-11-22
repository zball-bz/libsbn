// SPDX-License-Identifier: LGPL-3.0-or-later
// PQ16 numerical envelope (contract 03: worst-case empirical). The production PQ16 unit is
// compiled here with its coefficient observers enabled, so every coefficient is seen just
// before rounding and compared with the exact convolution of the codec's digits (an
// independent NTT, tests/support/oracle.cpp). For each candidate shape the operands are
// v3's twelve adversarial patterns at the capacity-limited lengths of that shape.
//
//   pq16_envelope --sweep [first last]  every candidate shape; one JSON line per run
//   pq16_envelope --shapes              the candidate shapes, one per line
//   pq16_envelope --grid [first last]   the codec curves: n x n on the 1/16-octave grid 128..57344
//                                       (indices first..last), per digit width 16..20, unsigned and
//                                       balanced, radix and recipe the smallest shape the code supports
//                                       (admitted or not; bench/ndjson/pq16shape.cpp codec mode times them)
//   pq16_envelope --cyclic [first last] the minus ring (folding) of every admitted shape that has
//                                       one (indices into src/gen/znver5/pq16_envelope.hpp): totals from
//                                       2/64 below the ring to 32/64 above it in steps of 1/64 ring,
//                                       split evenly and as (ring, rest); stops after the first total
//                                       with a failing run. One JSON line per run.
//   pq16_envelope --cyclic-rest [first last] the minus ring with the long operand a full ring (the middle product's
//                                       fold: a reduced mod the ring) and the short one rest = j ring / 64 limbs,
//                                       j = 1 .. 48; stops after the first rest with a failing run (2026-10-25)
//   pq16_envelope --worst               every admitted shape and fold range on its recorded worst run:
//                                       one JSON line each with the recorded and the current error
//                                       (a quick look at a kernel change before the full sweeps)
//   pq16_envelope                       gate: the admitted shapes (src/gen/znver5/pq16_envelope.hpp)
//                                       on their worst recorded patterns, then the fold ranges
//                                       (src/gen/znver5/pq16_fold.hpp) on theirs, within 5 s
// Admission rule: worst error < 0.25 over every run of the shape (v3's rule, applied strictly).
#include <algorithm>
#include <cstddef>
static void observe_pairs(size_t limb, const double *o0, const double *o1);
static void observe_one(size_t k, double x);
#define PQ16_COEFFICIENT_OBSERVER ::observe_pairs
#define VX_COEFFICIENT_OBSERVER ::observe_one
#include "core/pq16/avx512/pq16.cpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "gen/znver5/pq16_fold.hpp"
#include "gen/znver5/pq16_rest.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <tuple>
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

uint64_t xorshift = 0x382a79e1be224411ull;
uint64_t random_word() {
    xorshift ^= xorshift << 13;
    xorshift ^= xorshift >> 7;
    xorshift ^= xorshift << 17;
    return xorshift;
}

// v3's adversarial patterns (research gate_signed.cpp and tests/native/pq16_balanced.cpp).
void fill(uint64_t *p, size_t len, unsigned pattern, unsigned B) {
    std::memset(p, 0, len * 8);
    const size_t nd = (64 * len) / B;
    const uint64_t half = uint64_t(1) << (B - 1), max = (uint64_t(1) << B) - 1;
    auto put = [&](size_t j, uint64_t d) {
        const size_t bit = j * B, k = bit / 64;
        const unsigned s = bit % 64;
        p[k] |= d << s;
        if (s + B > 64 && k + 1 < len) p[k + 1] |= d >> (64 - s);
    };
    switch (pattern) {
    case 0: for (size_t j = 0; j < len; ++j) p[j] = UINT64_MAX; break;
    case 1: for (size_t j = 0; j < len; ++j) p[j] = random_word(); break;
    case 2: for (size_t j = 0; j < len; ++j) p[j] = (j & 1) ? 0 : UINT64_MAX; break;
    case 3: p[0] = UINT64_MAX; p[len - 1] = UINT64_MAX; break;
    case 4: for (size_t j = 0; j < len / 2; ++j) p[j] = UINT64_MAX; break;
    case 5: for (size_t j = 0; j < len; ++j) p[j] = 0x8000800080008000ull; break;
    case 6: for (size_t j = 0; j < nd; ++j) put(j, (j & 1) ? half - 1 : half); break;
    case 7: for (size_t j = 0; j < nd; ++j) put(j, half); break;
    case 8: for (size_t j = 0; j < nd; ++j) put(j, half - 1); break;
    case 9: for (size_t j = 0; j < nd; ++j) put(j, ((j / 5) & 1) ? half - 1 : half); break;
    case 10: for (size_t j = 0; j < nd; ++j) put(j, (random_word() & 1) ? half - 1 : half); break;
    default: for (size_t j = 0; j < nd; ++j) put(j, max); break;
    }
}

uint64_t digit(const uint64_t *a, size_t n, size_t j, unsigned B) {
    const size_t bit = j * B, k = bit / 64;
    const unsigned s = bit % 64;
    if (k >= n) return 0;
    uint64_t v = a[k] >> s;
    if (s && k + 1 < n) v |= a[k + 1] << (64 - s);
    return v & ((uint64_t(1) << B) - 1);
}

// The codec's digit sequence: unsigned B-bit digits, or locally balanced digits
// e_i = d_i - (t_i << B) + t_{i-1}, t_i = d_i >> (B-1), with the final carry digit.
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

struct run_result {
    double worst;
    size_t bad, missing, extra;
    bool equal;
};

run_result run(pq16_shape s, size_t an, size_t bn, unsigned pattern) {
    std::vector<uint64_t> a(an), b(bn), r(an + bn);
    fill(a.data(), an, pattern, s.bits);
    fill(b.data(), bn, pattern, s.bits);
    const auto da = digits(a.data(), an, s.bits, s.balanced), db = digits(b.data(), bn, s.bits, s.balanced);
    exact.assign(2 * size_t(s.nfull), 0);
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
    sbn4::core::mul_pq16(r.data(), a.data(), an, b.data(), bn, *t, smem, sb);
    std::free(tmem);
    std::free(smem);
    size_t missing = 0;
    for (auto v : seen) missing += v != 1;
    uint64_t state = pattern * 7919 + an;
    const bool equal = oracle::product_matches(a.data(), an, b.data(), bn, r.data(), an + bn, 2, state);
    return {worst_error, bad, missing, out_of_range, equal};
}

// The ring value of signed digit coefficients at weight 2^(B k), mod 2^(64 r) - 1, canonical.
std::vector<uint64_t> ring_value(const std::vector<int64_t> &c, unsigned B, size_t r) {
    std::vector<__int128> acc(r, 0);
    for (size_t k = 0; k < c.size(); ++k) {
        const size_t bit = k * B;
        acc[bit / 64] += __int128(c[k]) << (bit % 64);   // |c| < 2^58: below 2^125 summed
    }
    std::vector<uint64_t> v(r);
    __int128 carry = 0;
    for (size_t i = 0; i < r; ++i) {
        const __int128 x = acc[i] + carry;
        v[i] = uint64_t(x);
        carry = x >> 64;
    }
    while (carry)   // 2^(64r) = 1 in the ring
        for (size_t i = 0; i < r && carry; ++i) {
            const __int128 x = __int128(v[i]) + carry;
            v[i] = uint64_t(x);
            carry = x >> 64;
        }
    bool all = true;
    for (uint64_t x : v) all &= x == UINT64_MAX;
    if (all) std::fill(v.begin(), v.end(), 0);
    return v;
}

// The limb sum mod 2^64 - 1 (which divides every ring modulus 2^(64r) - 1): a check that does
// not depend on the codec's digits.
uint64_t mod_ones(const uint64_t *a, size_t n) {
    unsigned __int128 s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i];
    while (s >> 64) s = (s & UINT64_MAX) + (s >> 64);
    return uint64_t(s) == UINT64_MAX ? 0 : uint64_t(s);
}

run_result run_cyclic(pq16_shape s, size_t an, size_t bn, unsigned pattern) {
    const size_t r = sbn4::core::pq16_ring_limbs(s), D = 2 * size_t(s.nfull);
    std::vector<uint64_t> a(an), b(bn), out(r);
    fill(a.data(), an, pattern, s.bits);
    fill(b.data(), bn, pattern, s.bits);
    auto da = digits(a.data(), an, s.bits, s.balanced), db = digits(b.data(), bn, s.bits, s.balanced);
    for (auto *d : {&da, &db}) {   // a full-ring balanced operand's carry digit sits at D: x^D = 1
        for (size_t k = D; k < d->size(); ++k) (*d)[k % D] += (*d)[k];
        if (d->size() > D) d->resize(D);
    }
    std::vector<int64_t> conv(da.size() + db.size() - 1);
    oracle::convolve(da.data(), da.size(), db.data(), db.size(), conv.data());
    exact.assign(D, 0);
    for (size_t k = 0; k < conv.size(); ++k) exact[k % D] += conv[k];
    seen.assign(exact.size(), 0);
    worst_error = 0;
    bad = out_of_range = 0;
    const size_t tb = sbn4::core::pq16_table_bytes(s) + 4096, sb = sbn4::core::pq16_cyclic_scratch_bytes(s);
    void *tmem = std::aligned_alloc(4096, (tb + 4095) / 4096 * 4096), *smem = std::aligned_alloc(4096, (sb + 4095) / 4096 * 4096);
    sbn4::frame tf(tmem, tb);
    const auto *t = sbn4::core::pq16_prepare(tf, s);
    sbn4::core::mul_pq16_cyclic(out.data(), a.data(), an, b.data(), bn, *t, smem, sb);
    std::free(tmem);
    std::free(smem);
    size_t missing = 0;
    for (auto v : seen) missing += v != 1;
    const unsigned __int128 ab = (unsigned __int128)mod_ones(a.data(), an) * mod_ones(b.data(), bn);
    const uint64_t want = mod_ones(reinterpret_cast<const uint64_t *>(&ab), 2);
    const bool equal = ring_value(exact, s.bits, r) == out && mod_ones(out.data(), r) == want;
    return {worst_error, bad, missing, out_of_range, equal};
}

const char *recipe_name(Recipe r) { return r == Recipe::PfaPQ ? "pfa" : "ct"; }

// The lengths of a shape, each kept only if the shape supports it: per-operand capacity and one
// and two limbs short, the exact capacity with complete top digits, the unbalanced 2an-1 x 1,
// and (2026-10-20) every balanced total on the 1/32-octave grid over the upper half of the
// capacity, the range where the shape is the smallest of its radix. The error is not largest at
// capacity: the codec curves (--grid) found 84 admitted shapes with a larger error at a shorter
// length, three of them at 0.25.
std::vector<std::pair<size_t, size_t>> lengths(pq16_shape s) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t N = s.nfull, B = s.bits;
    size_t cap;
    if (s.balanced) cap = (N * B / 32) / 2;
    else if (B == 16) cap = N / 4;
    else cap = N * B / 64;
    auto add = [&](size_t an, size_t bn) {
        if (an && bn && sbn4::core::pq16::supported(s, an, bn, 1)) out.push_back({an, bn});
    };
    for (size_t trim : {0, 1, 2}) add(cap - trim, cap - trim);
    if (s.balanced) {
        const size_t step = B / std::gcd(B, size_t(64));
        size_t ac = (cap / step) * step;
        while (ac && 2 * ((64 * ac) / B) + 2 > 2 * N) ac -= step;
        add(ac, ac);
    }
    add(2 * cap - 1, 1);
    add(2 * cap - 3, 1);
    for (unsigned j = 0; j <= 32; ++j) {
        const size_t total = size_t(std::llround(double(cap) * std::exp2(j / 32.0)));
        add(total - total / 2, total / 2);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Every shape any family can give for a total in the M band (an+bn <= 65536), as long as
// v3's own caps accept it there: the superset of what the rule can choose.
std::vector<pq16_shape> candidates() {
    using F = sbn4::core::pq16_family;
    std::vector<F> fams{F{true, 16, 0, 0}};
    for (uint8_t b = 16; b <= 20; ++b)
        for (uint8_t m : {1, 3, 5, 7})
            for (uint8_t v = 0; v <= 5; ++v) fams.push_back(F{false, b, m, v});
    for (uint8_t m : {3, 5, 7}) {
        fams.push_back(F{false, 16, m, 6});
        fams.push_back(F{false, 16, m, 7});
    }
    std::set<std::tuple<unsigned, unsigned, unsigned, unsigned, unsigned, bool, bool>> keys;
    std::vector<pq16_shape> out;
    for (const F &f : fams)
        for (uint64_t t = 256; t <= 65536; t += 1 + t / 1024)
            for (int split = 0; split < 2; ++split) {
                const uint64_t an = split ? (2 * t) / 3 : t - t / 2, bn = t - an;
                const pq16_shape s = sbn4::core::pq16_shape_of(f, an, bn);
                if (!s.nfull || !sbn4::core::pq16::supported(s, an, bn, 1)) continue;
                const auto key = std::make_tuple(s.nfull, s.branch, s.radix, unsigned(s.recipe), s.bits, s.balanced, s.centered);
                if (keys.insert(key).second) out.push_back(s);
            }
    return out;
}

void print_shape(pq16_shape s) {
    std::printf("\"recipe\":\"%s\",\"bits\":%u,\"M\":%u,\"branch\":%u,\"N\":%u,\"balanced\":%s,\"centered\":%s",
                recipe_name(s.recipe), s.bits, s.radix, s.branch, s.nfull, s.balanced ? "true" : "false",
                s.centered ? "true" : "false");
}

int sweep(size_t first, size_t last) {
    const auto shapes = candidates();
    for (size_t i = first; i < shapes.size() && i <= last; ++i) {
        const pq16_shape s = shapes[i];
        if (s.centered) {   // the centered emit has no coefficient observer: no evidence possible
            std::printf("{\"shape\":%zu,", i);
            print_shape(s);
            std::printf(",\"skip\":\"centered emit has no coefficient observer\"}\n");
            continue;
        }
        for (const auto &[an, bn] : lengths(s))
            for (unsigned p = 0; p < 12; ++p) {
                const run_result r = run(s, an, bn, p);
                std::printf("{\"shape\":%zu,", i);
                print_shape(s);
                std::printf(",\"an\":%zu,\"bn\":%zu,\"pattern\":%u,\"max_error\":%.17g,\"bad\":%zu,\"missing\":%zu,"
                            "\"extra\":%zu,\"equal\":%s}\n",
                            an, bn, p, r.worst, r.bad, r.missing, r.extra, r.equal ? "true" : "false");
                std::fflush(stdout);
            }
    }
    return 0;
}

// The fold lengths of a shape's minus ring: totals ring + j ring / 64, j = -2 .. 16, split evenly
// (the largest coefficients and norms) and as (ring, rest) (an operand reduced mod the ring).
std::vector<std::pair<size_t, size_t>> cyclic_lengths(pq16_shape s, size_t total) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t r = sbn4::core::pq16_ring_limbs(s);
    auto add = [&](size_t an, size_t bn) {
        if (an && bn && sbn4::core::pq16_cyclic_code_supported(s, an, bn)) out.push_back({an, bn});
    };
    add(total - total / 2, total / 2);
    if (total > r) add(r, total - r);
    return out;
}

int cyclic(size_t first, size_t last) {
    for (size_t i = first; i < sbn4::gen::pq16_envelope_count && i <= last; ++i) {
        const auto &w = sbn4::gen::pq16_envelope_worst[i];
        const pq16_shape s{w.nfull, w.branch, w.radix, false, Recipe(w.recipe), w.bits, w.balanced};
        if (!sbn4::core::pq16_cyclic_code_supported(s, 1, 1)) continue;
        const size_t r = sbn4::core::pq16_ring_limbs(s);
        for (int j = -2; j <= 32; ++j) {
            const size_t total = size_t(int64_t(r) + j * int64_t(r) / 64);
            bool failed = false;
            for (const auto &[an, bn] : cyclic_lengths(s, total))
                for (unsigned p = 0; p < 12; ++p) {
                    const run_result x = run_cyclic(s, an, bn, p);
                    failed |= !(x.worst < 0.25 && x.equal && !x.missing && !x.extra && !x.bad);
                    std::printf("{\"shape\":%zu,", i);
                    print_shape(s);
                    std::printf(",\"ring\":%zu,\"total\":%zu,\"an\":%zu,\"bn\":%zu,\"pattern\":%u,\"max_error\":%.17g,"
                                "\"bad\":%zu,\"missing\":%zu,\"extra\":%zu,\"equal\":%s}\n",
                                r, total, an, bn, p, x.worst, x.bad, x.missing, x.extra, x.equal ? "true" : "false");
                    std::fflush(stdout);
                }
            if (failed) break;
        }
    }
    return 0;
}

// The random patterns of a (ring, rest) run start from a seed of the run itself (not the process's history), so the
// gate re-runs a recorded worst run exactly.
uint64_t rest_seed(const pq16_shape &s, size_t bn, unsigned pattern) {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (uint64_t v : {uint64_t(s.nfull), uint64_t(s.radix), uint64_t(s.recipe), uint64_t(s.bits), uint64_t(s.balanced), uint64_t(bn),
                       uint64_t(pattern)})
        h = (h ^ v) * 0x100000001b3ull + 0x632be59bd9b4e019ull;
    return h | 1;
}

// The (ring, rest) split alone past the fold sweep's half ring (the middle product's fold, plan/mulmid.cpp: the long
// operand reduced to a full ring, the short one up to about 2/3 of it): rest = j ring / 64, j = 1 .. 48.
int cyclic_rest(size_t first, size_t last) {
    for (size_t i = first; i < sbn4::gen::pq16_envelope_count && i <= last; ++i) {
        const auto &w = sbn4::gen::pq16_envelope_worst[i];
        const pq16_shape s{w.nfull, w.branch, w.radix, false, Recipe(w.recipe), w.bits, w.balanced};
        if (!sbn4::core::pq16_cyclic_code_supported(s, 1, 1)) continue;
        const size_t r = sbn4::core::pq16_ring_limbs(s);
        for (int j = 1; j <= 48; ++j) {
            const size_t rest = size_t(j) * r / 64;
            if (!rest || !sbn4::core::pq16_cyclic_code_supported(s, r, rest)) continue;
            bool failed = false;
            for (unsigned p = 0; p < 12; ++p) {
                xorshift = rest_seed(s, rest, p);
                const run_result x = run_cyclic(s, r, rest, p);
                failed |= !(x.worst < 0.25 && x.equal && !x.missing && !x.extra && !x.bad);
                std::printf("{\"shape\":%zu,", i);
                print_shape(s);
                std::printf(",\"ring\":%zu,\"total\":%zu,\"an\":%zu,\"bn\":%zu,\"pattern\":%u,\"max_error\":%.17g,"
                            "\"bad\":%zu,\"missing\":%zu,\"extra\":%zu,\"equal\":%s}\n",
                            r, r + rest, r, rest, p, x.worst, x.bad, x.missing, x.extra, x.equal ? "true" : "false");
                std::fflush(stdout);
            }
            if (failed) break;
        }
    }
    return 0;
}

// The codec curves' shapes (bench/ndjson/pq16shape.cpp codec_shapes(), the same enumeration).
std::vector<pq16_shape> codec_shapes(size_t n) {
    std::vector<pq16_shape> out;
    for (unsigned bits = 16; bits <= 20; ++bits)
        for (bool bal : {false, true})
            for (unsigned m : {1u, 3u, 5u, 7u})
                for (Recipe r : {Recipe::PfaPQ, Recipe::CooleyTukeyPQ})
                    for (unsigned b = 64; b <= (1u << 18); b *= 2) {
                        const pq16_shape s{m * b, b, m, false, r, bits, bal};
                        if (sbn4::core::pq16::supported(s, n, n, 1)) { out.push_back(s); break; }
                    }
    return out;
}

int grid(size_t first, size_t last) {
    std::vector<size_t> g;
    for (unsigned j = 0;; ++j) {
        const size_t n = size_t(std::llround(128 * std::exp2(j / 16.0)));
        if (n > 57344) break;
        if (g.empty() || g.back() != n) g.push_back(n);
    }
    if (g.back() != 57344) g.push_back(57344);
    for (size_t i = first; i < g.size() && i <= last; ++i)
        for (const auto &s : codec_shapes(g[i]))
            for (unsigned p = 0; p < 12; ++p) {
                const run_result r = run(s, g[i], g[i], p);
                std::printf("{\"n\":%zu,", g[i]);
                print_shape(s);
                std::printf(",\"pattern\":%u,\"max_error\":%.17g,\"bad\":%zu,\"missing\":%zu,\"extra\":%zu,\"equal\":%s}\n", p,
                            r.worst, r.bad, r.missing, r.extra, r.equal ? "true" : "false");
                std::fflush(stdout);
            }
    return 0;
}

}  // namespace

static void observe_pairs(size_t limb, const double *o0, const double *o1) {
    for (unsigned t = 0; t < 2; ++t)
        for (unsigned lane = 0; lane < 8; ++lane)
            for (unsigned part = 0; part < 2; ++part) record(4 * limb + 16 * t + 2 * lane + part, (t ? o1 : o0)[8 * part + lane]);
}
static void observe_one(size_t k, double x) { record(k, x); }

// The constant-initialized leaf and head roots equal what v3 built per plan with pq16_root at
// run time (hardware extended precision); the head roots for every branch.
static void check_fixed() {
    using namespace sbn4::core::pq16;
    pq16_consts r{};
    pq16_twcv(r.l32w, 0, 1, 32);
    pq16_twcv(r.l32w + 16, 0, 2, 32);
    pq16_twcv(r.l32w + 32, 0, 3, 32);
    for (unsigned s = 1; s < 8; ++s) pq16_twcv(r.l64t + 16 * (s - 1), 0, ((s & 1) << 2) | (s & 2) | (s >> 2), 64);
    for (unsigned t = 0; t < 4; ++t) {
        pq16_twcv(r.l128w + 48 * t, 8 * t, 1, 128);
        pq16_twcv(r.l128w + 48 * t + 16, 8 * t, 2, 128);
        pq16_twcv(r.l128w + 48 * t + 32, 8 * t, 3, 128);
    }
    CHECK(!std::memcmp(r.l32w, pq16_fixed.l32w, sizeof r.l32w));
    CHECK(!std::memcmp(r.l64t, pq16_fixed.l64t, sizeof r.l64t));
    CHECK(!std::memcmp(r.l128w, pq16_fixed.l128w, sizeof r.l128w));
    for (unsigned lg = 6; lg <= 19; ++lg) {
        for (uint32_t p = 0; p < 8; ++p) pq16_root(r.gh0 + p, r.gh0 + 8 + p, pq16_bitrev(p >> 2, lg - 2), uint64_t(1) << lg);
        CHECK_MSG(!std::memcmp(r.gh0, pq16_fixed.gh0, sizeof r.gh0), "head roots differ at branch 2^%u", lg);
    }
}

int main(int argc, char **argv) {
    if (argc >= 2 && !std::strcmp(argv[1], "--shapes")) {
        size_t i = 0;
        for (const auto &s : candidates()) {
            std::printf("{\"shape\":%zu,", i++);
            print_shape(s);
            std::printf("}\n");
        }
        return 0;
    }
    if (argc >= 2 && !std::strcmp(argv[1], "--grid"))
        return grid(argc >= 3 ? std::strtoull(argv[2], nullptr, 10) : 0, argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : SIZE_MAX);
    if (argc >= 2 && !std::strcmp(argv[1], "--cyclic-rest"))
        return cyclic_rest(argc >= 3 ? std::strtoull(argv[2], nullptr, 10) : 0, argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : SIZE_MAX);
    if (argc >= 2 && !std::strcmp(argv[1], "--cyclic"))
        return cyclic(argc >= 3 ? std::strtoull(argv[2], nullptr, 10) : 0, argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : SIZE_MAX);
    if (argc >= 2 && !std::strcmp(argv[1], "--sweep"))
        return sweep(argc >= 3 ? std::strtoull(argv[2], nullptr, 10) : 0,
                     argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : SIZE_MAX);
    if (argc >= 2 && !std::strcmp(argv[1], "--worst")) {
        for (unsigned i = 0; i < sbn4::gen::pq16_envelope_count; ++i) {
            const auto &w = sbn4::gen::pq16_envelope_worst[i];
            pq16_shape s{w.nfull, w.branch, w.radix, false, Recipe(w.recipe), w.bits, w.balanced};
            const run_result r = run(s, w.an, w.bn, w.pattern);
            std::printf("{\"kind\":\"linear\",\"N\":%u,\"M\":%u,\"recipe\":%u,\"bits\":%u,\"balanced\":%s,\"an\":%llu,"
                        "\"bn\":%llu,\"pattern\":%u,\"recorded\":%.17g,\"now\":%.17g,\"ok\":%s}\n",
                        w.nfull, w.radix, w.recipe, w.bits, w.balanced ? "true" : "false", (unsigned long long)w.an,
                        (unsigned long long)w.bn, w.pattern, w.max_error, r.worst,
                        r.equal && !r.missing && !r.extra && !r.bad ? "true" : "false");
        }
        for (unsigned i = 0; i < sbn4::gen::pq16_fold_count; ++i) {
            const auto &w = sbn4::gen::pq16_fold_worst[i];
            pq16_shape s{w.nfull, w.branch, w.radix, false, Recipe(w.recipe), w.bits, w.balanced};
            const run_result r = run_cyclic(s, w.an, w.bn, w.pattern);
            std::printf("{\"kind\":\"fold\",\"N\":%u,\"M\":%u,\"recipe\":%u,\"bits\":%u,\"balanced\":%s,\"an\":%llu,"
                        "\"bn\":%llu,\"pattern\":%u,\"recorded\":%.17g,\"now\":%.17g,\"ok\":%s}\n",
                        w.nfull, w.radix, w.recipe, w.bits, w.balanced ? "true" : "false", (unsigned long long)w.an,
                        (unsigned long long)w.bn, w.pattern, w.max_error, r.worst,
                        r.equal && !r.missing && !r.extra && !r.bad ? "true" : "false");
        }
        return 0;
    }
    // Gate: each admitted shape on its recorded worst pattern and length, plus all-max at capacity, within 5 s (the
    // subset that fits); `extended` (config/extended.json, contract 03 "最坏输入集"): the whole set, no cutoff.
    const bool full = argc >= 2 && !std::strcmp(argv[1], "extended");
    const double t0 = gate::seconds();
    auto in_time = [&](double limit) { return full || gate::seconds() - t0 <= limit; };
    check_fixed();
    size_t runs = 0;
    for (unsigned i = 0; i < sbn4::gen::pq16_envelope_count; ++i) {
        const auto &w = sbn4::gen::pq16_envelope_worst[i];
        pq16_shape s{w.nfull, w.branch, w.radix, false, Recipe(w.recipe), w.bits, w.balanced};
        const run_result r = run(s, w.an, w.bn, w.pattern);
        ++runs;
        CHECK_MSG(r.worst < 0.25 && r.equal && !r.missing && !r.extra && !r.bad,
                  "shape N=%u M=%u bits=%u recipe=%u balanced=%d at %llu x %llu pattern %u: error %.6g (recorded %.6g)",
                  w.nfull, w.radix, w.bits, w.recipe, int(w.balanced), (unsigned long long)w.an, (unsigned long long)w.bn,
                  w.pattern, r.worst, w.max_error);
        CHECK_MSG(std::fabs(r.worst - w.max_error) <= 1e-9 * std::max(1.0, w.max_error),
                  "shape N=%u: error %.17g differs from the recorded %.17g (kernel or oracle changed)", w.nfull, r.worst,
                  w.max_error);
        if (!in_time(4.0)) break;
    }
    size_t folds = 0;
    for (unsigned i = 0; i < sbn4::gen::pq16_fold_count && in_time(4.0); ++i) {
        const auto &w = sbn4::gen::pq16_fold_worst[i];
        pq16_shape s{w.nfull, w.branch, w.radix, false, Recipe(w.recipe), w.bits, w.balanced};
        const run_result r = run_cyclic(s, w.an, w.bn, w.pattern);
        ++folds;
        CHECK_MSG(r.worst < 0.25 && r.equal && !r.missing && !r.extra && !r.bad && std::fabs(r.worst - w.max_error) <= 1e-9 * std::max(1.0, w.max_error),
                  "minus ring N=%u M=%u bits=%u recipe=%u balanced=%d at %llu x %llu pattern %u: error %.17g (recorded %.17g)",
                  w.nfull, w.radix, w.bits, w.recipe, int(w.balanced), (unsigned long long)w.an, (unsigned long long)w.bn,
                  w.pattern, r.worst, w.max_error);
    }
    size_t rests = 0;   // the (ring, rest) bounds on their worst runs (the middle product's fold)
    for (unsigned i = 0; i < sbn4::gen::pq16_rest_count && in_time(4.5); ++i) {
        const auto &w = sbn4::gen::pq16_rest_worst[i];
        if (!w.ring) continue;
        pq16_shape s{w.nfull, w.branch, w.radix, false, Recipe(w.recipe), w.bits, w.balanced};
        xorshift = rest_seed(s, w.bn, w.pattern);
        const run_result r = run_cyclic(s, w.an, w.bn, w.pattern);
        ++rests;
        CHECK_MSG(r.worst < 0.25 && r.equal && !r.missing && !r.extra && !r.bad && std::fabs(r.worst - w.max_error) <= 1e-9 * std::max(1.0, w.max_error),
                  "ring and rest N=%u M=%u bits=%u recipe=%u balanced=%d at %llu x %llu pattern %u: error %.17g (recorded %.17g)",
                  w.nfull, w.radix, w.bits, w.recipe, int(w.balanced), (unsigned long long)w.an, (unsigned long long)w.bn,
                  w.pattern, r.worst, w.max_error);
    }
    if (full)
        CHECK_MSG(runs == sbn4::gen::pq16_envelope_count && folds == sbn4::gen::pq16_fold_count,
                  "extended: the whole worst-input set (%zu of %u shapes, %zu of %u folds)", runs,
                  sbn4::gen::pq16_envelope_count, folds, sbn4::gen::pq16_fold_count);
    std::printf("pq16_envelope: %zu of %u admitted shapes, %zu of %u fold ranges and %zu of %u ring and rest bounds re-run "
                "in %.2f s\n", runs, sbn4::gen::pq16_envelope_count, folds, sbn4::gen::pq16_fold_count, rests,
                sbn4::gen::pq16_rest_count, gate::seconds() - t0);
    return gate::finish("pq16_envelope");
}
