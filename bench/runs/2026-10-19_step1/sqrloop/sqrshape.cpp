// Small squares by n: GMP 6.3.0 mpn_sqr_basecase (zen3 build: coreibwl) against libsbn v4's route
// kernels (cur: sqr_fixed 1..8, sqr_basecase 9..12, sqr_u52 13..), sqr_u52 alone, and candidates
// from gen_sqr.py (sqcand.S):
//   R    sqR_<n>, GMP's doubled multiplier (2 a_i + top bit of a_{i-1}) in register columns, per n;
//   G    sqG_2/3, GMP's small-case dataflow (cross by one add/adc chain, doubling CF, diagonal OF);
//   D    sqD_<n> (2..5), all registers: the cross triangle, then 2*cross + diagonal in one pass;
//   C    sqC_<n> (2..16), register-column cross rows, final limbs stored, then the pass;
//   CS3  sqCU12_<n> (3..12), C as one kernel: row 0 and limb 0 in a stub per n, the shared rows
//        called, the shared pass tail-jumped;
//   L8   sqL8(rp, ap, n), R's rows as a loop (jrcxz exits) for n <= 8.
// Hot, 16 operand sets in turn; per n the arms interleaved in 9 rounds of about 20 us; ns = median.
// Also the core clock (a chain of dependent adds, 1 cycle each). NDJSON for bh run.
#include "core/u52.hpp"
#include "core/word.hpp"
#include <gmp.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>

extern "C" {
void __gmpn_sqr_basecase(mp_ptr, mp_srcptr, mp_size_t);
#define R(N) void sqR_##N(uint64_t *, const uint64_t *);
R(1) R(2) R(3) R(4) R(5) R(6) R(7) R(8) R(9) R(10) R(11) R(12) R(13) R(14) R(15) R(16)
#undef R
void sqL8(uint64_t *, const uint64_t *, uint64_t);
#define U(N) void sqCU12_##N(uint64_t *, const uint64_t *);
U(3) U(4) U(5) U(6) U(7) U(8) U(9) U(10) U(11) U(12)
#undef U
void sqG_2(uint64_t *, const uint64_t *);
void sqG_3(uint64_t *, const uint64_t *);
void sqD_2(uint64_t *, const uint64_t *);
void sqD_3(uint64_t *, const uint64_t *);
void sqD_4(uint64_t *, const uint64_t *);
void sqD_5(uint64_t *, const uint64_t *);
#define C(N) void sqC_##N(uint64_t *, const uint64_t *);
C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16)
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
using r_fn = void (*)(limb *, const limb *);
const r_fn sqr_r[17] = {nullptr, sqR_1, sqR_2,  sqR_3,  sqR_4,  sqR_5,  sqR_6,  sqR_7, sqR_8,
                        sqR_9,   sqR_10, sqR_11, sqR_12, sqR_13, sqR_14, sqR_15, sqR_16};
const r_fn sqr_d[6] = {nullptr, nullptr, sqD_2, sqD_3, sqD_4, sqD_5};
const r_fn sqr_c[17] = {nullptr, nullptr, sqC_2, sqC_3,  sqC_4,  sqC_5,  sqC_6,  sqC_7, sqC_8,
                        sqC_9,   sqC_10,  sqC_11, sqC_12, sqC_13, sqC_14, sqC_15, sqC_16};
const r_fn sqr_cu[13] = {nullptr, nullptr, nullptr, sqCU12_3, sqCU12_4, sqCU12_5, sqCU12_6, sqCU12_7, sqCU12_8,
                         sqCU12_9, sqCU12_10, sqCU12_11, sqCU12_12};
const r_fn sqr_g[4] = {nullptr, nullptr, sqG_2, sqG_3};
size_t n;
std::vector<limb> A, Rb;
enum Arm { gmp, cur, u52, rr, gg, dd, cc, cu, l8, NARM };
const char *name[] = {"gmp", "cur", "u52", "R", "G", "D", "C", "CS3", "L8"};

bool have(int x) {
    switch (x) {
    case u52: return n >= 9;
    case l8: return n <= 8;
    case gg: return n >= 2 && n <= 3;
    case cu: return n >= 3 && n <= 12;
    case cc: return n >= 2;
    case dd: return n >= 2 && n <= 5;
    default: return true;
    }
}

template <Arm X> inline void one(limb *r, const limb *a) {
    if constexpr (X == gmp) __gmpn_sqr_basecase(r, a, mp_size_t(n));
    else if constexpr (X == cur) {
        if (n <= 8) sbn4::core::sqr_fixed[n - 1](r, a);
        else if (n <= 12) sbn4::core::sqr_basecase(r, a, n);
        else sbn4::core::sqr_u52(r, a, n);
    } else if constexpr (X == u52) sbn4::core::sqr_u52(r, a, n);
    else if constexpr (X == rr) sqr_r[n](r, a);
    else if constexpr (X == cc) sqr_c[n](r, a);
    else if constexpr (X == gg) sqr_g[n](r, a);
    else if constexpr (X == cu) sqr_cu[n](r, a);
    else if constexpr (X == dd) sqr_d[n](r, a);
    else sqL8(r, a, n);
}

template <Arm X> void run(size_t count) {
    for (size_t c = 0; c < count; ++c) {
        const unsigned i = unsigned(c & 15);
        one<X>(Rb.data() + i * 40, A.data() + i * 16);
    }
}

double ghz() {
    const int iters = 100000;
    uint64_t x = 0;
    const double t0 = now_ns();
    for (int i = 0; i < iters; ++i) asm volatile(".rept 200\n\taddq $1, %0\n\t.endr" : "+r"(x));
    return 200.0 * iters / (now_ns() - t0);
}

using fn = void (*)(size_t);
const fn F[NARM] = {run<gmp>, run<cur>, run<u52>, run<rr>, run<gg>, run<dd>, run<cc>, run<cu>, run<l8>};
using ofn = void (*)(limb *, const limb *);
const ofn O[NARM] = {one<gmp>, one<cur>, one<u52>, one<rr>, one<gg>, one<dd>, one<cc>, one<cu>, one<l8>};

void point() {
    size_t k[NARM] = {};
    for (int x = 0; x < NARM; ++x) {
        if (!have(x)) continue;
        double t0 = now_ns();
        size_t w = 0;
        while (now_ns() - t0 < 1e5) { F[x](16); w += 16; }
        k[x] = std::max<size_t>(16, size_t(2e4 / std::max((now_ns() - t0) / double(w), 0.5)) / 16 * 16);
    }
    std::vector<double> reps[NARM];
    for (int round = 0; round < 9; ++round)
        for (int j = 0; j < NARM; ++j) {
            const int x = (round + j) % NARM;
            if (!have(x)) continue;
            const double s = now_ns();
            F[x](k[x]);
            reps[x].push_back((now_ns() - s) / double(k[x]));
        }
    for (int x = 0; x < NARM; ++x) {
        if (!have(x)) continue;
        std::vector<double> s = reps[x];
        std::sort(s.begin(), s.end());
        std::printf("{\"t\":\"m\",\"s\":\"sqr.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"sqrk\",\"lib\":\"%s\",\"ver\":\"%s\"},"
                    "\"x\":[%zu],\"ns\":%.4f,\"clk\":\"wall\",\"k\":%zu,\"reps\":[",
                    name[x], x == gmp ? "gmp" : "libsbn", name[x], n, s[4], k[x]);
        for (size_t i = 0; i < reps[x].size(); ++i) std::printf("%s%.4f", i ? "," : "", reps[x][i]);
        std::printf("]}\n");
    }
}

// Every arm against GMP on random, all-ones and top-bit patterns; rp guarded past 2n limbs.
bool check() {
    std::vector<limb> a(16), ref(40), got(40);
    for (int pat = 0; pat < 64; ++pat) {
        for (size_t i = 0; i < 16; ++i) {
            const limb v = next();
            a[i] = pat == 0 ? ~limb(0) : pat == 1 ? limb(1) << 63 : pat == 2 ? (i & 1 ? ~limb(0) : limb(1) << 63)
                 : pat < 8 ? v | limb(1) << 63 : v;
        }
        for (n = 1; n <= 16; ++n) {
            __gmpn_sqr_basecase(ref.data(), a.data(), mp_size_t(n));
            for (int x = 1; x < NARM; ++x) {
                if (!have(x)) continue;
                std::fill(got.begin(), got.end(), 0x5555);
                O[x](got.data(), a.data());
                if (std::memcmp(ref.data(), got.data(), 16 * n) || got[2 * n] != 0x5555) {
                    std::fprintf(stderr, "sqrshape: %s n=%zu pattern %d wrong\n", name[x], n, pat);
                    return false;
                }
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    std::printf("{\"t\":\"run\",\"bench\":\"sqrshape\",\"harness\":\"sqrshape-8\",\"dims\":[\"n\"],\"units\":{},"
                "\"modes\":{\"hot\":\"16 operand sets in turn; per n the arms interleaved in 9 rounds of about "
                "20 us; median ns per call\"}}\n");
    if (!check()) return 1;
    A.resize(256);
    Rb.resize(16 * 40 + 8);
    for (auto &x : A) x = next();
    const double g0 = ghz();
    for (n = 1; n <= 16; ++n) point();
    const double g1 = ghz();
    std::printf("{\"t\":\"m\",\"s\":\"clock\",\"mode\":\"hot\",\"a\":{\"op\":\"clock\",\"lib\":\"cpu\",\"ver\":\"ghz\"},"
                "\"x\":[0],\"ns\":%.4f,\"clk\":\"wall\",\"k\":1,\"reps\":[%.4f,%.4f]}\n", (g0 + g1) / 2, g0, g1);
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
