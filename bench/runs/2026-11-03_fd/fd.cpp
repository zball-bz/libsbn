// Leaf parts by finite differences against exact_part (the engine's direct evaluation), per term:
//   direct: exact_part for P, Q, R (as exact_batch: constants and part plans once);
//   fd1:    one difference table per part, step 1, scalar adc chains, fixed-width two's complement;
//   fd8:    eight lanes (lane j: the table of p(k0 + j + 8 t)), AVX-512 over lanes, 64-bit limbs, carries by
//           ternlog + shift; one step = eight consecutive terms.
// Each method writes every part into a sint (sign-magnitude, trimmed) as exact_batch's leaf, then a checksum reads
// it. check mode compares every term's parts with exact_part's. args: time|check name digits [N]
#include "series/engine.cpp"
#include "series/catalog.hpp"
#include <immintrin.h>
#include <x86intrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <utility>
using namespace sbn4;
using namespace sbn4::series;

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
constexpr unsigned maxd = 24;

struct part_ctx {
    const series_term *t;
    const struct product *X;
    bool is_p;
    limb cst[64];
    uint64_t cn;
    part_plan pl;
    unsigned d, W;   // degree, two's complement limbs
};
static limb scr[256];

static void negate(limb *v, unsigned W) {
    limb c = 1;
    for (unsigned j = 0; j < W; ++j) {
        const limb x = ~v[j] + c;
        c = c && !x ? 1 : 0;
        v[j] = x;
    }
}
// the polynomial (without (-1)^(sign1 k)) at k, two's complement in W limbs
static void poly_tc(const part_ctx &pc, uint64_t k, limb *out) {
    limb buf[64];
    sint r{buf, 0, 0};
    exact_part(*pc.t, *pc.X, pc.cst, pc.cn, pc.pl, pc.is_p, k, r, scr);
    const bool neg = (r.neg ^ (pc.X->sign1 & k)) & 1;
    for (unsigned j = 0; j < pc.W; ++j) out[j] = j < r.n ? r.p[j] : 0;
    if (neg && r.n) negate(out, pc.W);
}
// two's complement v (W limbs) at k into r: sign-magnitude, trimmed
template <unsigned W>
static inline void emit(const limb *v, uint64_t stride, uint32_t s1, uint64_t k, sint &r) {
    const bool neg = v[(W - 1) * stride] >> 63;
    if (!neg)
        for (unsigned j = 0; j < W; ++j) r.p[j] = v[j * stride];
    else {
        limb c = 1;
        for (unsigned j = 0; j < W; ++j) {
            const limb x = ~v[j * stride] + c;
            c = c & (x == 0);
            r.p[j] = x;
        }
    }
    uint64_t n = W;
    while (n && !r.p[n - 1]) --n;
    r.n = n;
    r.neg = n ? (neg ^ (s1 & k)) & 1 : 0;
}

template <unsigned W>
struct fd1 {
    unsigned d;
    uint32_t s1;
    uint64_t k;
    limb D[maxd + 1][W];
    void init(const part_ctx &pc, uint64_t k0) {
        d = pc.d, s1 = pc.X->sign1, k = k0;
        for (unsigned i = 0; i <= d; ++i) poly_tc(pc, k0 + i, D[i]);
        for (unsigned r = 1; r <= d; ++r)
            for (unsigned i = d; i >= r; --i) {
                unsigned char b = 0;
                for (unsigned j = 0; j < W; ++j) b = _subborrow_u64(b, D[i][j], D[i - 1][j], (unsigned long long *)&D[i][j]);
            }
    }
    inline void out(sint &r) const { emit<W>(D[0], 1, s1, k, r); }
    inline void step() {
        for (unsigned i = 0; i < d; ++i) {
            unsigned char c = 0;
#pragma clang loop unroll(full)
            for (unsigned j = 0; j < W; ++j) c = _addcarry_u64(c, D[i][j], D[i + 1][j], (unsigned long long *)&D[i][j]);
        }
        ++k;
    }
};

template <unsigned W>
struct fd8 {
    unsigned d;
    uint32_t s1;
    uint64_t k;   // lane 0's k
    alignas(64) limb D[maxd + 1][W][8];
    void init(const part_ctx &pc, uint64_t k0) {
        d = pc.d, s1 = pc.X->sign1, k = k0;
        limb y[maxd + 1][W];
        for (unsigned l = 0; l < 8; ++l) {
            for (unsigned i = 0; i <= d; ++i) poly_tc(pc, k0 + l + 8 * i, y[i]);
            for (unsigned r = 1; r <= d; ++r)
                for (unsigned i = d; i >= r; --i) {
                    unsigned char b = 0;
                    for (unsigned j = 0; j < W; ++j) b = _subborrow_u64(b, y[i][j], y[i - 1][j], (unsigned long long *)&y[i][j]);
                }
            for (unsigned i = 0; i <= d; ++i)
                for (unsigned j = 0; j < W; ++j) D[i][j][l] = y[i][j];
        }
    }
    inline void out(unsigned l, sint &r) const { emit<W>(&D[0][0][l], 8, s1, k + l, r); }
    inline void step() {
        for (unsigned i = 0; i < d; ++i) {
            __m512i c = _mm512_setzero_si512();
            [&]<unsigned... J>(std::integer_sequence<unsigned, J...>) {
                ((void)[&] {
                    constexpr unsigned j = J;
                    const __m512i a = _mm512_load_si512(D[i][j]), b = _mm512_load_si512(D[i + 1][j]);
                    __m512i s = _mm512_add_epi64(a, b);
                    if constexpr (j > 0) s = _mm512_add_epi64(s, c);
                    if constexpr (j + 1 < W) c = _mm512_srli_epi64(_mm512_ternarylogic_epi64(a, b, s, 0xD4), 63);
                    _mm512_store_si512(D[i][j], s);
                }(), ...);
            }(std::make_integer_sequence<unsigned, W>{});
        }
        k += 8;
    }
};

static uint64_t sum = 0;
static inline void use(const sint &r) { sum += r.n + r.neg + (r.n ? r.p[0] ^ r.p[r.n - 1] : 0); }

template <unsigned W>
struct runner {
    static double fd1_run(const part_ctx &pc, uint64_t k0, uint64_t N, sint &r) {
        static fd1<W> f;
        f.init(pc, k0);
        const double t0 = now();
        for (uint64_t i = 0; i < N; ++i) f.out(r), use(r), f.step();
        return now() - t0;
    }
    static double fd8_run(const part_ctx &pc, uint64_t k0, uint64_t N, sint &r) {
        static fd8<W> f;
        f.init(pc, k0);
        const double t0 = now();
        for (uint64_t i = 0; i < N; i += 8) {
            for (unsigned l = 0; l < 8; ++l) f.out(l, r), use(r);
            f.step();
        }
        return now() - t0;
    }
    static double fd8s_run(const part_ctx &pc, uint64_t k0, uint64_t N, sint &) {   // the steps alone
        static fd8<W> f;
        f.init(pc, k0);
        const double t0 = now();
        for (uint64_t i = 0; i < N; i += 8) f.step(), sum += f.D[0][0][i & 7];
        return now() - t0;
    }
    static bool check(const part_ctx &pc, uint64_t k0, uint64_t N) {
        static fd1<W> f;
        static fd8<W> g;
        f.init(pc, k0), g.init(pc, k0);
        limb b0[64], b1[64], b2[64];
        sint r0{b0, 0, 0}, r1{b1, 0, 0}, r2{b2, 0, 0};
        for (uint64_t i = 0; i < N; i += 8) {
            for (unsigned l = 0; l < 8; ++l) {
                const uint64_t k = k0 + i + l;
                exact_part(*pc.t, *pc.X, pc.cst, pc.cn, pc.pl, pc.is_p, k, r0, scr);
                f.out(r1), f.step();
                g.out(l, r2);
                for (const sint *x : {&r1, &r2})
                    if (x->n != r0.n || x->neg != r0.neg || memcmp(x->p, r0.p, r0.n * 8)) {
                        printf("MISMATCH k=%llu %s n %llu/%llu neg %u/%u\n", (unsigned long long)k, x == &r1 ? "fd1" : "fd8",
                               (unsigned long long)x->n, (unsigned long long)r0.n, x->neg, r0.neg);
                        return false;
                    }
            }
            g.step();
        }
        return true;
    }
};
template <template <unsigned> class F, class... A>
static auto by_w(unsigned W, A &&...a) {
    switch (W) {
        case 1: return F<1>::run(a...);
        case 2: return F<2>::run(a...);
        case 3: return F<3>::run(a...);
        case 4: return F<4>::run(a...);
        case 5: return F<5>::run(a...);
        case 6: return F<6>::run(a...);
        case 7: return F<7>::run(a...);
        default: return F<8>::run(a...);
    }
}
template <unsigned W> struct R1 { static double run(const part_ctx &p, uint64_t k0, uint64_t N, sint &r) { return runner<W>::fd1_run(p, k0, N, r); } };
template <unsigned W> struct R8 { static double run(const part_ctx &p, uint64_t k0, uint64_t N, sint &r) { return runner<W>::fd8_run(p, k0, N, r); } };
template <unsigned W> struct R8s { static double run(const part_ctx &p, uint64_t k0, uint64_t N, sint &r) { return runner<W>::fd8s_run(p, k0, N, r); } };
template <unsigned W> struct RC { static bool run(const part_ctx &p, uint64_t k0, uint64_t N) { return runner<W>::check(p, k0, N); } };

int main(int argc, char **argv) {
    const bool check = !strcmp(argv[1], "check");
    const char *name = argv[2];
    const double digits = atof(argv[3]);
    const uint64_t N = argc > 4 ? strtoull(argv[4], nullptr, 10) : 65536;
    series_term t;
    double dpt;   // digits per term (the ratio R/Q's leading coefficients)
    if (!strcmp(name, "zeta3")) t = zeta3_zuniga(), dpt = 11.856;
    else if (!strcmp(name, "pi")) t = chudnovsky(), dpt = 14.18;
    else if (!strcmp(name, "catalan")) t = catalan_pilehrood(), dpt = 2.2607;
    else t = log2_zuniga(), dpt = 3.5884;
    const uint64_t kend = uint64_t(digits / dpt), k0 = kend - N;
    const bool common = true;
    part_ctx pc[3];
    const struct product *X[3] = {&t.P, &t.Q, &t.R};
    for (unsigned x = 0; x < 3; ++x) {
        part_ctx &p = pc[x];
        p.t = &t, p.X = X[x], p.is_p = x == 0;
        p.cn = exact_constant(*X[x], p.cst);
        p.pl = part_plan_of(t, *X[x], p.cst, p.cn, x == 0, kend + 8 * maxd);
        unsigned d = x == 0 ? t.a_degree : 0;
        for (unsigned i = 0; i < X[x]->nf; ++i) d += X[x]->f[i].power;
        p.d = d;
        limb buf[64];
        sint r{buf, 0, 0};
        exact_part(t, *X[x], p.cst, p.cn, p.pl, p.is_p, kend + 8 * maxd, r, scr);
        const uint64_t bits = r.n ? 64 * r.n - __builtin_clzll(r.p[r.n - 1]) : 0;
        p.W = unsigned((bits + 1 + 63) / 64);
        if (!check) printf("%s %s part %u: degree %u, %llu bits -> %u limbs\n", name, argv[3], x, d, (unsigned long long)bits, p.W);
    }
    (void)common;
    if (check) {
        bool ok = true;
        for (unsigned x = 0; x < 3; ++x) ok &= by_w<RC>(pc[x].W, pc[x], k0, N);
        // also small k (the low end: values far below the width, sign changes of a(k))
        for (unsigned x = 0; x < 3; ++x) ok &= by_w<RC>(pc[x].W, pc[x], t.begin + 1, 4096);
        printf("%s %s check %s\n", name, argv[3], ok ? "ok" : "FAILED");
        return ok ? 0 : 1;
    }
    limb rb[64];
    sint r{rb, 0, 0};
    double best[3][4];
    for (auto &v : best) for (double &x : v) x = 1e9;
    for (unsigned rep = 0; rep < 7; ++rep)
        for (unsigned x = 0; x < 3; ++x) {
            double t0 = now();
            for (uint64_t k = k0; k < kend; ++k) {
                exact_part(t, *X[x], pc[x].cst, pc[x].cn, pc[x].pl, pc[x].is_p, k, r, scr);
                use(r);
            }
            best[x][0] = std::min(best[x][0], now() - t0);
            best[x][1] = std::min(best[x][1], by_w<R1>(pc[x].W, pc[x], k0, N, r));
            best[x][2] = std::min(best[x][2], by_w<R8>(pc[x].W, pc[x], k0, N, r));
            best[x][3] = std::min(best[x][3], by_w<R8s>(pc[x].W, pc[x], k0, N, r));
        }
    double tot[4] = {0, 0, 0, 0};
    for (unsigned x = 0; x < 3; ++x) {
        printf("  part %u ns/term: direct %6.2f  fd1 %6.2f  fd8 %6.2f  (steps %5.2f)\n", x, 1e9 * best[x][0] / N, 1e9 * best[x][1] / N, 1e9 * best[x][2] / N, 1e9 * best[x][3] / N);
        for (unsigned m = 0; m < 4; ++m) tot[m] += best[x][m];
    }
    printf("  all    ns/term: direct %6.2f  fd1 %6.2f  fd8 %6.2f  (steps %5.2f)   (sum %llu)\n", 1e9 * tot[0] / N, 1e9 * tot[1] / N, 1e9 * tot[2] / N, 1e9 * tot[3] / N,
           (unsigned long long)(sum & 0xff));
    return 0;
}
