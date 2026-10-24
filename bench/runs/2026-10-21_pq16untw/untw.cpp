// SPDX-License-Identifier: LGPL-3.0-or-later
// Untwisted forward transform prototype (owner item 5, 2026-10-21: drop the trivial twiddles).
// Every block keeps its own modulus x^L - c_b, c_b = e^{2 pi i phi(b)}, phi(b) = bitrev(b) / B
// (the same value at every level), instead of being twisted back to x^L - 1. Then
//  - the top radix-4 pass (block 0, c = 1) is a plain DFT4: no products, no table;
//  - a radix-8 stage multiplies the inputs of block b by the scalars t_b^i (t_b = c_b^{1/8},
//    broadcast, i = 1..7) and runs a plain DFT8: 7 products per 8 tiles instead of 12, no lane
//    table (block 0 has none at all);
//  - the 64-point leaf K multiplies its 8 input tiles by t_K^i and, after the transpose, its 8
//    tiles by u_K^l (u_K = c_K^{1/64}), both broadcast scalars, besides its constant roots:
//    21 products per leaf instead of 7.
// The outputs are the current transform's values (same evaluation points, same pi layout), so
// `check` compares with the library's input stage + forward core. Leaf 64 shapes only
// (lg N = 8, 11, 14, 17).
// usage: untw N VARIANT [seconds]
//   cur / ut / uth : input stage + forward core (library / untwisted / untwisted, roots hoisted)
//   ut2 / ut3      : untwisted, the last radix-8 stage takes the leaves' first-level scalars / the
//                    whole twist (N >= 2048)
//   ut4            : only the top pass untwisted, its roots moved into the first radix-8 stage
//   cur_in / ut_in : the input stage alone;  check : max |difference| relative to max |value|
#include "core/pq16.cpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

using namespace sbn4::core::pq16;
namespace {
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}

// per-block scalars, 16 doubles per block [re0..7 | im0..7], entry 0 = 1:
// t[b] = t_b^i = e^{2 pi i i phi(b) / 8}, u[b] = u_b^l = e^{2 pi i l phi(b) / 64}, b < N / 64
template<class T> struct AlignedAlloc {   // q_ld needs 64-byte alignment
    using value_type = T;
    AlignedAlloc() = default;
    template<class U> AlignedAlloc(const AlignedAlloc<U> &) {}
    T *allocate(size_t n) { return static_cast<T *>(std::aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64)); }
    void deallocate(T *p, size_t) { std::free(p); }
    bool operator==(const AlignedAlloc &) const { return true; }
};
struct Roots { std::vector<double, AlignedAlloc<double>> t, u; };
Roots make_roots(uint32_t n) {
    const uint32_t nb = n / 64;
    const unsigned lg = unsigned(__builtin_ctz(nb));
    Roots r;
    r.t.assign(16 * size_t(nb), 0.0);
    r.u.assign(16 * size_t(nb), 0.0);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint64_t rb = pq16_bitrev(b, lg);
        for (unsigned i = 0; i < 8; ++i) {
            pq16_root(&r.t[16 * size_t(b) + i], &r.t[16 * size_t(b) + 8 + i], i * rb, n / 8);
            pq16_root(&r.u[16 * size_t(b) + i], &r.u[16 * size_t(b) + 8 + i], i * rb, n);
        }
    }
    return r;
}
inline qcv bc(const double *w, int i) { return qcv{ sb_set1_d(w[i]), sb_set1_d(w[8 + i]) }; }

// bit-reversed DFT4 (q_bf4r with unit roots)
inline void q_dft4(qcv v[4]) {
    const qcv a = q_add(v[0], v[2]), b = q_sub(v[0], v[2]), c = q_add(v[1], v[3]), d = q_sub(v[1], v[3]);
    v[0] = q_add(a, c);
    v[1] = q_sub(a, c);
    v[2] = qcv{ sb_sub(b.re, d.im), sb_add(b.im, d.re) };
    v[3] = qcv{ sb_add(b.re, d.im), sb_sub(b.im, d.re) };
}

// the library's pq16_input_rng without its roots
void ut_input(double *data, const uint64_t *src, int64_t cnt, uint32_t n) {
    const uint32_t l = n / 4u;
    double *p[4];
    const uint64_t *s[4];
    int64_t r[4];
    for (uint32_t q = 0; q < 4; ++q) {
        p[q] = data + 2u * size_t(l) * q;
        s[q] = src + size_t(q) * (l / 2u);
        r[q] = cnt - int64_t(q) * int64_t(l / 2u);
    }
    const sb_vec *IDX = pq16_dec_idx();
    for (uint32_t i = 0; i < l / 16u; ++i) {
        qcv a[4], b[4];
        for (int q = 0; q < 4; ++q) {
            q_dec2(&a[q], &b[q], q_raw8(s[q], r[q]), IDX);
            s[q] += 8;
            r[q] -= 8;
        }
        q_dft4(a);
        q_dft4(b);
        for (int q = 0; q < 4; ++q) {
            q_st(p[q], a[q]);
            q_st(p[q] + 16, b[q]);
            p[q] += 32;
        }
    }
}

// radix-8 stage at len over span; g0 = global index of the span's first block at this level
template<bool Hoist> void ut_r8(double *data, uint32_t span, uint32_t len, size_t g0, const double *T) {
    const size_t st = 2u * size_t(len / 8u);
    for (uint32_t base = 0; base < span; base += len) {
        const size_t g = g0 + base / len;
        double *p[8];
        p[0] = data + 2u * size_t(base);
        for (int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
        if (g == 0) {
            for (uint32_t t = 0; t < len / 64u; ++t) {
                qcv v[8];
                for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
                q_dft8(v);
                for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
            }
            continue;
        }
        const double *w0 = T + 16 * g;
        if constexpr (Hoist) {
            qcv W[8];
            for (int i = 1; i < 8; ++i) W[i] = bc(w0, i);
            for (uint32_t t = 0; t < len / 64u; ++t) {
                qcv v[8];
                for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
                for (int i = 1; i < 8; ++i) v[i] = q_mul(v[i], W[i]);
                q_dft8(v);
                for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
            }
        } else {
            for (uint32_t t = 0; t < len / 64u; ++t) {
                const double *w = w0;
                asm("" : "+r"(w));   // broadcast memory operands, not 14 hoisted registers
                qcv v[8];
                for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
                for (int i = 1; i < 8; ++i) v[i] = q_mul(v[i], bc(w, i));
                q_dft8(v);
                for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
            }
        }
    }
}

// two 64-point leaves interleaved (as the library's q_leaf64_two)
inline void ut_leaf64_two(double *p, double *q, const qcv lt[7], const double *ta, const double *ua, const double *tb,
                          const double *ub) {
    qcv v[8], w[8];
    for (int i = 0; i < 8; ++i) { v[i] = q_ld(p + 16 * i); w[i] = q_ld(q + 16 * i); }
    for (int i = 1; i < 8; ++i) { v[i] = q_mul(v[i], bc(ta, i)); w[i] = q_mul(w[i], bc(tb, i)); }
    q_dft8(v); q_dft8(w);
    for (int s = 1; s < 8; ++s) { v[s] = q_mul(v[s], lt[s - 1]); w[s] = q_mul(w[s], lt[s - 1]); }
    q_tr8cv(v); q_tr8cv(w);
    for (int l = 1; l < 8; ++l) { v[l] = q_mul(v[l], bc(ua, l)); w[l] = q_mul(w[l], bc(ub, l)); }
    q_dft8(v); q_dft8(w);
    for (int i = 0; i < 8; ++i) { q_st(p + 16 * i, v[i]); q_st(q + 16 * i, w[i]); }
}
void ut_leaf64_run(double *d, uint32_t span, size_t K0, const Roots &R) {
    qcv lt[7];
    q_l64const(lt, nullptr);
    const double *T = R.t.data(), *U = R.u.data();
    for (uint32_t g = 0; g < span / 64u; g += 2) {
        const size_t K = K0 + g;
        ut_leaf64_two(d + 128u * size_t(g), d + 128u * size_t(g + 1), lt, T + 16 * K, U + 16 * K, T + 16 * (K + 1),
                      U + 16 * (K + 1));
    }
}

// The last radix-8 stage (len 512) also takes over part of the leaves' roots: its output slot s
// in iteration t is tile t of leaf K = 8g + s.
//   Mode 2: multiplies it by the scalar t_K^t (the leaf's first-level scalars); the leaf then
//           multiplies its slots by U_K x (its constant roots), built off the dependency chain.
//   Mode 3: multiplies it by the whole twist u_K^(8t + l) = t_K^t x U_K; the leaf is the
//           library's cyclic leaf.
template<int Mode> void ut_r8_last(double *data, uint32_t span, size_t g0, const Roots &R) {
    const double *T = R.t.data(), *U = R.u.data();
    for (uint32_t base = 0; base < span; base += 512u) {
        const size_t g = g0 + base / 512u;
        double *p[8];
        p[0] = data + 2u * size_t(base);
        for (int i = 1; i < 8; ++i) p[i] = p[i - 1] + 128;
        for (uint32_t t = 0; t < 8; ++t) {
            const double *w = T + 16 * g, *tk = T + 16 * 8 * g, *uk = U + 16 * 8 * g;
            asm("" : "+r"(w), "+r"(tk), "+r"(uk));
            qcv v[8];
            for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
            if (g)
                for (int i = 1; i < 8; ++i) v[i] = q_mul(v[i], bc(w, i));
            q_dft8(v);
            for (int s = 0; s < 8; ++s) {
                if constexpr (Mode == 2) {
                    if (t) v[s] = q_mul(v[s], bc(tk + 16 * s, int(t)));
                } else {
                    const qcv uv = q_ld(uk + 16 * s);
                    v[s] = q_mul(v[s], t ? q_mul(uv, bc(tk + 16 * s, int(t))) : uv);
                }
            }
            for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
        }
    }
}
// Mode 2 leaves: slot s times U_K x lt[s] (slot 0: U_K)
inline void ut2_leaf64_two(double *p, double *q, const qcv lt[7], const double *ua, const double *ub) {
    qcv v[8], w[8];
    for (int i = 0; i < 8; ++i) { v[i] = q_ld(p + 16 * i); w[i] = q_ld(q + 16 * i); }
    const qcv Ua = q_ld(ua), Ub = q_ld(ub);
    q_dft8(v); q_dft8(w);
    v[0] = q_mul(v[0], Ua); w[0] = q_mul(w[0], Ub);
    for (int s = 1; s < 8; ++s) { v[s] = q_mul(v[s], q_mul(lt[s - 1], Ua)); w[s] = q_mul(w[s], q_mul(lt[s - 1], Ub)); }
    q_tr8cv(v); q_tr8cv(w);
    q_dft8(v); q_dft8(w);
    for (int i = 0; i < 8; ++i) { q_st(p + 16 * i, v[i]); q_st(q + 16 * i, w[i]); }
}
void ut2_leaf64_run(double *d, uint32_t span, size_t K0, const Roots &R) {
    qcv lt[7];
    q_l64const(lt, nullptr);
    const double *U = R.u.data();
    for (uint32_t g = 0; g < span / 64u; g += 2) {
        const size_t K = K0 + g;
        ut2_leaf64_two(d + 128u * size_t(g), d + 128u * size_t(g + 1), lt, U + 16 * K, U + 16 * (K + 1));
    }
}

// the library's tier ladder with global offsets; Mode 1 = roots in the leaves (ut_leaf64_run)
template<bool Hoist, int Mode>
void ut_fwd_rec(double *d, uint32_t span, size_t goff, const pq16_shape *sh, uint32_t s, unsigned tier, const Roots &R) {
    while (tier < 3 && PQ16_TIERS[tier] >= span) tier++;
    if (tier == 3) {
        for (uint32_t ss = s; ss < sh->cnt; ++ss) {
            if (Mode > 1 && ss + 1 == sh->cnt) ut_r8_last<Mode == 1 ? 2 : Mode>(d, span, goff / 512u, R);
            else ut_r8<Hoist>(d, span, sh->len[ss], goff / sh->len[ss], R.t.data());
        }
        if constexpr (Mode == 1) ut_leaf64_run(d, span, goff / 64u, R);
        else if constexpr (Mode == 2) ut2_leaf64_run(d, span, goff / 64u, R);
        else pq16_leaf64_run(d, span, nullptr);
        return;
    }
    const uint32_t chunk = PQ16_TIERS[tier];
    while (s < sh->cnt && sh->len[s] > chunk) {
        ut_r8<Hoist>(d, span, sh->len[s], goff / sh->len[s], R.t.data());
        s++;
    }
    for (uint32_t base = 0; base < span; base += chunk)
        ut_fwd_rec<Hoist, Mode>(d + 2u * size_t(base), chunk, goff + base, sh, s, tier + 1u, R);
}
template<bool Hoist, int Mode = 1> void ut_fwd_core(double *d, uint32_t n, const Roots &R) {
    const pq16_shape sh = pq16_shape_of(n);
    ut_fwd_rec<Hoist, Mode>(d, n, 0, &sh, 0, 0, R);
}

// Mode 4: only the top radix-4 pass untwisted (ut_input, no products); its roots move into the
// first radix-8 stage (len N/4), which twists child s (x^(N/4) - i^r, r = 0, 2, 1, 3) back to the
// cyclic form before the library's butterflies: input tile i, iteration t, lane l gets
// w_N^(r (i N/32 + 8t + l)) = w_32^(r i) x W_r(t)[l]. Everything below is the library's.
struct Twist { std::vector<double, AlignedAlloc<double>> w, c; };
Twist make_twist(uint32_t n) {
    Twist z;
    const uint32_t tn = n / 256;
    z.w.assign(3 * 16 * size_t(tn), 0.0);
    z.c.assign(3 * 16, 0.0);
    for (unsigned r = 1; r < 4; ++r) {
        for (uint32_t t = 0; t < tn; ++t)
            for (unsigned l = 0; l < 8; ++l) {
                double *d = &z.w[16 * ((r - 1) * size_t(tn) + t)];
                pq16_root(d + l, d + 8 + l, uint64_t(r) * (8 * t + l), n);
            }
        for (unsigned i = 0; i < 8; ++i) pq16_root(&z.c[16 * (r - 1) + i], &z.c[16 * (r - 1) + 8 + i], r * i, 32);
    }
    return z;
}
void ut4_r8_first(double *data, uint32_t span, uint32_t len, size_t goff, uint32_t n, const pq16_plan *pl, const Twist &Z) {
    static const unsigned R4[4] = { 0, 2, 1, 3 };
    const size_t st = 2u * size_t(len / 8u);
    const int twc = pq16_twc(len);
    for (uint32_t base = 0; base < span; base += len) {
        const unsigned r = R4[(goff + base) / len];
        double *p[8];
        p[0] = data + 2u * size_t(base);
        for (int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
        const double *twp = pl->tw8[__builtin_ctz(len)];
        const double *W = r ? &Z.w[16 * (r - 1) * size_t(n / 256)] : nullptr, *C = r ? &Z.c[16 * (r - 1)] : nullptr;
        for (uint32_t t = 0; t < len / 64u; ++t) {
            qcv v[8];
            for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
            if (r) {
                const double *c = C;
                asm("" : "+r"(c));
                const qcv w = q_ld(W + 16 * size_t(t));
                v[0] = q_mul(v[0], w);
                for (int i = 1; i < 8; ++i) v[i] = q_mul(v[i], q_mul(w, bc(c, i)));
            }
            qcv W1, W1o, W2, W4;
            pq16_tw8_get(twp, twc, &W1, &W1o, &W2, &W4);
            twp += pq16_tw_step(twc);
            q_bf8(v, W1, W1o, W2, W4);
            for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
        }
    }
}
void ut4_rec(double *d, uint32_t span, size_t goff, const pq16_shape *sh, uint32_t s, unsigned tier, uint32_t n, const pq16_plan *pl,
             const Twist &Z) {
    while (tier < 3 && PQ16_TIERS[tier] >= span) tier++;
    const auto stage = [&](uint32_t ss) {
        if (ss == 0) ut4_r8_first(d, span, sh->len[0], goff, n, pl, Z);
        else pq16_r8_stage(d, span, sh->len[ss], pl->tw8[__builtin_ctz(sh->len[ss])]);
    };
    if (tier == 3) {
        for (uint32_t ss = s; ss < sh->cnt; ++ss) stage(ss);
        pq16_leaf64_run(d, span, pl);
        return;
    }
    const uint32_t chunk = PQ16_TIERS[tier];
    while (s < sh->cnt && sh->len[s] > chunk) stage(s++);
    for (uint32_t base = 0; base < span; base += chunk) ut4_rec(d + 2u * size_t(base), chunk, goff + base, sh, s, tier + 1u, n, pl, Z);
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: untw N cur|ut|uth|cur_in|ut_in|check [seconds]\n"); return 2; }
    const uint32_t n = uint32_t(std::atoi(argv[1]));
    const char *var = argv[2];
    const double seconds = argc > 3 ? std::atof(argv[3]) : 1.0;
    if (pq16_shape_of(n).leaf != 64 || n < 256) { std::fprintf(stderr, "leaf 64 shapes only (lg N = 8, 11, 14, 17)\n"); return 2; }
    std::vector<unsigned char> fmem(64u << 20);
    sbn4::frame fr(fmem.data(), fmem.size());
    pq16_plan pl{};
    pl.builder = &fr;
    pq16_plan_ensure(&pl, n, 0);
    const Roots R = make_roots(n);
    const int64_t cnt = n / 2;
    std::vector<uint64_t> src(static_cast<size_t>(cnt));
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : src) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = x; }
    void *mem = std::aligned_alloc(4096, 32 * size_t(n) + 16384);
    double *A = pq16_page_at(uintptr_t(mem), 2048), *B = pq16_page_at(uintptr_t(A + 2 * size_t(n)), 2048 + 256);
    const auto cur = [&](double *d) { pq16_input_stage(d, src.data(), cnt, n, &pl); pq16_fwd_core(d, n, &pl); };
    const auto ut = [&](double *d) { ut_input(d, src.data(), cnt, n); ut_fwd_core<false>(d, n, R); };
    const auto uth = [&](double *d) { ut_input(d, src.data(), cnt, n); ut_fwd_core<true>(d, n, R); };
    const auto ut2 = [&](double *d) { ut_input(d, src.data(), cnt, n); ut_fwd_core<false, 2>(d, n, R); };
    const auto ut3 = [&](double *d) { ut_input(d, src.data(), cnt, n); ut_fwd_core<false, 3>(d, n, R); };
    const Twist Z = make_twist(n);
    const pq16_shape sh = pq16_shape_of(n);
    const auto ut4 = [&](double *d) { ut_input(d, src.data(), cnt, n); ut4_rec(d, n, 0, &sh, 0, 0, n, &pl, Z); };
    if (!std::strcmp(var, "check")) {
        double m = 0, e = 0, eh = 0;
        cur(A); ut(B);
        for (size_t i = 0; i < 2 * size_t(n); ++i) { m = std::max(m, std::fabs(A[i])); e = std::max(e, std::fabs(A[i] - B[i])); }
        uth(B);
        for (size_t i = 0; i < 2 * size_t(n); ++i) eh = std::max(eh, std::fabs(A[i] - B[i]));
        double e2 = 0, e3 = 0, e4 = 0;
        if (pq16_shape_of(n).cnt) {
            ut4(B);
            for (size_t i = 0; i < 2 * size_t(n); ++i) e4 = std::max(e4, std::fabs(A[i] - B[i]));
            ut2(B);
            for (size_t i = 0; i < 2 * size_t(n); ++i) e2 = std::max(e2, std::fabs(A[i] - B[i]));
            ut3(B);
            for (size_t i = 0; i < 2 * size_t(n); ++i) e3 = std::max(e3, std::fabs(A[i] - B[i]));
        }
        std::printf("N=%u max |value| %.3e, untwisted max |diff| %.3e (relative %.2e), hoisted %.2e, mode 2 %.2e, mode 3 %.2e, mode 4 %.2e\n", n,
                    m, e, e / m, eh / m, e2 / m, e3 / m, e4 / m);
        return std::max({ e, eh, e2, e3, e4 }) / m < 1e-13 ? 0 : 1;
    }
    std::vector<double> t;
    for (int round = 0; round < 15; ++round) {
        long k = 0;
        const double t0 = now_ns();
        do {
            if (!std::strcmp(var, "cur")) cur(A);
            else if (!std::strcmp(var, "ut")) ut(A);
            else if (!std::strcmp(var, "uth")) uth(A);
            else if (!std::strcmp(var, "ut2") && pq16_shape_of(n).cnt) ut2(A);
            else if (!std::strcmp(var, "ut3") && pq16_shape_of(n).cnt) ut3(A);
            else if (!std::strcmp(var, "ut4") && pq16_shape_of(n).cnt) ut4(A);
            else if (!std::strcmp(var, "cur_in")) pq16_input_stage(A, src.data(), cnt, n, &pl);
            else if (!std::strcmp(var, "ut_in")) ut_input(A, src.data(), cnt, n);
            else { std::fprintf(stderr, "unknown variant\n"); return 2; }
            ++k;
        } while (now_ns() - t0 < seconds * 1e9 / 15);
        t.push_back((now_ns() - t0) / k);
    }
    std::sort(t.begin(), t.end());
    std::printf("N=%u %-6s median %9.0f ns, min %9.0f ns\n", n, var, t[7], t[0]);
    return 0;
}
