// SPDX-License-Identifier: LGPL-3.0-or-later
// Inverse radix-2^3 stage with ratio-form roots (2026-10-21, step 2 of the y-cruncher gap plan).
// A DIT butterfly a +- conj(w) b with w = c (1 + i t) is u = b (1 - i t) (two FMA), then a +- c u
// (two FMA each): 6 operations instead of 8 (a complex product, 2 MUL + 2 FMA, and 4 ADD/SUB).
// All six are FMA, which Zen 5 runs on two of its four FP pipes; the current form splits 4 / 4
// between the FMA and the add pipes. So the variants convert one level at a time:
//   R bit 1: level A (the quads' first level, root W4: 4 butterflies)
//   R bit 2: level B (the quads' second level, W2 and i W2: 4 butterflies)
//   R bit 4: level C (the radix-2 split, W1, W1o, i W1, i W1o: 4 butterflies)
// W4 = root(4 j, len) reaches angle pi / 2 exactly at j = len / 16 (c = 0): from that group on
// (the second half of the groups) the table holds W4 (-i) and the butterfly takes the i back.
// usage: ir8 LEN SPAN VARIANT [seconds]   VARIANT: lib | 0..7 | check
//   flib: the forward stage; ib / ig, fb / fg: inverse / forward, two groups per body (b: two blocks at
//   the same t, sharing the roots; g: groups t, t + 1 of one block)
#include "core/pq16.cpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <string>
#include <vector>

using namespace sbn4::core::pq16;
namespace {
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
double *alloc(size_t doubles) { return static_cast<double *>(std::aligned_alloc(4096, (doubles * 8 + 4095) / 4096 * 4096)); }

// a +- b conj(w), w = c (1 + i t) as {c | t}
inline void q_rbf(qcv a, qcv b, qcv w, qcv *p, qcv *m) {
    const sb_dvec ur = fmadd(w.im, b.im, b.re), ui = fnmadd(w.im, b.re, b.im);
    p->re = fmadd(w.re, ur, a.re); p->im = fmadd(w.re, ui, a.im);
    m->re = fnmadd(w.re, ur, a.re); m->im = fnmadd(w.re, ui, a.im);
}
// a +- b conj(i w) = a +- (-i) c u: (-i)(x + i y) = y - i x
inline void q_rbfj(qcv a, qcv b, qcv w, qcv *p, qcv *m) {
    const sb_dvec ur = fmadd(w.im, b.im, b.re), ui = fnmadd(w.im, b.re, b.im);
    p->re = fmadd(w.re, ui, a.re); p->im = fnmadd(w.re, ur, a.im);
    m->re = fnmadd(w.re, ui, a.re); m->im = fmadd(w.re, ur, a.im);
}
inline void q_pbf(qcv a, qcv b, qcv w, qcv *p, qcv *m) { const qcv s = q_mulc(b, w); *p = q_add(a, s); *m = q_sub(a, s); }
inline void q_pbfj(qcv a, qcv b, qcv w, qcv *p, qcv *m) { const qcv s = q_mjmulc(b, w); *p = q_add(a, s); *m = q_sub(a, s); }
inline void q_pbfcj(qcv a, qcv b, qcv w, qcv *p, qcv *m) { const qcv s = q_mulcj(b, w); *p = q_add(a, s); *m = q_sub(a, s); }

// q_ibf8 with the levels in R in ratio form; Hi: the second half (W4 stored as W4 (-i))
template<unsigned R, bool Hi> inline void ibf8(qcv v[8], qcv W1, qcv W1o, qcv W2, qcv W4) {
    for (int h = 0; h < 8; h += 4) {
        qcv b0, b1, b2, b3;
        if constexpr (R & 1) {
            if constexpr (Hi) { q_rbfj(v[h], v[h + 1], W4, &b0, &b1); q_rbfj(v[h + 2], v[h + 3], W4, &b2, &b3); }
            else { q_rbf(v[h], v[h + 1], W4, &b0, &b1); q_rbf(v[h + 2], v[h + 3], W4, &b2, &b3); }
        } else {
            q_pbf(v[h], v[h + 1], W4, &b0, &b1); q_pbf(v[h + 2], v[h + 3], W4, &b2, &b3);
        }
        if constexpr (R & 2) { q_rbf(b0, b2, W2, &v[h], &v[h + 2]); q_rbfj(b1, b3, W2, &v[h + 1], &v[h + 3]); }
        else { q_pbf(b0, b2, W2, &v[h], &v[h + 2]); q_pbfcj(b1, b3, W2, &v[h + 1], &v[h + 3]); }
    }
    qcv e0 = v[0], e1 = v[1], e2 = v[2], e3 = v[3];
    if constexpr (R & 4) {
        q_rbf(e0, v[4], W1, &v[0], &v[4]); q_rbf(e1, v[5], W1o, &v[1], &v[5]);
        q_rbfj(e2, v[6], W1, &v[2], &v[6]); q_rbfj(e3, v[7], W1o, &v[3], &v[7]);
    } else {
        q_pbf(e0, v[4], W1, &v[0], &v[4]); q_pbf(e1, v[5], W1o, &v[1], &v[5]);
        q_pbfj(e2, v[6], W1, &v[2], &v[6]); q_pbfj(e3, v[7], W1o, &v[3], &v[7]);
    }
}

template<unsigned R, bool Hi> inline void groups(double *p0, size_t st, const double *twp, uint32_t t0, uint32_t t1) {
    double *p[8];
    p[0] = p0 + 16u * size_t(t0);
    for (int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
    twp += 64u * size_t(t0);
    for (uint32_t t = t0; t < t1; ++t) {
        qcv v[8];
        for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
        ibf8<R, Hi>(v, q_ld(twp), q_ld(twp + 16), q_ld(twp + 32), q_ld(twp + 48));
        twp += 64;
        for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
    }
}
template<unsigned R> __attribute__((noinline)) void ir8(double *data, uint32_t n, uint32_t len, const double *tw) {
    const size_t st = 2u * size_t(len / 8u);
    const uint32_t g = len / 64u;
    for (uint32_t base = 0; base < n; base += len) {
        double *p0 = data + 2u * size_t(base);
        if constexpr (R & 1) {
            groups<R, false>(p0, st, tw, 0, g / 2);
            groups<R, true>(p0, st, tw, g / 2, g);
        } else {
            groups<R, false>(p0, st, tw, 0, g);
        }
    }
}
// Two groups in one body (as q_leaf64_two), level by level: v and w.
// Blocks: the same group t of two blocks (base, base + len) share the four roots.
template<bool Inv> inline void bf8_two(qcv v[8], qcv w[8], qcv W1, qcv W1o, qcv W2, qcv W4) {
    if constexpr (Inv) {
        q_ibf4(v, W2, W4); q_ibf4(w, W2, W4); q_ibf4(v + 4, W2, W4); q_ibf4(w + 4, W2, W4);
        qcv a[4], b[4];
        a[0] = q_mulc(v[4], W1); b[0] = q_mulc(w[4], W1); a[1] = q_mulc(v[5], W1o); b[1] = q_mulc(w[5], W1o);
        a[2] = q_mjmulc(v[6], W1); b[2] = q_mjmulc(w[6], W1); a[3] = q_mjmulc(v[7], W1o); b[3] = q_mjmulc(w[7], W1o);
        for (int i = 0; i < 4; ++i) {
            const qcv e = v[i], f = w[i];
            v[i] = q_add(e, a[i]); v[4 + i] = q_sub(e, a[i]);
            w[i] = q_add(f, b[i]); w[4 + i] = q_sub(f, b[i]);
        }
    } else {
        qcv e[4], o[4], f[4], g[4];
        for (int i = 0; i < 4; ++i) { e[i] = q_add(v[i], v[4 + i]); f[i] = q_add(w[i], w[4 + i]); }
        o[0] = q_mul(q_sub(v[0], v[4]), W1); g[0] = q_mul(q_sub(w[0], w[4]), W1);
        o[1] = q_mul(q_sub(v[1], v[5]), W1o); g[1] = q_mul(q_sub(w[1], w[5]), W1o);
        o[2] = q_mulj(q_sub(v[2], v[6]), W1); g[2] = q_mulj(q_sub(w[2], w[6]), W1);
        o[3] = q_mulj(q_sub(v[3], v[7]), W1o); g[3] = q_mulj(q_sub(w[3], w[7]), W1o);
        q_bf4(e, W2, W4); q_bf4(f, W2, W4); q_bf4(o, W2, W4); q_bf4(g, W2, W4);
        for (int i = 0; i < 4; ++i) { v[i] = e[i]; v[4 + i] = o[i]; w[i] = f[i]; w[4 + i] = g[i]; }
    }
}
// Mode 'b': pairs of blocks at the same t; mode 'g': groups t, t + 1 of one block
template<bool Inv, char Mode> __attribute__((noinline)) void r8_two(double *data, uint32_t n, uint32_t len, const double *tw) {
    const size_t st = 2u * size_t(len / 8u);
    const uint32_t gc = len / 64u;
    if constexpr (Mode == 'b') {
        for (uint32_t base = 0; base < n; base += 2 * len) {
            double *p[8], *q[8];
            p[0] = data + 2u * size_t(base); q[0] = p[0] + 2u * size_t(len);
            for (int i = 1; i < 8; ++i) { p[i] = p[i - 1] + st; q[i] = q[i - 1] + st; }
            const double *twp = tw;
            for (uint32_t t = 0; t < gc; ++t) {
                qcv v[8], w[8];
                for (int i = 0; i < 8; ++i) { v[i] = q_ld(p[i]); w[i] = q_ld(q[i]); }
                bf8_two<Inv>(v, w, q_ld(twp), q_ld(twp + 16), q_ld(twp + 32), q_ld(twp + 48));
                twp += 64;
                for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); q_st(q[i], w[i]); p[i] += 16; q[i] += 16; }
            }
        }
    } else {
        for (uint32_t base = 0; base < n; base += len) {
            double *p[8];
            p[0] = data + 2u * size_t(base);
            for (int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
            const double *twp = tw;
            for (uint32_t t = 0; t < gc; t += 2) {
                qcv v[8], w[8];
                for (int i = 0; i < 8; ++i) { v[i] = q_ld(p[i]); w[i] = q_ld(p[i] + 16); }
                // separate roots per group: the two-group body with each group's own four
                if constexpr (Inv) {
                    q_ibf4(v, q_ld(twp + 32), q_ld(twp + 48)); q_ibf4(w, q_ld(twp + 96), q_ld(twp + 112));
                    q_ibf4(v + 4, q_ld(twp + 32), q_ld(twp + 48)); q_ibf4(w + 4, q_ld(twp + 96), q_ld(twp + 112));
                    const qcv W1 = q_ld(twp), W1o = q_ld(twp + 16), X1 = q_ld(twp + 64), X1o = q_ld(twp + 80);
                    qcv a[4], b[4];
                    a[0] = q_mulc(v[4], W1); b[0] = q_mulc(w[4], X1); a[1] = q_mulc(v[5], W1o); b[1] = q_mulc(w[5], X1o);
                    a[2] = q_mjmulc(v[6], W1); b[2] = q_mjmulc(w[6], X1); a[3] = q_mjmulc(v[7], W1o); b[3] = q_mjmulc(w[7], X1o);
                    for (int i = 0; i < 4; ++i) {
                        const qcv e = v[i], f = w[i];
                        v[i] = q_add(e, a[i]); v[4 + i] = q_sub(e, a[i]);
                        w[i] = q_add(f, b[i]); w[4 + i] = q_sub(f, b[i]);
                    }
                } else {
                    q_bf8(v, q_ld(twp), q_ld(twp + 16), q_ld(twp + 32), q_ld(twp + 48));
                    q_bf8(w, q_ld(twp + 64), q_ld(twp + 80), q_ld(twp + 96), q_ld(twp + 112));
                }
                twp += 128;
                for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); q_st(p[i] + 16, w[i]); p[i] += 32; }
            }
        }
    }
}
__attribute__((noinline)) void r8_lib(double *data, uint32_t n, uint32_t len, const double *tw) { pq16_r8_stage(data, n, len, tw); }
// The inverse in breadth-first program order: level A of both quads, then level B, then C.
// Order 1: A(q0) A(q1) B(q0) B(q1) C;  order 2: products of a level first, then its sums.
template<int Order> inline void ibf8_bfs(qcv v[8], qcv W1, qcv W1o, qcv W2, qcv W4) {
    qcv b[8];
    if constexpr (Order == 1) {
        for (int h = 0; h < 8; h += 4) {
            qcv s = q_mulc(v[h + 1], W4);
            b[h] = q_add(v[h], s); b[h + 1] = q_sub(v[h], s);
            s = q_mulc(v[h + 3], W4);
            b[h + 2] = q_add(v[h + 2], s); b[h + 3] = q_sub(v[h + 2], s);
        }
        for (int h = 0; h < 8; h += 4) {
            qcv s = q_mulc(b[h + 2], W2);
            v[h] = q_add(b[h], s); v[h + 2] = q_sub(b[h], s);
            s = q_mulcj(b[h + 3], W2);
            v[h + 1] = q_add(b[h + 1], s); v[h + 3] = q_sub(b[h + 1], s);
        }
    } else {
        qcv s[4];
        s[0] = q_mulc(v[1], W4); s[1] = q_mulc(v[3], W4); s[2] = q_mulc(v[5], W4); s[3] = q_mulc(v[7], W4);
        for (int k = 0; k < 4; ++k) { b[2 * k] = q_add(v[2 * k], s[k]); b[2 * k + 1] = q_sub(v[2 * k], s[k]); }
        s[0] = q_mulc(b[2], W2); s[1] = q_mulcj(b[3], W2); s[2] = q_mulc(b[6], W2); s[3] = q_mulcj(b[7], W2);
        v[0] = q_add(b[0], s[0]); v[2] = q_sub(b[0], s[0]); v[1] = q_add(b[1], s[1]); v[3] = q_sub(b[1], s[1]);
        v[4] = q_add(b[4], s[2]); v[6] = q_sub(b[4], s[2]); v[5] = q_add(b[5], s[3]); v[7] = q_sub(b[5], s[3]);
    }
    const qcv o0 = q_mulc(v[4], W1), o1 = q_mulc(v[5], W1o), o2 = q_mjmulc(v[6], W1), o3 = q_mjmulc(v[7], W1o);
    const qcv e0 = v[0], e1 = v[1], e2 = v[2], e3 = v[3];
    v[0] = q_add(e0, o0); v[4] = q_sub(e0, o0); v[1] = q_add(e1, o1); v[5] = q_sub(e1, o1);
    v[2] = q_add(e2, o2); v[6] = q_sub(e2, o2); v[3] = q_add(e3, o3); v[7] = q_sub(e3, o3);
}
template<int Order> __attribute__((noinline)) void ir8_bfs(double *data, uint32_t n, uint32_t len, const double *tw) {
    const size_t st = 2u * size_t(len / 8u);
    for (uint32_t base = 0; base < n; base += len) {
        double *p[8];
        p[0] = data + 2u * size_t(base);
        for (int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
        const double *twp = tw;
        for (uint32_t t = 0; t < len / 64u; ++t) {
            qcv v[8];
            for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
            ibf8_bfs<Order>(v, q_ld(twp), q_ld(twp + 16), q_ld(twp + 32), q_ld(twp + 48));
            twp += 64;
            for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
        }
    }
}
// Software-pipelined inverse: level A of group t + 1 (loads and the W4 products) in the body
// that finishes group t (levels B and C), so FMA-pipe and add-pipe work alternate in program order.
inline void ilevA(qcv v[8], qcv W4) {
    for (int h = 0; h < 8; h += 4) {
        qcv s = q_mulc(v[h + 1], W4);
        const qcv a0 = v[h];
        v[h] = q_add(a0, s); v[h + 1] = q_sub(a0, s);
        s = q_mulc(v[h + 3], W4);
        const qcv a2 = v[h + 2];
        v[h + 2] = q_add(a2, s); v[h + 3] = q_sub(a2, s);
    }
}
inline void ilevBC(qcv v[8], qcv W1, qcv W1o, qcv W2) {
    for (int h = 0; h < 8; h += 4) {
        const qcv b0 = v[h], b1 = v[h + 1], b2 = v[h + 2], b3 = v[h + 3];
        qcv s = q_mulc(b2, W2);
        v[h] = q_add(b0, s); v[h + 2] = q_sub(b0, s);
        s = q_mulcj(b3, W2);
        v[h + 1] = q_add(b1, s); v[h + 3] = q_sub(b1, s);
    }
    const qcv o0 = q_mulc(v[4], W1), o1 = q_mulc(v[5], W1o), o2 = q_mjmulc(v[6], W1), o3 = q_mjmulc(v[7], W1o);
    const qcv e0 = v[0], e1 = v[1], e2 = v[2], e3 = v[3];
    v[0] = q_add(e0, o0); v[4] = q_sub(e0, o0); v[1] = q_add(e1, o1); v[5] = q_sub(e1, o1);
    v[2] = q_add(e2, o2); v[6] = q_sub(e2, o2); v[3] = q_add(e3, o3); v[7] = q_sub(e3, o3);
}
__attribute__((noinline)) void ir8_swp(double *data, uint32_t n, uint32_t len, const double *tw) {
    const size_t st = 2u * size_t(len / 8u);
    const uint32_t gc = len / 64u;
    for (uint32_t base = 0; base < n; base += len) {
        double *p[8];
        p[0] = data + 2u * size_t(base);
        for (int i = 1; i < 8; ++i) p[i] = p[i - 1] + st;
        const double *twp = tw;
        qcv v[8];
        for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
        ilevA(v, q_ld(twp + 48));
        for (uint32_t t = 0; t < gc; ++t) {
            qcv w[8];
            const bool more = t + 1 < gc;
            if (more) {
                for (int i = 0; i < 8; ++i) w[i] = q_ld(p[i] + 16);
                ilevA(w, q_ld(twp + 64 + 48));
            }
            ilevBC(v, q_ld(twp), q_ld(twp + 16), q_ld(twp + 32));
            for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
            twp += 64;
            if (more) for (int i = 0; i < 8; ++i) v[i] = w[i];
        }
    }
}
__attribute__((noinline)) void ir8_lib(double *data, uint32_t n, uint32_t len, const double *tw) { pq16_ir8_stage(data, n, len, tw); }

// the variant's table: per group {W1, W1o, W2, W4}, each plain {cos | sin} or ratio {c | t}
std::vector<double> table(uint32_t len, unsigned R) {
    const unsigned lg = unsigned(__builtin_ctz(len));
    const double *bank = root_bank::twiddle<true>(lg, false);
    const uint32_t g = len / 64u;
    std::vector<double> out(64u * size_t(g));
    for (uint32_t k = 0; k < g; ++k)
        for (unsigned b = 0; b < 4; ++b) {
            const bool ratio = b == 3 ? (R & 1) : b == 2 ? (R & 2) : (R & 4);
            for (unsigned l = 0; l < 8; ++l) {
                const size_t at = 64u * size_t(k) + 16u * b + l;
                long double re = bank[at], im = bank[at + 8];
                if (!ratio) { out[at] = double(re); out[at + 8] = double(im); continue; }
                if (b == 3 && k >= g / 2) { const long double x = re; re = im; im = -x; }   // W4 (-i)
                out[at] = double(re);
                out[at + 8] = double(im / re);
            }
        }
    return out;
}

using Fn = void (*)(double *, uint32_t, uint32_t, const double *);
Fn pick(unsigned R) {
    switch (R) {
    case 0: return ir8<0>; case 1: return ir8<1>; case 2: return ir8<2>; case 3: return ir8<3>;
    case 4: return ir8<4>; case 5: return ir8<5>; case 6: return ir8<6>; default: return ir8<7>;
    }
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: ir8 LEN SPAN lib|0..7|check [seconds]\n"); return 2; }
    const uint32_t len = uint32_t(std::atoi(argv[1])), span = uint32_t(std::atoi(argv[2]));
    const std::string v = argv[3];
    const double secs = argc > 4 ? std::atof(argv[4]) : 0.5;
    const unsigned lg = unsigned(__builtin_ctz(len));
    if (len < 256 || len > 32768 || span % len || !root_bank::twiddle<true>(lg, false)) { std::fprintf(stderr, "bad shape\n"); return 2; }
    const size_t nd = 2u * size_t(span);
    double *src = alloc(nd), *d = alloc(nd), *ref = alloc(nd);
    srand(1);
    for (size_t i = 0; i < nd; ++i) src[i] = double(rand()) / RAND_MAX - 0.5;
    const double *bank = root_bank::twiddle<true>(lg, false);
    if (v == "check") {
        std::memcpy(ref, src, nd * 8);
        ir8_lib(ref, span, len, bank);
        double mx = 0;
        for (size_t i = 0; i < nd; ++i) mx = std::fmax(mx, std::fabs(ref[i]));
        for (unsigned R = 0; R < 8; ++R) {
            const auto tab = table(len, R);
            double *tw = alloc(tab.size());
            std::memcpy(tw, tab.data(), tab.size() * 8);
            std::memcpy(d, src, nd * 8);
            pick(R)(d, span, len, tw);
            double e = 0;
            for (size_t i = 0; i < nd; ++i) e = std::fmax(e, std::fabs(d[i] - ref[i]));
            std::printf("R%u max |diff| / max |value| = %.3g\n", R, e / mx);
            std::free(tw);
        }
        struct { const char *name; Fn f, ref; } two[] = {{"ib", r8_two<true, 'b'>, ir8_lib}, {"ig", r8_two<true, 'g'>, ir8_lib},
                                                       {"fb", r8_two<false, 'b'>, r8_lib}, {"fg", r8_two<false, 'g'>, r8_lib},
                                                       {"bfs1", ir8_bfs<1>, ir8_lib}, {"bfs2", ir8_bfs<2>, ir8_lib},
                                                       {"swp", ir8_swp, ir8_lib}};
        for (auto &x : two) {
            std::memcpy(ref, src, nd * 8);
            x.ref(ref, span, len, bank);
            std::memcpy(d, src, nd * 8);
            x.f(d, span, len, bank);
            std::printf("%s identical: %s\n", x.name, std::memcmp(d, ref, nd * 8) ? "NO" : "yes");
        }
        return 0;
    }
    Fn f = ir8_lib;
    const double *tw = bank;
    if (v == "flib") f = r8_lib;
    else if (v == "ib") f = r8_two<true, 'b'>;
    else if (v == "ig") f = r8_two<true, 'g'>;
    else if (v == "fb") f = r8_two<false, 'b'>;
    else if (v == "fg") f = r8_two<false, 'g'>;
    else if (v == "bfs1") f = ir8_bfs<1>;
    else if (v == "bfs2") f = ir8_bfs<2>;
    else if (v == "swp") f = ir8_swp;
    else if (v != "lib") {
        const unsigned R = unsigned(std::atoi(v.c_str()));
        const auto tab = table(len, R);
        double *t = alloc(tab.size());
        std::memcpy(t, tab.data(), tab.size() * 8);
        tw = t;
        f = pick(R);
    }
    // blocks of 32 passes from a fresh copy (an unscaled inverse pass grows values up to 8x)
    std::vector<double> per;
    const double t_end = now_ns() + secs * 1e9;
    for (int warm = 0; now_ns() < t_end || per.size() < 15;) {
        std::memcpy(d, src, nd * 8);
        const double t0 = now_ns();
        for (int i = 0; i < 32; ++i) f(d, span, len, tw);
        const double dt = now_ns() - t0;
        if (warm++ >= 3) per.push_back(dt / 32);
    }
    std::sort(per.begin(), per.end());
    const double ns = per[per.size() / 2], grp = double(span / 64u);
    std::printf("%-4s len %5u span %6u  %8.1f ns/pass  %6.2f ns/group  %6.1f cycles/group @4.50\n", v.c_str(), len,
                span, ns, ns / grp, ns / grp * 4.50);
    return 0;
}
