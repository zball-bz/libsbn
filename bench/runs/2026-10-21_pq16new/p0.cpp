// SPDX-License-Identifier: LGPL-3.0-or-later
// P0 of the new PQ16 engine (docs/design/pq16-next.md section 8): the four-step structure with
// padded rows, M = 1, 16-bit unsigned digits, linear products and squares.
//
//   N = R x C complex points, n = C*r + c; rows are stored with a padded stride (rs doubles).
//   1. columns: per 8-column block, a DIF FFT of length R over the rows, vectorised across the
//      8 columns (one tile [8 re | 8 im] per row), roots broadcast scalars; then the diagonal
//      w_N^(c*k1). Decode (4 limbs -> 8 points) in front.
//   2. rows, per row pair (s, s') holding k1 and R - k1: the current engine's row kernels
//      (r22 + r8 stages + leaves, pi layout), the PQ pointwise across the pair, the inverse rows.
//   3. columns: inverse diagonal, DIT FFT of length R, the emit (one carry chain per row, the
//      current engine's q_pack2 / q_chain_step), 16 columns per pass.
//   4. close the row chains (q_chains_close with R fronts).
//
// Ideas from the research in ./research (four-step: Bailey 1990; padding: gwnum / Mlucas / duck.ac
// 1004; row-pair real-data unpacking: duck.ac 1004). No third-party code.
//
// usage: p0 check N C PAD             products against GMP (random, all-ones, alternating) + max error
//        p0 time an C PAD seconds     new vs current PQ16 (pfa-16u-M1-N), mul and sqr, alternated
#include "core/pq16.cpp"
#include <gmp.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <sys/mman.h>

using namespace sbn4::core::pq16;
namespace {

// 64-byte aligned double storage (the tile loads are aligned)
struct AlignedDoubles {
    double *p = nullptr;
    size_t n = 0;
    void resize(size_t k) { std::free(p); n = k; p = static_cast<double *>(std::aligned_alloc(64, (k * 8 + 63) / 64 * 64)); }
    double &operator[](size_t i) { return p[i]; }
    const double &operator[](size_t i) const { return p[i]; }
    ~AlignedDoubles() { std::free(p); }
};
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
uint32_t brev(uint32_t x, unsigned bits) { return pq16_bitrev(x, bits); }
qcv bcast(const double *w) { return qcv{ _mm512_set1_pd(w[0]), _mm512_set1_pd(w[1]) }; }

struct Engine {
    uint32_t N, R, C, lgN, lgR, lgC;
    size_t rs;                          // row stride, doubles
    std::vector<double> colw;           // per radix-8 stage: [j][s-1] (re, im), j < L/8
    std::vector<size_t> colw_at;        // stage -> offset in colw
    std::vector<uint32_t> colL;         // radix-8 stage lengths, descending
    unsigned tail;                      // 0, 2 or 4: the last (twiddle-free) radix-2/4 stage
    AlignedDoubles lv;                  // per storage row s: w_N^(l*k1), l = 0..7, as a tile [re | im]
    std::vector<double> rho;            // per storage row s: w_N^k1 (re, im)
    AlignedDoubles wc;                  // per storage tile v of a row: w_C^k2 at each lane, a tile
    AlignedDoubles Dt;                  // per pass p, storage row s, tile t: w_N^(8 (2p + t) k1) (re, im)
    mutable std::vector<q_chain> ch;    // one carry chain per row
    mutable double worst = 0;
    bool prefetch = !std::getenv("P0_PF") || std::atoi(std::getenv("P0_PF"));
    pq16_plan pl{};
    std::vector<unsigned char> plan_mem;
    sbn4::frame *plan_frame = nullptr;
    uint32_t leaf;

    Engine(uint32_t n, uint32_t c, unsigned pad_lines) : N(n), C(c) {
        R = N / C;
        lgN = __builtin_ctz(N); lgR = __builtin_ctz(R); lgC = __builtin_ctz(C);
        rs = 2 * size_t(C) + 8 * pad_lines;
        // column stages: radix 8 while at least 3 bits remain, then one radix-2/4 stage
        unsigned bits = lgR;
        uint32_t L = R;
        while (bits >= 3) {
            colw_at.push_back(colw.size());
            colL.push_back(L);
            for (uint32_t j = 0; j < L / 8; ++j)
                for (unsigned s = 1; s < 8; ++s) {
                    double re, im;
                    pq16_root(&re, &im, uint64_t(j) * (((s & 1) << 2) | (s & 2) | (s >> 2)), L);
                    colw.push_back(re); colw.push_back(im);
                }
            L /= 8; bits -= 3;
        }
        tail = bits ? 1u << bits : 0;
        // diagonal
        lv.resize(size_t(R) * 16);
        rho.resize(2 * size_t(R));
        for (uint32_t s = 0; s < R; ++s) {
            const uint32_t k1 = brev(s, lgR);
            for (unsigned l = 0; l < 8; ++l) pq16_root(&lv[16 * s + l], &lv[16 * s + 8 + l], uint64_t(l) * k1, N);
            pq16_root(&rho[2 * s], &rho[2 * s + 1], k1, N);
        }
        Dt.resize(size_t(R) * (C / 8) * 2);
        for (uint32_t p = 0; p < C / 16; ++p)
            for (uint32_t s = 0; s < R; ++s)
                for (unsigned t = 0; t < 2; ++t)
                    pq16_root(&Dt[4 * (size_t(p) * R + s) + 2 * t], &Dt[4 * (size_t(p) * R + s) + 2 * t + 1],
                              uint64_t(8) * (2 * p + t) * brev(s, lgR), N);
        ch.resize(R);
        // the row pointwise root w_C^k2 by storage position: tile v = 8g + q, lane t holds the
        // canonical bit-reversed position 64g + 8t + q (pi layout of the leaves)
        wc.resize(size_t(C) * 2);
        for (uint32_t v = 0; v < C / 8; ++v)
            for (unsigned t = 0; t < 8; ++t) {
                const uint32_t P = 64 * (v / 8) + 8 * t + (v % 8), k2 = brev(P, lgC);
                pq16_root(&wc[16 * v + t], &wc[16 * v + 8 + t], k2, C);
            }
        // the row kernels' plan (root bank pointers for C <= 2^17)
        plan_mem.resize(1 << 20);
        plan_frame = new sbn4::frame(plan_mem.data(), plan_mem.size());
        pl.builder = plan_frame;
        pq16_plan_ensure(&pl, C, 0);
        leaf = pq16_shape_of(C).leaf;
    }
    ~Engine() { delete plan_frame; }
    size_t bytes() const { return size_t(R) * rs * 8 + 4096; }

    // ---------------- columns ----------------
    // A pass covers the tile pair (2p, 2p+1), columns 16p .. 16p+15. The decode is fused into the
    // first stage, the diagonal w_N^(c k1) = Dt (scalar anchor w_N^(8 cb k1)) x lv[s] (tile
    // w_N^(l k1)) into the last forward / first inverse stage, the emit into the inverse pass.
    qcv decode_tile(const uint64_t *a, size_t an, uint32_t r, uint32_t cb) const {
        // row r, tile cb: points n = C r + 8 cb + l, i.e. limbs (C r + 8 cb) / 2 .. + 4
        const size_t first = (size_t(C) * r + 8 * cb) / 2;
        if (first >= an) return qcv{ _mm512_setzero_pd(), _mm512_setzero_pd() };
        const size_t avail = an - first;
        const __m256i raw = avail >= 4 ? _mm256_loadu_si256((const __m256i *)(a + first))
                                       : _mm256_maskz_loadu_epi64(__mmask8((1u << avail) - 1), a + first);
        const __m512i w = _mm512_cvtepu32_epi64(raw);
        return qcv{ _mm512_cvtepu64_pd(_mm512_and_si512(w, _mm512_set1_epi64(0xffff))),
                    _mm512_cvtepu64_pd(_mm512_srli_epi64(w, 16)) };
    }
    qcv diag(uint32_t p, uint32_t s, unsigned t) const {
        return q_mul(q_ld(&lv[16 * s]), bcast(&Dt[4 * (size_t(p) * R + s) + 2 * t]));
    }
    // DFT8 of (v0, v1, v2, v3, 0, 0, 0, 0): q_dft8 with the first level's zero operands removed
    static void dft8_half(qcv v[8]) {
        const sb_dvec c = sb_set1_d(PQ16_C8);
        const qcv e0 = v[0], o0 = v[0], e1 = v[1], d1 = v[1], e2 = v[2], e3 = v[3], d3 = v[3];
        const qcv o2 = { sb_sub(sb_dzero(), v[2].im), v[2].re };
        sb_dvec u1r = sb_sub(d1.re, d1.im), u1i = sb_add(d1.re, d1.im);
        sb_dvec a3 = sb_add(d3.re, d3.im), b3 = sb_sub(d3.re, d3.im);
        qcv s1 = { sb_sub(u1r, a3), sb_add(u1i, b3) };
        qcv t1 = { sb_sub(b3, u1i), sb_add(u1r, a3) };
        qcv ee0 = q_add(e0, e2), eo0 = q_sub(e0, e2);
        qcv ee1 = q_add(e1, e3);
        qcv eo1 = { sb_sub(e3.im, e1.im), sb_sub(e1.re, e3.re) };
        qcv oe0 = q_add(o0, o2), oo0 = q_sub(o0, o2);
        v[0] = q_add(ee0, ee1); v[1] = q_sub(ee0, ee1);
        v[2] = q_add(eo0, eo1); v[3] = q_sub(eo0, eo1);
        v[4] = qcv{ fmadd(c, s1.re, oe0.re), fmadd(c, s1.im, oe0.im) };
        v[5] = qcv{ fnmadd(c, s1.re, oe0.re), fnmadd(c, s1.im, oe0.im) };
        v[6] = qcv{ fmadd(c, t1.re, oo0.re), fmadd(c, t1.im, oo0.im) };
        v[7] = qcv{ fnmadd(c, t1.re, oo0.re), fnmadd(c, t1.im, oo0.im) };
    }
    // forward radix-8 DIF stage of length L over the pass; ld(row, t) / st(row, t, v)
    template<bool Half, class LD, class ST>
    [[gnu::always_inline]] void r8_fwd(size_t st_i, LD &&ld, ST &&st) const {
        const uint32_t L = colL[st_i], q = L / 8;
        const double *T = &colw[colw_at[st_i]];
        for (uint32_t b = 0; b < R; b += L)
            for (uint32_t j = 0; j < q; ++j)
                for (unsigned t = 0; t < 2; ++t) {
                    qcv x[8];
                    for (int m = 0; m < (Half ? 4 : 8); ++m) x[m] = ld(b + j + m * q, t);
                    if constexpr (Half) dft8_half(x); else q_dft8(x);
                    if (j)
                        for (int k = 1; k < 8; ++k) x[k] = q_mul(x[k], bcast(T + 14 * j + 2 * (k - 1)));
                    for (int m = 0; m < 8; ++m) st(b + j + m * q, t, x[m]);
                }
    }
    template<class LD, class ST>
    [[gnu::always_inline]] void r8_inv(size_t st_i, LD &&ld, ST &&st) const {
        const uint32_t L = colL[st_i], q = L / 8;
        const double *T = &colw[colw_at[st_i]];
        for (uint32_t b = 0; b < R; b += L)
            for (uint32_t j = 0; j < q; ++j)
                for (unsigned t = 0; t < 2; ++t) {
                    qcv x[8];
                    for (int m = 0; m < 8; ++m) x[m] = ld(b + j + m * q, t);
                    if (j)
                        for (int k = 1; k < 8; ++k) x[k] = q_mulc(x[k], bcast(T + 14 * j + 2 * (k - 1)));
                    q_idft8(x);
                    for (int m = 0; m < 8; ++m) st(b + j + m * q, t, x[m]);
                }
    }
    template<class LD, class ST>
    [[gnu::always_inline]] void tail_fwd(LD &&ld, ST &&st) const {
        for (uint32_t b = 0; b < R; b += tail)
            for (unsigned t = 0; t < 2; ++t) {
                if (tail == 2) {
                    const qcv x0 = ld(b, t), x1 = ld(b + 1, t);
                    st(b, t, q_add(x0, x1)); st(b + 1, t, q_sub(x0, x1));
                } else {
                    const qcv x0 = ld(b, t), x1 = ld(b + 1, t), x2 = ld(b + 2, t), x3 = ld(b + 3, t);
                    const qcv a = q_add(x0, x2), bb = q_sub(x0, x2), c = q_add(x1, x3), d = q_sub(x1, x3);
                    st(b, t, q_add(a, c)); st(b + 1, t, q_sub(a, c));
                    st(b + 2, t, qcv{ _mm512_sub_pd(bb.re, d.im), _mm512_add_pd(bb.im, d.re) });
                    st(b + 3, t, qcv{ _mm512_add_pd(bb.re, d.im), _mm512_sub_pd(bb.im, d.re) });
                }
            }
    }
    template<class LD, class ST>
    [[gnu::always_inline]] void tail_inv(LD &&ld, ST &&st) const {
        for (uint32_t b = 0; b < R; b += tail)
            for (unsigned t = 0; t < 2; ++t) {
                if (tail == 2) {
                    const qcv x0 = ld(b, t), x1 = ld(b + 1, t);
                    st(b, t, q_add(x0, x1)); st(b + 1, t, q_sub(x0, x1));
                } else {
                    const qcv v0 = ld(b, t), v1 = ld(b + 1, t), v2 = ld(b + 2, t), v3 = ld(b + 3, t);
                    const qcv a = q_add(v0, v1), bb = q_sub(v0, v1), c = q_add(v2, v3), d = q_sub(v2, v3);
                    st(b, t, q_add(a, c)); st(b + 2, t, q_sub(a, c));
                    st(b + 1, t, qcv{ _mm512_add_pd(bb.re, d.im), _mm512_sub_pd(bb.im, d.re) });
                    st(b + 3, t, qcv{ _mm512_sub_pd(bb.re, d.im), _mm512_add_pd(bb.im, d.re) });
                }
            }
    }
    template<bool Half, bool Prefetch = true> [[gnu::noinline]] void col_fwd(double *X, const uint64_t *a, size_t an, uint32_t p) const {
        double *base = X + 32 * size_t(p);
        auto mem_ld = [&](uint32_t r, unsigned t) { return q_ld(base + r * rs + 16 * t); };
        auto mem_st = [&](uint32_t r, unsigned t, qcv v) { q_st(base + r * rs + 16 * t, v); };
        const bool pf = p + 1 < C / 16;
        auto dec_ld = [&](uint32_t r, unsigned t) {
            if (t == 0 && pf && Prefetch) {
                // the next pass's lines of this row (written) and its limbs (read)
                const double *q = base + r * rs + 32;
                for (int l = 0; l < 4; ++l) __builtin_prefetch(q + 8 * l, 1, 3);
                const size_t nx = (size_t(C) * r + 16 * (p + 1)) / 2;
                if (nx < an) __builtin_prefetch(a + nx, 0, 3);
            }
            return decode_tile(a, an, r, 2 * p + t);
        };
        auto diag_st = [&](uint32_t s, unsigned t, qcv v) { q_st(base + s * rs + 16 * t, q_mul(v, diag(p, s, t))); };
        const size_t n8 = colL.size();
        if (!n8) { tail_fwd(dec_ld, diag_st); return; }
        if (n8 == 1 && !tail) { r8_fwd<Half>(0, dec_ld, diag_st); return; }
        r8_fwd<Half>(0, dec_ld, mem_st);
        for (size_t i = 1; i < n8; ++i) {
            if (i + 1 == n8 && !tail) r8_fwd<false>(i, mem_ld, diag_st);
            else r8_fwd<false>(i, mem_ld, mem_st);
        }
        if (tail) tail_fwd(mem_ld, diag_st);
    }
    // inverse pass with the emit: rows r of the pair -> 8 limbs at r C/2 + 8p, one carry chain per row
    template<bool Fits, bool Measure, bool Prefetch = true>
    [[gnu::noinline]] void col_inv(double *X, uint32_t p, uint64_t *rp, int64_t rl, q_chain *ch) const {
        double *base = X + 32 * size_t(p);
        auto mem_ld = [&](uint32_t r, unsigned t) { return q_ld(base + r * rs + 16 * t); };
        auto mem_st = [&](uint32_t r, unsigned t, qcv v) { q_st(base + r * rs + 16 * t, v); };
        const bool pf = p + 1 < C / 16;
        auto diag_ld = [&](uint32_t s, unsigned t) {
            if (t == 0 && pf && Prefetch) {
                const double *q = base + s * rs + 32;
                for (int l = 0; l < 4; ++l) __builtin_prefetch(q + 8 * l, 1, 3);
            }
            return q_mulc(q_ld(base + s * rs + 16 * t), diag(p, s, t));
        };
        const size_t n8 = colL.size();
        if (tail) { tail_inv(diag_ld, mem_st); for (size_t i = n8; i-- > 0;) r8_inv(i, mem_ld, mem_st); }
        else {
            r8_inv(n8 - 1, diag_ld, mem_st);
            for (size_t i = n8 - 1; i-- > 0;) r8_inv(i, mem_ld, mem_st);
        }
        __m512d w = _mm512_setzero_pd();
        for (uint32_t r = 0; r < R; ++r) {
            const int64_t off = int64_t(r) * (C / 2) + 8 * int64_t(p);
            if (off >= rl) break;
            const qcv t0 = mem_ld(r, 0), t1 = mem_ld(r, 1);
            if constexpr (Measure) {
                const __m512d am = _mm512_castsi512_pd(_mm512_set1_epi64(0x7fffffffffffffffll));
                for (const __m512d z : { t0.re, t0.im, t1.re, t1.im })
                    w = _mm512_max_pd(w, _mm512_and_pd(_mm512_sub_pd(z, _mm512_roundscale_pd(z, 0)), am));
            }
            const auto out = q_chain_step(&ch[r], q_pack2<Fits>(t0, t1));
            q_st_tail(rp + off, out, rl - off);
        }
        if constexpr (Measure) worst = std::max(worst, _mm512_reduce_max_pd(w));
    }

    // ---------------- rows ----------------
    void row_fwd(double *p) const { pq16_mem_r22(p, C, pl.tw22[lgC]); pq16_fwd_core(p, C, &pl); }
    void row_inv_after_leaves(double *p) const { pq16_inv_r8_only(p, C, &pl); pq16_mem_ir22(p, C, pl.tw22[lgC]); }
    // PQ pointwise across storage rows s (k1) and s2 (R - k1), s != s2 or the self-reversed row R/2
    template<bool Sq> void pair_pointwise(double *A, const double *B, uint32_t s, uint32_t s2) const {
        const double sc_d = 1.0 / N;
        const sb_dvec sc = _mm512_set1_pd(sc_d), qsc = _mm512_set1_pd(0.25 * sc_d);
        double *x0 = A + s * rs, *x1 = A + s2 * rs;
        const double *y0 = B + s * rs, *y1 = B + s2 * rs;
        const qcv rh = bcast(&rho[2 * s]);
        const sb_dvec one = _mm512_set1_pd(1.0);
        const uint32_t tiles = C / 8, vend = s == s2 ? tiles / 2 : tiles;
        for (uint32_t v = 0; v < vend; ++v) {
            const uint32_t v2 = tiles - 1 - v;
            const qcv g = q_mul(q_ld(&wc[16 * v]), rh);
            const qcv w = { _mm512_add_pd(one, g.re), g.im };
            const qcv x = q_ld(x0 + 16 * v), xn = q_rev(q_ld(x1 + 16 * v2));
            qcv outl, outr;
            if constexpr (Sq) q_pq_pair_sq(&outl, &outr, x, xn, w, sc, qsc);
            else q_pq_pair(&outl, &outr, x, xn, q_ld(y0 + 16 * v), q_rev(q_ld(y1 + 16 * v2)), w, sc, qsc);
            q_st(x0 + 16 * v, outl);
            q_st(x1 + 16 * v2, q_rev(outr));
        }
    }
    template<bool Sq> [[gnu::noinline]] void rows(double *A, double *B) const {
        for (uint32_t s = 0; s < R; ++s) {
            const uint32_t k1 = brev(s, lgR), s2 = brev((R - k1) & (R - 1), lgR);
            if (s2 < s) continue;
            row_fwd(A + s * rs);
            if (s2 != s) row_fwd(A + s2 * rs);
            if constexpr (!Sq) { row_fwd(B + s * rs); if (s2 != s) row_fwd(B + s2 * rs); }
            if (k1 == 0) {
                pq16_pointwise_ileaves(A + s * rs, Sq ? A + s * rs : B + s * rs, C, 1.0 / N, leaf, &pl);
            } else {
                pair_pointwise<Sq>(A, Sq ? A : B, s, s2);
                pq16_ileaf_run(A + s * rs, C, leaf, &pl);
                if (s2 != s) pq16_ileaf_run(A + s2 * rs, C, leaf, &pl);
            }
            row_inv_after_leaves(A + s * rs);
            if (s2 != s) row_inv_after_leaves(A + s2 * rs);
        }
    }

    // the product: r = a * b (an + bn limbs), X/Y scratch planes; with Measure the max rounding distance
    template<bool Measure = false>
    double multiply(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b, size_t bn, double *X, double *Y,
                    double *phase) const {
        const bool sq = a == b && an == bn;
        const uint32_t P = C / 16, half_rows = R / 2;
        const auto used = [&](size_t n) { return (n + C / 2 - 1) / (C / 2); };   // rows holding operand limbs
        double t0 = now_ns();
        const auto fwd = [&](double *Z, const uint64_t *z, size_t zn) {
            const bool half = used(zn) <= half_rows && colL.size();
            for (uint32_t p = 0; p < P; ++p)
                if (half) prefetch ? col_fwd<true, true>(Z, z, zn, p) : col_fwd<true, false>(Z, z, zn, p);
                else prefetch ? col_fwd<false, true>(Z, z, zn, p) : col_fwd<false, false>(Z, z, zn, p);
        };
        fwd(X, a, an);
        if (!sq) fwd(Y, b, bn);
        double t1 = now_ns();
        if (sq) rows<true>(X, X); else rows<false>(X, Y);
        double t2 = now_ns();
        const int64_t rl = int64_t(an + bn);
        for (uint32_t i = 0; i < R; ++i) { ch[i].prev_hi = sb_zero(); ch[i].cin = 0; }
        worst = 0;
        for (uint32_t p = 0; p < P; ++p)
            if (N <= 65536) prefetch ? col_inv<true, Measure, true>(X, p, r, rl, ch.data()) : col_inv<true, Measure, false>(X, p, r, rl, ch.data());
            else prefetch ? col_inv<false, Measure, true>(X, p, r, rl, ch.data()) : col_inv<false, Measure, false>(X, p, r, rl, ch.data());
        double t3 = now_ns();
        const int ok = q_chains_close(r, rl, ch.data(), R, C / 2);
        double t4 = now_ns();
        if (!ok) std::fprintf(stderr, "carry past the product\n");
        if (phase) { phase[0] += t1 - t0; phase[1] += t2 - t1; phase[2] += t3 - t2; phase[3] += t4 - t3; }
        return worst;
    }
};

// P0_HUGE=1: 2 MiB aligned and MADV_HUGEPAGE (a TLB experiment; the library cannot choose the caller's pages)
double *alloc_doubles(size_t n) {
    const bool huge = std::getenv("P0_HUGE") && std::atoi(std::getenv("P0_HUGE"));
    const size_t align = huge ? (2u << 20) : 4096, bytes = (n * 8 + align - 1) / align * align;
    void *p = std::aligned_alloc(align, bytes);
    if (huge) madvise(p, bytes, MADV_HUGEPAGE);
    std::memset(p, 0, bytes);
    return static_cast<double *>(p);
}
uint64_t xs = 0x9e3779b97f4a7c15ull;
uint64_t rnd() { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return xs; }

}  // namespace

int main(int argc, char **argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: p0 check N C PAD | p0 time an C PAD seconds\n"); return 2; }
    const bool check = !std::strcmp(argv[1], "check");
    const uint32_t C = uint32_t(std::atoi(argv[3]));
    const unsigned pad = unsigned(std::atoi(argv[4]));
    if (check) {
        const uint32_t N = uint32_t(std::atoi(argv[2]));
        Engine E(N, C, pad);
        const size_t an = N / 4;   // capacity: 2(an + bn) points = N
        std::vector<uint64_t> a(an), b(an), r(2 * an), g(2 * an);
        double *X = alloc_doubles(E.bytes() / 8), *Y = alloc_doubles(E.bytes() / 8);
        for (int pat = 0; pat < 4; ++pat) {
            for (size_t i = 0; i < an; ++i) {
                a[i] = pat == 0 ? rnd() : pat == 1 ? ~0ull : pat == 2 ? (i & 1 ? 0 : ~0ull) : rnd() | 0x8000800080008000ull;
                b[i] = pat == 0 ? rnd() : pat == 1 ? ~0ull : pat == 2 ? (i & 1 ? 0 : ~0ull) : rnd() | 0x8000800080008000ull;
            }
            for (int sq = 0; sq < 2; ++sq) {
                const uint64_t *bp = sq ? a.data() : b.data();
                const double worst = E.multiply<true>(r.data(), a.data(), an, bp, an, X, Y, nullptr);
                if (sq) mpn_sqr(g.data(), a.data(), an); else mpn_mul(g.data(), a.data(), an, bp, an);
                const bool ok = !std::memcmp(r.data(), g.data(), 16 * an);
                std::printf("N=%u R=%u C=%u pad=%u pattern=%d %s: %s, max error %.6g\n", N, E.R, C, pad, pat,
                            sq ? "sqr" : "mul", ok ? "ok" : "WRONG", worst);
            }
        }
        return 0;
    }
    const size_t an = std::strtoull(argv[2], nullptr, 10);
    const double seconds = std::atof(argv[5]);
    uint32_t N = 512;
    while (N < 4 * an) N *= 2;
    Engine E(N, C, pad);
    std::vector<uint64_t> a(an), b(an), r(2 * an), g(2 * an);
    for (auto &x : a) x = rnd();
    for (auto &x : b) x = rnd();
    double *X = alloc_doubles(E.bytes() / 8), *Y = alloc_doubles(E.bytes() / 8);
    // the current engine on the same transform: pfa-16u-M1-N
    sbn4::core::pq16_shape s{N, N, 1, false, Recipe::PfaPQ, 16, false};
    const size_t tb = sbn4::core::pq16_table_bytes(s) + 4096, sb = sbn4::core::pq16_scratch_bytes(s, an, an);
    void *tmem = std::aligned_alloc(4096, (tb + 4095) / 4096 * 4096), *smem = std::aligned_alloc(4096, (sb + 4095) / 4096 * 4096);
    sbn4::frame tf(tmem, tb);
    const auto *T = sbn4::core::pq16_prepare(tf, s);
    const char *only_op = std::getenv("P0_OP");
    for (int sq = 0; sq < 2; ++sq) {
        if (only_op && std::strcmp(only_op, sq ? "sqr" : "mul")) continue;
        const uint64_t *bp = sq ? a.data() : b.data();
        double tn = 1e300, to = 1e300, ph[4] = {0, 0, 0, 0};
        long calls_n = 0, calls_o = 0;
        const char *only = std::getenv("P0_ONLY");
        const bool run_new = !only || !std::strcmp(only, "new"), run_cur = !only || !std::strcmp(only, "cur");
        for (int round = 0; round < 10; ++round) {
            double t0 = now_ns(); long k = 0;
            if (run_new) do { E.multiply(r.data(), a.data(), an, bp, an, X, Y, ph); ++k; } while (now_ns() - t0 < seconds * 1e8);
            tn = std::min(tn, (now_ns() - t0) / std::max(k, 1l)); calls_n += k;
            t0 = now_ns(); k = 0;
            if (run_cur) do { sbn4::core::mul_pq16(g.data(), a.data(), an, bp, an, *T, smem, sb); ++k; } while (now_ns() - t0 < seconds * 1e8);
            to = std::min(to, (now_ns() - t0) / std::max(k, 1l)); calls_o += k;
        }
        if (sq) mpn_sqr(g.data(), a.data(), an); else mpn_mul(g.data(), a.data(), an, bp, an);
        const bool ok = !std::memcmp(r.data(), g.data(), 16 * an);
        std::printf("%s an=%zu N=%u R=%u C=%u pad=%u: new %.0f ns, current %.0f ns, new/current %.3f %s | phases: "
                    "columns fwd %.0f, rows %.0f, columns inv %.0f, close %.0f ns | calls %ld\n",
                    sq ? "sqr" : "mul", an, N, E.R, C, pad, tn, to, tn / to, ok ? "" : "WRONG", ph[0] / calls_n,
                    ph[1] / calls_n, ph[2] / calls_n, ph[3] / calls_n, run_new ? calls_n : calls_o);
    }
    return 0;
}
