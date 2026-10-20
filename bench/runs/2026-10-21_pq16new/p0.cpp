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
//   3. columns: inverse diagonal, DIT FFT of length R, rounding into an int64 coefficient array.
//   4. carry pass (P0a: separate; the fused emit with a carry table is P1).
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
    std::vector<double> coarse, fine;   // w_N^e = coarse[e >> fb] * fine[e & (2^fb - 1)]
    unsigned fb;
    std::vector<double> rho;            // per storage row s: w_N^k1 (re, im)
    AlignedDoubles wc;                  // per storage tile v of a row: w_C^k2 at each lane, a tile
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
        fb = (lgN + 1) / 2;
        fine.resize(2u << fb);
        coarse.resize(2 * (size_t(N) >> fb));
        for (uint32_t e = 0; e < (1u << fb); ++e) pq16_root(&fine[2 * e], &fine[2 * e + 1], e, N);
        for (uint32_t e = 0; e < (N >> fb); ++e) pq16_root(&coarse[2 * e], &coarse[2 * e + 1], uint64_t(e) << fb, N);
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

    // anchor w_N^e as a scalar pair
    void anchor(uint64_t e, double &re, double &im) const {
        e &= N - 1;
        const double *a = &coarse[2 * (e >> fb)], *b = &fine[2 * (e & ((1u << fb) - 1))];
        re = a[0] * b[0] - a[1] * b[1];
        im = a[0] * b[1] + a[1] * b[0];
    }

    // ---------------- columns ----------------
    [[gnu::noinline]] void decode(double *X, const uint64_t *a, size_t an, uint32_t cb) const {
        // row r, tile cb: points n = C r + 8 cb + l, i.e. limbs (C r + 8 cb) / 2 .. + 4
        for (uint32_t r = 0; r < R; ++r) {
            const size_t first = (size_t(C) * r + 8 * cb) / 2;
            double *p = X + r * rs + 16 * cb;
            if (first >= an) { q_st(p, qcv{ _mm512_setzero_pd(), _mm512_setzero_pd() }); continue; }
            const size_t avail = an - first;
            const __m256i raw = avail >= 4 ? _mm256_loadu_si256((const __m256i *)(a + first))
                                           : _mm256_maskz_loadu_epi64(__mmask8((1u << avail) - 1), a + first);
            const __m512i w = _mm512_cvtepu32_epi64(raw);
            const __m512i re = _mm512_and_si512(w, _mm512_set1_epi64(0xffff)), im = _mm512_srli_epi64(w, 16);
            q_st(p, qcv{ _mm512_cvtepu64_pd(re), _mm512_cvtepu64_pd(im) });
        }
    }
    [[gnu::noinline]] void col_fwd(double *X, uint32_t cb) const {
        double *base = X + 16 * cb;
        for (size_t st = 0; st < colL.size(); ++st) {
            const uint32_t L = colL[st], q = L / 8;
            const double *T = &colw[colw_at[st]];
            for (uint32_t b = 0; b < R; b += L)
                for (uint32_t j = 0; j < q; ++j) {
                    double *p0 = base + (b + j) * rs;
                    qcv x[8];
                    for (int m = 0; m < 8; ++m) x[m] = q_ld(p0 + m * q * rs);
                    q_dft8(x);
                    if (j)
                        for (int s = 1; s < 8; ++s) x[s] = q_mul(x[s], bcast(T + 14 * j + 2 * (s - 1)));
                    for (int m = 0; m < 8; ++m) q_st(p0 + m * q * rs, x[m]);
                }
        }
        if (tail == 2)
            for (uint32_t b = 0; b < R; b += 2) {
                double *p0 = base + b * rs, *p1 = p0 + rs;
                qcv x0 = q_ld(p0), x1 = q_ld(p1);
                q_st(p0, q_add(x0, x1)); q_st(p1, q_sub(x0, x1));
            }
        else if (tail == 4)
            for (uint32_t b = 0; b < R; b += 4) {
                double *p = base + b * rs;
                qcv x0 = q_ld(p), x1 = q_ld(p + rs), x2 = q_ld(p + 2 * rs), x3 = q_ld(p + 3 * rs);
                qcv a = q_add(x0, x2), bb = q_sub(x0, x2), c = q_add(x1, x3), d = q_sub(x1, x3);
                q_st(p, q_add(a, c)); q_st(p + rs, q_sub(a, c));
                q_st(p + 2 * rs, qcv{ _mm512_sub_pd(bb.re, d.im), _mm512_add_pd(bb.im, d.re) });
                q_st(p + 3 * rs, qcv{ _mm512_add_pd(bb.re, d.im), _mm512_sub_pd(bb.im, d.re) });
            }
        // diagonal: storage row s holds k1 = brev(s); lanes are columns c = 8 cb + l
        for (uint32_t s = 0; s < R; ++s) {
            const uint32_t k1 = brev(s, lgR);
            if (!k1) continue;
            double ar, ai;
            anchor(uint64_t(k1) * 8 * cb, ar, ai);
            const qcv t = q_mul(q_ld(&lv[16 * s]), qcv{ _mm512_set1_pd(ar), _mm512_set1_pd(ai) });
            double *p = base + s * rs;
            q_st(p, q_mul(q_ld(p), t));
        }
    }
    [[gnu::noinline]] void col_inv(double *X, uint32_t cb) const {
        double *base = X + 16 * cb;
        for (uint32_t s = 0; s < R; ++s) {
            const uint32_t k1 = brev(s, lgR);
            if (!k1) continue;
            double ar, ai;
            anchor(uint64_t(k1) * 8 * cb, ar, ai);
            const qcv t = q_mul(q_ld(&lv[16 * s]), qcv{ _mm512_set1_pd(ar), _mm512_set1_pd(ai) });
            double *p = base + s * rs;
            q_st(p, q_mulc(q_ld(p), t));
        }
        if (tail == 2)
            for (uint32_t b = 0; b < R; b += 2) {
                double *p0 = base + b * rs, *p1 = p0 + rs;
                qcv x0 = q_ld(p0), x1 = q_ld(p1);
                q_st(p0, q_add(x0, x1)); q_st(p1, q_sub(x0, x1));
            }
        else if (tail == 4)
            for (uint32_t b = 0; b < R; b += 4) {
                double *p = base + b * rs;
                qcv v0 = q_ld(p), v1 = q_ld(p + rs), v2 = q_ld(p + 2 * rs), v3 = q_ld(p + 3 * rs);
                qcv a = q_add(v0, v1), bb = q_sub(v0, v1), c = q_add(v2, v3), d = q_sub(v2, v3);
                q_st(p, q_add(a, c)); q_st(p + 2 * rs, q_sub(a, c));
                q_st(p + rs, qcv{ _mm512_add_pd(bb.re, d.im), _mm512_sub_pd(bb.im, d.re) });
                q_st(p + 3 * rs, qcv{ _mm512_sub_pd(bb.re, d.im), _mm512_add_pd(bb.im, d.re) });
            }
        for (size_t st = colL.size(); st-- > 0;) {
            const uint32_t L = colL[st], q = L / 8;
            const double *T = &colw[colw_at[st]];
            for (uint32_t b = 0; b < R; b += L)
                for (uint32_t j = 0; j < q; ++j) {
                    double *p0 = base + (b + j) * rs;
                    qcv x[8];
                    for (int m = 0; m < 8; ++m) x[m] = q_ld(p0 + m * q * rs);
                    if (j)
                        for (int s = 1; s < 8; ++s) x[s] = q_mulc(x[s], bcast(T + 14 * j + 2 * (s - 1)));
                    q_idft8(x);
                    for (int m = 0; m < 8; ++m) q_st(p0 + m * q * rs, x[m]);
                }
        }
    }
    // rounding into the coefficient array (P0a); returns the largest distance to an integer
    [[gnu::noinline]] double round_out(const double *X, uint32_t cb, int64_t *coef, size_t ncoef) const {
        __m512d worst = _mm512_setzero_pd();
        const __m512d absmask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7fffffffffffffffll));
        for (uint32_t r = 0; r < R; ++r) {
            const size_t n0 = size_t(C) * r + 8 * cb;
            if (2 * n0 >= ncoef) break;
            const qcv z = q_ld(X + r * rs + 16 * cb);
            const __m512d rr = _mm512_roundscale_pd(z.re, 0), ri = _mm512_roundscale_pd(z.im, 0);
            worst = _mm512_max_pd(worst, _mm512_and_pd(_mm512_sub_pd(z.re, rr), absmask));
            worst = _mm512_max_pd(worst, _mm512_and_pd(_mm512_sub_pd(z.im, ri), absmask));
            alignas(64) int64_t e[8], o[8];
            _mm512_store_si512(e, _mm512_cvtpd_epi64(rr));
            _mm512_store_si512(o, _mm512_cvtpd_epi64(ri));
            for (int l = 0; l < 8; ++l) {
                const size_t k = 2 * (n0 + l);
                if (k < ncoef) coef[k] = e[l];
                if (k + 1 < ncoef) coef[k + 1] = o[l];
            }
        }
        return _mm512_reduce_max_pd(worst);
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

    // the product: r = a * b (an + bn limbs), X/Y scratch planes; returns the max rounding distance
    double multiply(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b, size_t bn, double *X, double *Y,
                    int64_t *coef, double *phase) const {
        const bool sq = a == b && an == bn;
        double t0 = now_ns();
        for (uint32_t cb = 0; cb < C / 8; ++cb) { decode(X, a, an, cb); col_fwd(X, cb); }
        if (!sq) for (uint32_t cb = 0; cb < C / 8; ++cb) { decode(Y, b, bn, cb); col_fwd(Y, cb); }
        double t1 = now_ns();
        if (sq) rows<true>(X, X); else rows<false>(X, Y);
        double t2 = now_ns();
        const size_t ncoef = 4 * (an + bn);
        double worst = 0;
        for (uint32_t cb = 0; cb < C / 8; ++cb) { col_inv(X, cb); worst = std::max(worst, round_out(X, cb, coef, ncoef)); }
        double t3 = now_ns();
        // carry pass: base-2^16 coefficients -> limbs
        int64_t carry = 0;
        for (size_t k = 0; k < an + bn; ++k) {
            uint64_t limb = 0;
            for (unsigned d = 0; d < 4; ++d) {
                const __int128 t = __int128(coef[4 * k + d]) + carry;
                limb |= uint64_t(uint16_t(t)) << (16 * d);
                carry = int64_t(t >> 16);
            }
            r[k] = limb;
        }
        double t4 = now_ns();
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
        std::vector<int64_t> coef(4 * 2 * an);
        double *X = alloc_doubles(E.bytes() / 8), *Y = alloc_doubles(E.bytes() / 8);
        for (int pat = 0; pat < 4; ++pat) {
            for (size_t i = 0; i < an; ++i) {
                a[i] = pat == 0 ? rnd() : pat == 1 ? ~0ull : pat == 2 ? (i & 1 ? 0 : ~0ull) : rnd() | 0x8000800080008000ull;
                b[i] = pat == 0 ? rnd() : pat == 1 ? ~0ull : pat == 2 ? (i & 1 ? 0 : ~0ull) : rnd() | 0x8000800080008000ull;
            }
            for (int sq = 0; sq < 2; ++sq) {
                const uint64_t *bp = sq ? a.data() : b.data();
                const double worst = E.multiply(r.data(), a.data(), an, bp, an, X, Y, coef.data(), nullptr);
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
    std::vector<int64_t> coef(8 * an);
    double *X = alloc_doubles(E.bytes() / 8), *Y = alloc_doubles(E.bytes() / 8);
    // the current engine on the same transform: pfa-16u-M1-N
    sbn4::core::pq16_shape s{N, N, 1, false, Recipe::PfaPQ, 16, false};
    const size_t tb = sbn4::core::pq16_table_bytes(s) + 4096, sb = sbn4::core::pq16_scratch_bytes(s, an, an);
    void *tmem = std::aligned_alloc(4096, (tb + 4095) / 4096 * 4096), *smem = std::aligned_alloc(4096, (sb + 4095) / 4096 * 4096);
    sbn4::frame tf(tmem, tb);
    const auto *T = sbn4::core::pq16_prepare(tf, s);
    for (int sq = 0; sq < 2; ++sq) {
        const uint64_t *bp = sq ? a.data() : b.data();
        double tn = 1e300, to = 1e300, ph[4] = {0, 0, 0, 0};
        long calls_n = 0;
        const char *only = std::getenv("P0_ONLY");
        const bool run_new = !only || !std::strcmp(only, "new"), run_cur = !only || !std::strcmp(only, "cur");
        for (int round = 0; round < 10; ++round) {
            double t0 = now_ns(); long k = 0;
            if (run_new) do { E.multiply(r.data(), a.data(), an, bp, an, X, Y, coef.data(), ph); ++k; } while (now_ns() - t0 < seconds * 1e8);
            tn = std::min(tn, (now_ns() - t0) / std::max(k, 1l)); calls_n += k;
            t0 = now_ns(); k = 0;
            if (run_cur) do { sbn4::core::mul_pq16(g.data(), a.data(), an, bp, an, *T, smem, sb); ++k; } while (now_ns() - t0 < seconds * 1e8);
            to = std::min(to, (now_ns() - t0) / std::max(k, 1l));
        }
        if (sq) mpn_sqr(g.data(), a.data(), an); else mpn_mul(g.data(), a.data(), an, bp, an);
        const bool ok = !std::memcmp(r.data(), g.data(), 16 * an);
        std::printf("%s an=%zu N=%u R=%u C=%u pad=%u: new %.0f ns, current %.0f ns, new/current %.3f %s | phases: "
                    "columns fwd %.0f, rows %.0f, columns inv %.0f, carry %.0f ns\n",
                    sq ? "sqr" : "mul", an, N, E.R, C, pad, tn, to, tn / to, ok ? "" : "WRONG", ph[0] / calls_n,
                    ph[1] / calls_n, ph[2] / calls_n, ph[3] / calls_n);
    }
    return 0;
}
