// SPDX-License-Identifier: LGPL-3.0-or-later
// Padding probe for the current PQ16 transform (owner 2026-10-21, item 1): the M = 1 product
// transform (r22 + tiered r8 stages + leaves, pointwise with fused inverse leaves, inverse r8 +
// ir22) with one pad of `lines` cache lines after every 256 complex points (4 KB of tiles).
// The padded copies keep the library's arithmetic exactly (same kernels, same tables, same order);
// only the addresses change. lines = 0 must match the library bit for bit and in time.
//
// usage: pad check n lines           padded result == library result (bit-exact)
//        pad time n seconds L...      library and padded arms with L lines, alternated
#include "core/pq16.cpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

using namespace sbn4::core::pq16;
namespace {

double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}

constexpr uint32_t SEG = 256;   // complex points per padded segment
struct Pad {
    size_t padd;                // doubles of pad per segment
    double *at(double *d, size_t x) const { return d + 2 * x + (x / SEG) * padd; }
};

// ---- forward ----
void r22_p(double *data, uint32_t n, const double *tw, const Pad &P) {
    const uint32_t l = n / 4u;
    const int twc = pq16_twc(n);
    for (uint32_t seg = 0; seg < l / SEG; ++seg) {
        double *p[4];
        for (int s = 0; s < 4; ++s) p[s] = P.at(data, size_t(l) * s + size_t(seg) * SEG);
        for (uint32_t i = 0; i < SEG / 16u; ++i) {
            qcv w1a, w2a, w1b, w2b;
            pq16_tw22_get(tw, twc, &w1a, &w2a, &w1b, &w2b);
            tw += pq16_tw_step(twc);
            for (int u = 0; u < 2; ++u) {
                qcv v[4];
                for (int s = 0; s < 4; ++s) v[s] = q_ld(p[s] + 16 * u);
                q_bf4(v, u ? w1b : w1a, u ? w2b : w2a);
                for (int s = 0; s < 4; ++s) q_st(p[s] + 16 * u, v[s]);
            }
            for (int s = 0; s < 4; ++s) p[s] += 32;
        }
    }
}
void ir22_p(double *data, uint32_t n, const double *tw, const Pad &P) {
    const uint32_t l = n / 4u;
    const int twc = pq16_twc(n);
    for (uint32_t seg = 0; seg < l / SEG; ++seg) {
        double *p[4];
        for (int s = 0; s < 4; ++s) p[s] = P.at(data, size_t(l) * s + size_t(seg) * SEG);
        for (uint32_t i = 0; i < SEG / 16u; ++i) {
            qcv w1a, w2a, w1b, w2b;
            pq16_tw22_get(tw, twc, &w1a, &w2a, &w1b, &w2b);
            tw += pq16_tw_step(twc);
            for (int u = 0; u < 2; ++u) {
                qcv v[4];
                for (int s = 0; s < 4; ++s) v[s] = q_ld(p[s] + 16 * u);
                q_ibf4(v, u ? w1b : w1a, u ? w2b : w2a);
                for (int s = 0; s < 4; ++s) q_st(p[s] + 16 * u, v[s]);
            }
            for (int s = 0; s < 4; ++s) p[s] += 32;
        }
    }
}
template<bool Inv>
void r8_p(double *data, uint32_t n, uint32_t len, const double *tw, const Pad &P) {
    const uint32_t tiles = len / 64u, tb = std::min<uint32_t>(tiles, SEG / 8);
    const int twc = pq16_twc(len);
    for (uint32_t base = 0; base < n; base += len) {
        const double *twp = tw;
        for (uint32_t t0 = 0; t0 < tiles; t0 += tb) {
            double *p[8];
            for (int i = 0; i < 8; ++i) p[i] = P.at(data, size_t(base) + size_t(i) * (len / 8) + 8 * size_t(t0));
            for (uint32_t t = 0; t < tb; ++t) {
                qcv v[8];
                for (int i = 0; i < 8; ++i) v[i] = q_ld(p[i]);
                qcv W1, W1o, W2, W4;
                pq16_tw8_get(twp, twc, &W1, &W1o, &W2, &W4);
                twp += pq16_tw_step(twc);
                if constexpr (Inv) q_ibf8(v, W1, W1o, W2, W4); else q_bf8(v, W1, W1o, W2, W4);
                for (int i = 0; i < 8; ++i) { q_st(p[i], v[i]); p[i] += 16; }
            }
        }
    }
}
void leaf_p(double *d, uint32_t span, uint32_t leaf, const pq16_plan *pl, const Pad &P) {
    if (span <= SEG) { pq16_leaf_run(d, span, leaf, pl); return; }
    for (uint32_t s = 0; s < span / SEG; ++s) pq16_leaf_run(P.at(d, size_t(s) * SEG), SEG, leaf, pl);
}
void fwd_rec_p(double *d, uint32_t span, const pq16_shape *sh, uint32_t s, unsigned tier, const pq16_plan *pl,
               const Pad &P) {
    while (tier < 3 && PQ16_TIERS[tier] >= span) tier++;
    if (tier == 3) {
        for (uint32_t ss = s; ss < sh->cnt; ++ss) r8_p<false>(d, span, sh->len[ss], pl->tw8[__builtin_ctz(sh->len[ss])], P);
        leaf_p(d, span, sh->leaf, pl, P);
        return;
    }
    const uint32_t chunk = PQ16_TIERS[tier];
    while (s < sh->cnt && sh->len[s] > chunk) { r8_p<false>(d, span, sh->len[s], pl->tw8[__builtin_ctz(sh->len[s])], P); s++; }
    for (uint32_t base = 0; base < span; base += chunk) fwd_rec_p(P.at(d, base), chunk, sh, s, tier + 1u, pl, P);
}
void inv_rec_p(double *d, uint32_t span, const pq16_shape *sh, uint32_t s, unsigned tier, const pq16_plan *pl,
               const Pad &P) {
    while (tier < 3 && PQ16_TIERS[tier] >= span) tier++;
    if (tier == 3) {
        for (uint32_t ss = sh->cnt; ss-- > s;) r8_p<true>(d, span, sh->len[ss], pl->tw8[__builtin_ctz(sh->len[ss])], P);
        return;
    }
    const uint32_t chunk = PQ16_TIERS[tier];
    uint32_t s1 = s;
    while (s1 < sh->cnt && sh->len[s1] > chunk) s1++;
    for (uint32_t base = 0; base < span; base += chunk) inv_rec_p(P.at(d, base), chunk, sh, s1, tier + 1u, pl, P);
    for (uint32_t ss = s1; ss-- > s;) r8_p<true>(d, span, sh->len[ss], pl->tw8[__builtin_ctz(sh->len[ss])], P);
}

// ---- pointwise with fused inverse leaves (groups of 64 points; 4 groups per segment) ----
template<bool Sq>
void pw_groups_p(double *A, double *B, uint32_t gl, uint32_t gr, const pq16_plan *pl, sb_dvec sc, sb_dvec qsc,
                 const Pad &P) {
    const uint32_t qe = gl == gr ? 4u : 8u;
    q_gsel gs = q_pq_gsel(pl->pq + 32u * size_t(gl));
    double *Al = P.at(A, 64 * size_t(gl)), *Ar = P.at(A, 64 * size_t(gr));
    double *Bl = P.at(B, 64 * size_t(gl)), *Br = P.at(B, 64 * size_t(gr));
    for (uint32_t q = 0; q < qe; ++q) {
        const size_t vl = q, vr = 7u - q;
        qcv x = q_ld(Al + 16u * vl);
        qcv xn = q_rev(q_ld(Ar + 16u * vr));
        qcv w = q_pq_w(&gs, q);
        qcv outl, outr;
        if constexpr (Sq) q_pq_pair_sq(&outl, &outr, x, xn, w, sc, qsc);
        else q_pq_pair(&outl, &outr, x, xn, q_ld(Bl + 16u * vl), q_rev(q_ld(Br + 16u * vr)), w, sc, qsc);
        q_st(Al + 16u * vl, outl);
        q_st(Ar + 16u * vr, q_rev(outr));
    }
}
void ileaf_group_p(double *A, uint32_t g, uint32_t leaf, const pq16_plan *pl, const Pad &P) {
    if (leaf == 128u) pq16_ileaf128_run(P.at(A, 128 * size_t(g >> 1)), 128u, pl);
    else pq16_ileaf_run(P.at(A, 64 * size_t(g)), 64u, leaf, pl);
}
template<bool Sq>
void pointwise_ileaves_p(double *A, double *B, uint32_t n, double sc_d, uint32_t leaf, const pq16_plan *pl,
                         const Pad &P) {
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    q_pw_head<Sq>(A, B, pl, sc, qsc);
    q_pw_groups<Sq>(A, B, 1, 1, pl, sc, qsc);
    if (leaf == 128u) pq16_ileaf128_run(A, 128u, pl);
    else { q_ileaf_group(A, 0, leaf, pl); q_ileaf_group(A, 1, leaf, pl); }
    for (uint32_t base = 128; base < n; base <<= 1) {
        const uint32_t g0 = base / 64u;
        for (uint32_t gl = g0; gl < g0 + base / 128u; ++gl) {
            const uint32_t gr = 3u * g0 - 1u - gl;
            pw_groups_p<Sq>(A, B, gl, gr, pl, sc, qsc, P);
            if (leaf != 128u) { ileaf_group_p(A, gl, leaf, pl, P); ileaf_group_p(A, gr, leaf, pl, P); }
            else if (base == 128u) pq16_ileaf128_run(P.at(A, 128 * size_t(gl >> 1)), 128u, pl);
            else if (gl & 1u) {
                pq16_ileaf128_run(P.at(A, 128 * size_t((gl - 1u) >> 1)), 128u, pl);
                pq16_ileaf128_run(P.at(A, 128 * size_t(gr >> 1)), 128u, pl);
            }
        }
    }
}

// one product transform: fwd A, fwd B (unless square), pointwise + inverse leaves, inverse
void product_p(double *A, double *B, uint32_t n, const pq16_plan *pl, const Pad &P) {
    const pq16_shape sh = pq16_shape_of(n);
    const double *tw = pl->tw22[__builtin_ctz(n)];
    r22_p(A, n, tw, P); fwd_rec_p(A, n, &sh, 0, 0, pl, P);
    if (B != A) { r22_p(B, n, tw, P); fwd_rec_p(B, n, &sh, 0, 0, pl, P); }
    if (A == B) pointwise_ileaves_p<true>(A, B, n, 1.0 / n, sh.leaf, pl, P);
    else pointwise_ileaves_p<false>(A, B, n, 1.0 / n, sh.leaf, pl, P);
    inv_rec_p(A, n, &sh, 0, 0, pl, P); ir22_p(A, n, tw, P);
}
void product_lib(double *A, double *B, uint32_t n, const pq16_plan *pl) {
    const pq16_shape sh = pq16_shape_of(n);
    const double *tw = pl->tw22[__builtin_ctz(n)];
    pq16_mem_r22(A, n, tw); pq16_fwd_core(A, n, pl);
    if (B != A) { pq16_mem_r22(B, n, tw); pq16_fwd_core(B, n, pl); }
    pq16_pointwise_ileaves(A, B, n, 1.0 / n, sh.leaf, pl);
    pq16_inv_r8_only(A, n, pl); pq16_mem_ir22(A, n, tw);
}

double *alloc_doubles(size_t n) {
    const size_t bytes = (n * 8 + 4095) / 4096 * 4096;
    void *p = std::aligned_alloc(4096, bytes);
    std::memset(p, 0, bytes);
    return static_cast<double *>(p);
}
uint64_t xs = 0x9e3779b97f4a7c15ull;
double rnd() { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return double(xs >> 48); }

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: pad check n lines | pad time n seconds L...\n"); return 2; }
    const uint32_t n = uint32_t(std::atoi(argv[2]));
    static unsigned char plan_mem[256 << 20];
    sbn4::frame fr(plan_mem, sizeof plan_mem);
    pq16_plan pl{};
    pl.builder = &fr;
    pq16_plan_ensure(&pl, n, 0);
    // operands: random 16-bit digits in the lower half of the transform (a linear product)
    std::vector<double> a(2 * size_t(n)), b(2 * size_t(n));
    for (size_t i = 0; i < size_t(n); ++i) { a[i] = rnd(); b[i] = rnd(); }
    const auto load = [&](double *dst, const std::vector<double> &src, const Pad &P) {
        for (size_t x = 0; x < n; ++x) std::memcpy(P.at(dst, x - x % 8) + x % 8, &src[2 * (x - x % 8) + x % 8], 8),
                                       std::memcpy(P.at(dst, x - x % 8) + 8 + x % 8, &src[2 * (x - x % 8) + 8 + x % 8], 8);
    };
    if (!std::strcmp(argv[1], "check")) {
        const Pad P{ size_t(8) * std::atoi(argv[3]) }, P0{ 0 };
        const size_t cap = 2 * size_t(n) + (n / SEG + 1) * P.padd;
        double *A0 = alloc_doubles(2 * size_t(n)), *B0 = alloc_doubles(2 * size_t(n)), *A1 = alloc_doubles(cap), *B1 = alloc_doubles(cap);
        bool ok = true;
        for (int sq = 0; sq < 2; ++sq) {
            load(A0, a, P0); load(B0, b, P0); load(A1, a, P); load(B1, b, P);
            product_lib(A0, sq ? A0 : B0, n, &pl);
            product_p(A1, sq ? A1 : B1, n, &pl, P);
            for (size_t x = 0; x < n && ok; ++x)
                for (int c = 0; c < 2; ++c)
                    if (std::memcmp(P0.at(A0, x - x % 8) + 8 * c + x % 8, P.at(A1, x - x % 8) + 8 * c + x % 8, 8)) {
                        std::printf("n=%u lines=%s %s: MISMATCH at point %zu\n", n, argv[3], sq ? "sqr" : "mul", x);
                        ok = false;
                        break;
                    }
            if (ok) std::printf("n=%u lines=%s %s: bit-identical\n", n, argv[3], sq ? "sqr" : "mul");
        }
        return ok ? 0 : 1;
    }
    const double seconds = std::atof(argv[3]);
    std::vector<int> arms = { -1 };   // -1 = library
    for (int i = 4; i < argc; ++i) arms.push_back(std::atoi(argv[i]));
    const size_t cap = 2 * size_t(n) + (n / SEG + 1) * 8 * 8;
    double *A = alloc_doubles(cap), *B = alloc_doubles(cap);
    for (int sq = 0; sq < 2; ++sq) {
        std::vector<std::vector<double>> t(arms.size());
        const int rounds = 15;
        for (int round = 0; round < rounds; ++round)
            for (size_t k = 0; k < arms.size(); ++k) {
                const Pad P{ arms[k] < 0 ? 0 : size_t(8) * arms[k] };
                load(A, a, P); load(B, b, P);
                long it = 0;
                const double t0 = now_ns();
                do {
                    if (arms[k] < 0) product_lib(A, sq ? A : B, n, &pl); else product_p(A, sq ? A : B, n, &pl, P);
                    ++it;
                } while (now_ns() - t0 < seconds * 1e9 / rounds / arms.size());
                t[k].push_back((now_ns() - t0) / it);
            }
        std::printf("%s n=%u:", sq ? "sqr" : "mul", n);
        for (size_t k = 0; k < arms.size(); ++k) {
            std::sort(t[k].begin(), t[k].end());
            if (arms[k] < 0) std::printf("  lib %.0f", t[k][rounds / 2]);
            else std::printf("  pad%d %.0f (%.3f)", arms[k], t[k][rounds / 2], t[k][rounds / 2] / t[0][rounds / 2]);
        }
        std::printf("  [median ns of %d rounds]\n", rounds);
    }
    return 0;
}
