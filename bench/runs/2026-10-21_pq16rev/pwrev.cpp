// SPDX-License-Identifier: LGPL-3.0-or-later
// Upper bound for absorbing the pointwise lane reversals into the leaves (2026-10-21): the
// library's fused pointwise + inverse leaves (pow2 self-pairing) against a copy whose mirror
// tiles skip q_rev (the leaves would store those groups lane-reversed by renaming their
// transpose rows, at no cost). Timing only: the copy's values are not the product.
// usage: pwrev N lib|norev [seconds] [sqr]      prints ns per call (memcpy of the spectra included)
//        pwrev N copy [seconds] [sqr]          the memcpy alone
#include "core/pq16.cpp"
#include <algorithm>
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
template<bool Sq> void groups_norev(double *A, double *B, uint32_t gl, uint32_t gr, const pq16_plan *pl, sb_dvec sc, sb_dvec qsc) {
    const uint32_t qe = gl == gr ? 4u : 8u;
    q_gsel gs = q_pq_gsel(pl->pq + 32u * size_t(gl));
    for (uint32_t q = 0; q < qe; ++q) {
        const size_t vl = size_t(gl) * 8u + q, vr = size_t(gr) * 8u + 7u - q;
        const qcv x = q_ld(A + 16u * vl);
        const qcv xn = gl == gr ? q_rev(q_ld(A + 16u * vr)) : q_ld(A + 16u * vr);
        const qcv w = q_pq_w(&gs, q);
        qcv outl, outr;
        if constexpr (Sq) q_pq_pair_sq(&outl, &outr, x, xn, w, sc, qsc);
        else q_pq_pair(&outl, &outr, x, xn, q_ld(B + 16u * vl), gl == gr ? q_rev(q_ld(B + 16u * vr)) : q_ld(B + 16u * vr), w, sc, qsc);
        q_st(A + 16u * vl, outl);
        q_st(A + 16u * vr, gl == gr ? q_rev(outr) : outr);
    }
}
template<bool Sq> void pw_norev(double *A, double *B, uint32_t n, double sc_d, uint32_t leaf, const pq16_plan *pl) {
    const sb_dvec sc = sb_set1_d(sc_d), qsc = sb_set1_d(0.25 * sc_d);
    q_pw_head<Sq>(A, B, pl, sc, qsc);
    groups_norev<Sq>(A, B, 1, 1, pl, sc, qsc);
    if (leaf == 128u) pq16_ileaf128_run(A, 128u, pl);
    else { q_ileaf_group(A, 0, leaf, pl); q_ileaf_group(A, 1, leaf, pl); }
    for (uint32_t base = 128; base < n; base <<= 1) {
        const uint32_t g0 = base / 64u;
        for (uint32_t gl = g0; gl < g0 + base / 128u; ++gl) {
            const uint32_t gr = 3u * g0 - 1u - gl;
            groups_norev<Sq>(A, B, gl, gr, pl, sc, qsc);
            if (leaf != 128u) {
                q_ileaf_group(A, gl, leaf, pl);
                q_ileaf_group(A, gr, leaf, pl);
            } else if (base == 128u) {
                pq16_ileaf128_run(A + 256u * size_t(gl >> 1), 128u, pl);
            } else if (gl & 1u) {
                pq16_ileaf128_run(A + 256u * size_t((gl - 1u) >> 1), 128u, pl);
                pq16_ileaf128_run(A + 256u * size_t(gr >> 1), 128u, pl);
            }
        }
    }
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: pwrev N lib|norev|copy [seconds] [sqr]\n"); return 2; }
    const uint32_t n = uint32_t(std::atoi(argv[1]));
    const char *var = argv[2];
    const double seconds = argc > 3 ? std::atof(argv[3]) : 1.0;
    const bool sq = argc > 4 && !std::strcmp(argv[4], "sqr");
    std::vector<unsigned char> fmem(64u << 20);
    sbn4::frame fr(fmem.data(), fmem.size());
    pq16_plan pl{};
    pl.builder = &fr;
    pq16_plan_ensure(&pl, n, 0);
    const uint32_t leaf = pq16_shape_of(n).leaf;
    // two forward spectra of random digits (the library's input stage + forward core)
    std::vector<uint64_t> a(n / 2), b(n / 2);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto &v : a) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = x; }
    for (auto &v : b) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = x; }
    void *mem = std::aligned_alloc(4096, 64 * size_t(n) + 32768);
    double *A = pq16_page_at(uintptr_t(mem), 2048), *B = pq16_page_at(uintptr_t(A + 2 * size_t(n)), 2048 + 256);
    double *A0 = pq16_page_at(uintptr_t(B + 2 * size_t(n)), 1024), *B0 = pq16_page_at(uintptr_t(A0 + 2 * size_t(n)), 1024 + 256);
    pq16_input_stage(A0, a.data(), n / 2, n, &pl); pq16_fwd_core(A0, n, &pl);
    pq16_input_stage(B0, b.data(), n / 2, n, &pl); pq16_fwd_core(B0, n, &pl);
    double *Bp = sq ? A : B;
    const size_t bytes = 16 * size_t(n);
    std::vector<double> t;
    for (int round = 0; round < 15; ++round) {
        long k = 0;
        const double t0 = now_ns();
        do {
            std::memcpy(A, A0, bytes);
            if (!sq) std::memcpy(B, B0, bytes);
            if (!std::strcmp(var, "lib")) pq16_pointwise_ileaves(A, Bp, n, 1.0 / n, leaf, &pl);
            else if (!std::strcmp(var, "norev")) {
                if (sq) pw_norev<true>(A, A, n, 1.0 / n, leaf, &pl);
                else pw_norev<false>(A, B, n, 1.0 / n, leaf, &pl);
            } else if (std::strcmp(var, "copy")) { std::fprintf(stderr, "unknown variant\n"); return 2; }
            ++k;
        } while (now_ns() - t0 < seconds * 1e9 / 15);
        t.push_back((now_ns() - t0) / k);
    }
    std::sort(t.begin(), t.end());
    std::printf("N=%u leaf %u %s %-5s median %9.0f ns, min %9.0f ns\n", n, leaf, sq ? "sqr" : "mul", var, t[7], t[0]);
    return 0;
}
