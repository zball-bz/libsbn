// SPDX-License-Identifier: LGPL-3.0-or-later
// Unified (Z / N Z)[x] context initialization, 4-tier multiplication & mulmid router
// (word64 / small+Karatsuba / port-based CRT-NTT with team parallelism / Harvey KS2),
// truncated power-series inversion (Newton + mulmid), and monic division/remainder.
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/word.hpp"
#include "poly/poly.hpp"
#include "team/team.hpp"
#include <cstring>

namespace sbn4::poly {

namespace {

inline size_t next_pow2(size_t n) noexcept {
    size_t k = 1;
    while (k < n) k <<= 1;
    return k;
}

// Compute 2^(64 * nm) mod N into out[0..nm) for odd N with nm > 16.
void compute_r_mod_n(core::limb *out, const core::limb *m, size_t nm) noexcept {
    std::memset(out, 0, nm * sizeof(core::limb));
    out[0] = 1;
    for (size_t b = 0; b < 64 * nm; ++b) {
        const core::limb cy = core::add_n(out, out, out, nm);
        if (cy || cmp_n(out, m, nm) >= 0) (void)core::sub_n(out, out, m, nm);
    }
}

void compute_r_inv_mod_n_ops(core::limb *out, const core::limb *m, size_t nm) noexcept {
    std::memset(out, 0, nm * sizeof(core::limb));
    out[0] = 1;
    for (size_t step = 0; step < 64 * nm; ++step) {
        core::limb top = 0;
        if (out[0] & 1) top = core::add_n(out, out, m, nm);
        for (size_t i = 0; i + 1 < nm; ++i) out[i] = (out[i] >> 1) | (out[i + 1] << 63);
        out[nm - 1] = (out[nm - 1] >> 1) | (top << 63);
    }
}

inline uint8_t select_u52_bucket(size_t mod_bits) noexcept {
    if (mod_bits <= 154) return 3;
    if (mod_bits <= 206) return 4;
    if (mod_bits <= 258) return 5;
    if (mod_bits <= 310) return 6;
    if (mod_bits <= 414) return 8;
    if (mod_bits <= 518) return 10;
    if (mod_bits <= 622) return 12;
    if (mod_bits <= 726) return 14;
    if (mod_bits <= 830) return 16;
    if (mod_bits <= 934) return 18;
    if (mod_bits <= 1038) return 20;
    return 0;
}

// Minimum degree for CRT-NTT when u52x8 is unavailable (nm == 1, even N, or non-AVX-512).
inline size_t crt_ntt_min_deg(size_t nm) noexcept {
    if (nm == 1) return 14;
    if (nm <= 4) return 12;
    if (nm <= 8) return 10;
    return 8;
}

inline size_t ks_min_deg(size_t nm) noexcept {
    return nm <= 32 ? 12 : 8;
}

// Per-bucket inner-loop throughput (ns/iter at reference clock) for the 11 compiled u52x8 buckets
// (Db <= 10: zero-spill Schoolbook; Db >= 12: Linearly-Amortized Limb-Karatsuba). Calibrated once
// against production kernels (u52 RMS = 2.9%, CRT-NTT RMS = 2.9%, mean regret = 0.11% across 180 2D points).
inline double u52_bucket_iter_ns(uint8_t Db) noexcept {
    switch (Db) {
        case 3:  return 4.06;
        case 4:  return 5.51;
        case 5:  return 7.27;
        case 6:  return 8.60;
        case 8:  return 11.74;
        case 10: return 18.49;
        case 12: return 24.82;
        case 14: return 30.83;
        case 16: return 39.79;
        case 18: return 52.57;
        case 20: return 65.14;
        default: return 1e9;
    }
}

// Physically grounded 2D dispatch cost model: collapses the modulus axis into 11 bucket scalars
// (`u52_bucket_iter_ns`) and the (na, nb, is_mulmid) shape plane into analytic op counts vs p48 CRT-NTT
// (including exact 64-aligned TFT steps and np-independent CRT final reduction).
inline bool u52_beats_crt(const poly_mod_ctx &ctx, size_t na, size_t nb, size_t out_len, size_t need_len,
                          bool is_mulmid) noexcept {
    if (ctx.u52.bucket == 0 || !ctx.port || !ctx.port->u52_hooks || !ctx.port->u52_hooks->mul_window_aos) return false;
    const size_t s = na < nb ? na : nb;
    const size_t L = na < nb ? nb : na;
    if (s < 2 || out_len < 5 || 2 * s >= 15u * size_t(ctx.u52.headroom)) return false;

    const double Db = double(ctx.u52.bucket);
    const double blocks = double((out_len + 7) >> 3);
    // Exact analytic block-iteration sum: s*blocks for mulmid, s*(L+7)/8 for full convolution.
    const double iters = is_mulmid ? (double(s) * blocks) : (double(s) * double(L + 7) * 0.125);
    const double redc_blks = blocks + double((s + 7) >> 3);
    const double cost_u52 = u52_bucket_iter_ns(ctx.u52.bucket) * iters
                          + 0.848 * redc_blks * (Db * Db)
                          + 0.602 * Db * double(na + nb + out_len);

    const double np = double(ctx.crt_primes);
    const double D = double(ctx.ring.D);
    const size_t k_pow2 = sbn4::algo::max(size_t(16), next_pow2(need_len));
    const size_t tft_len = (!is_mulmid && ctx.port->tft_round_len && need_len > 64)
                               ? ctx.port->tft_round_len(need_len)
                               : k_pow2;
    const bool is_tft = (!is_mulmid && ctx.port->tft_round_len != nullptr && need_len > 64 && tft_len < k_pow2);
    const size_t work_len = is_tft ? tft_len : k_pow2;
    const double lg =
        double(63 - __builtin_clzll(uint64_t(work_len))) + ((work_len & (work_len - 1)) ? 0.5 : 0.0);
    // Calibrated after vectorized 1-digit Montgomery Explicit-CRT & power-table Multi-Mod
    // (mean regret 0.067%, p95 0.000% across 186 2D points; pure O(D*np*len) IFMA + NTT cost).
    const double ntt_w = is_tft ? 0.2010 : 0.2177;
    const double cost_crt = 0.03035 * D * np * double(na + nb + out_len)
                          + ntt_w * np * double(work_len) * lg
                          + 74.12 * np;
    return cost_u52 < cost_crt;
}

inline bool should_use_crt_ntt(const poly_mod_ctx &ctx, size_t na, size_t nb, size_t need_len,
                               bool is_mulmid = false) noexcept {
    if (!ctx.port || ctx.use_ks_only || need_len > ctx.max_ntt_len) return false;
    const size_t mn = na < nb ? na : nb;
    if (mn < crt_ntt_min_deg(ctx.ring.nm)) return false;
    const size_t out_len = is_mulmid ? (na - nb + 1) : (na + nb - 1);
    if (u52_beats_crt(ctx, na, nb, out_len, need_len, is_mulmid)) return false;
    return true;
}

inline bool should_use_ks(const poly_mod_ctx &ctx, size_t na, size_t nb) noexcept {
    const size_t mn = na < nb ? na : nb;
    return mn >= ks_min_deg(ctx.ring.nm);
}

// Execute CRT-NTT full multiplication (a * b) via ctx.port, with optional e.team prime parallelism.
void crt_ntt_mul_exec(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                      const core::limb *b, size_t nb) noexcept {
    const ntt_port &port = *ctx.port;
    const uint32_t m = ctx.crt_primes;
    const size_t nm = ctx.ring.nm;
    const size_t out_len = na + nb - 1;
    const bool sqr = (a == b && na == nb);

    const size_t k_pow2 = sbn4::algo::max(size_t(8), next_pow2(out_len));
    const bool use_tft = (port.tft_forward != nullptr && port.tft_inverse != nullptr && port.tft_round_len != nullptr &&
                          out_len > 64 && port.tft_round_len(out_len) < k_pow2);
    const size_t work_len = use_tft ? port.tft_round_len(out_len) : k_pow2;
    const size_t alloc_len = sbn4::algo::max(size_t(64), next_pow2(work_len));
    // 128-byte (16-u64) cache-line stagger breaks power-of-2 4K aliasing & L1D set conflicts in explicit_crt.
    const size_t buf_stride = alloc_len + 16;

    frame_scope sc(e.stack);
    auto **buf_a = e.stack.take<uint64_t *>(m);
    auto **buf_b = sqr ? buf_a : e.stack.take<uint64_t *>(m);
    auto *raw_a = e.stack.take<uint64_t>(size_t(m) * buf_stride);
    auto *raw_b = sqr ? raw_a : e.stack.take<uint64_t>(size_t(m) * buf_stride);
    for (uint32_t p = 0; p < m; ++p) {
        buf_a[p] = raw_a + size_t(p) * buf_stride;
        if (!sqr) buf_b[p] = raw_b + size_t(p) * buf_stride;
    }

    // 1. Input Multi-Mod (coeffs -> m prime residue streams).
    if (port.multi_mod) {
        port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_a, m, a, na, nm, e);
        if (!sqr) port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_b, m, b, nb, nm, e);
    } else {
        generic_multi_mod(ctx.crt, buf_a, a, na, e);
        if (!sqr) generic_multi_mod(ctx.crt, buf_b, b, nb, e);
    }

    // Zero-pad tails when running full power-of-2 NTT.
    if (!use_tft) {
        for (uint32_t p = 0; p < m; ++p) {
            if (na < work_len) std::memset(buf_a[p] + na, 0, (work_len - na) * sizeof(uint64_t));
            if (!sqr && nb < work_len) std::memset(buf_b[p] + nb, 0, (work_len - nb) * sizeof(uint64_t));
        }
    }

    // 2. Per-prime NTT -> pointwise_mul -> INTT (embarrassingly parallel across primes!).
    const bool fuse = has_cap(port.info.caps, ntt_cap::fuse_crt_scale);
    const size_t spec_bytes = take_bytes(alloc_len * sizeof(uint64_t));
    // Note: for our ports, spec buffer size <= alloc_len * 8 bytes; use separate aligned buffers per prime
    // so team workers never share memory.
    auto *spec_a_all = e.stack.take(size_t(m) * spec_bytes, 64);
    auto *spec_b_all = sqr ? spec_a_all : e.stack.take(size_t(m) * spec_bytes, 64);
    const size_t per_worker_scratch = take_bytes(ctx.ntt_lay.scratch_bytes);
    const bool use_team = (e.team.t && e.team.width > 1 && m >= 4 && work_len >= 256);
    const unsigned nworkers = use_team ? sbn4::algo::min(e.team.width, unsigned(m)) : 1u;
    uint8_t *worker_scratch = per_worker_scratch ? static_cast<uint8_t *>(e.stack.take(size_t(nworkers) * per_worker_scratch, 64))
                                                 : nullptr;

    auto run_prime = [&](uint32_t p, frame &w_fr) noexcept {
        uint8_t *sa = static_cast<uint8_t *>(spec_a_all) + size_t(p) * spec_bytes;
        uint8_t *sb = sqr ? sa : (static_cast<uint8_t *>(spec_b_all) + size_t(p) * spec_bytes);
        const uint64_t extra = fuse ? ctx.crt.m_r_inv[p] : 1ull;
        const exec serial_e{w_fr, {}};
        if (use_tft) {
            port.tft_forward(ctx.prime_ctx, p, sa, buf_a[p], na, work_len, serial_e);
            if (!sqr) port.tft_forward(ctx.prime_ctx, p, sb, buf_b[p], nb, work_len, serial_e);
            port.pointwise_mul(ctx.prime_ctx, p, sa, sa, sb, work_len);
            port.tft_inverse(ctx.prime_ctx, p, buf_a[p], sa, out_len, extra, serial_e);
        } else {
            port.forward(ctx.prime_ctx, p, sa, buf_a[p], work_len, serial_e);
            if (!sqr) port.forward(ctx.prime_ctx, p, sb, buf_b[p], work_len, serial_e);
            port.pointwise_mul(ctx.prime_ctx, p, sa, sa, sb, work_len);
            port.inverse(ctx.prime_ctx, p, buf_a[p], sa, work_len, extra, serial_e);
        }
        if (!fuse) {
            const uint64_t pr = ctx.crt.primes[p];
            const uint64_t sc_m = ctx.crt.m_r_inv[p];
            for (size_t i = 0; i < out_len; ++i) buf_a[p][i] = uint64_t((u128(buf_a[p][i]) * sc_m) % pr);
        }
    };

    if (use_team) {
        struct job {
            decltype(run_prime) *fn;
            uint32_t m;
            uint8_t *scratch_base;
            size_t per_w;
        } jb{&run_prime, m, worker_scratch, per_worker_scratch};
        e.team.t->run(team_view{e.team.t, e.team.base, nworkers},
                      [](void *ctx_p, unsigned rank, unsigned width) noexcept {
                          const auto &j = *static_cast<const job *>(ctx_p);
                          frame w_fr(j.per_w ? (j.scratch_base + size_t(rank) * j.per_w) : nullptr, j.per_w);
                          const uint32_t lo = (j.m * rank) / width;
                          const uint32_t hi = (j.m * (rank + 1)) / width;
                          for (uint32_t p = lo; p < hi; ++p) (*j.fn)(p, w_fr);
                      },
                      &jb);
    } else {
        frame w_fr(worker_scratch, per_worker_scratch);
        for (uint32_t p = 0; p < m; ++p) run_prime(p, w_fr);
    }

    // 3. Output Explicit CRT directly into r[0 .. out_len * nm).
    if (port.explicit_crt) {
        port.explicit_crt(ctx.crt_priv, ctx.prime_ctx, r, out_len, nm, buf_a, m, e);
    } else {
        generic_explicit_crt(ctx.crt, r, out_len, buf_a, e);
    }
}

// Execute CRT-NTT middle product: coefficients [nb - 1 .. na - 1] of A * B via cyclic length K = next_pow2(na)!
// Every wrapped term of (A * B) mod (x^K - 1) lands at index <= (na + nb - 2) - K <= nb - 2, leaving [nb - 1 .. na - 1]
// 100% exact at HALF the transform length of full multiplication!
void crt_ntt_mulmid_exec(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                         const core::limb *b, size_t nb) noexcept {
    SBN4_REQUIRE(na >= nb && nb >= 1, "crt_ntt_mulmid: na >= nb >= 1");
    const ntt_port &port = *ctx.port;
    const uint32_t m = ctx.crt_primes;
    const size_t nm = ctx.ring.nm;
    const size_t out_len = na - nb + 1;
    const size_t work_len = sbn4::algo::max(size_t(8), next_pow2(na));
    const size_t alloc_len = sbn4::algo::max(size_t(64), work_len);
    const size_t buf_stride = alloc_len + 16;

    frame_scope sc(e.stack);
    auto **buf_a = e.stack.take<uint64_t *>(m);
    auto **buf_b = e.stack.take<uint64_t *>(m);
    auto **mid_ptrs = e.stack.take<uint64_t *>(m);
    auto *raw_a = e.stack.take<uint64_t>(size_t(m) * buf_stride);
    auto *raw_b = e.stack.take<uint64_t>(size_t(m) * buf_stride);
    for (uint32_t p = 0; p < m; ++p) {
        buf_a[p] = raw_a + size_t(p) * buf_stride;
        buf_b[p] = raw_b + size_t(p) * buf_stride;
        mid_ptrs[p] = buf_a[p] + (nb - 1);
    }

    if (port.multi_mod) {
        port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_a, m, a, na, nm, e);
        port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_b, m, b, nb, nm, e);
    } else {
        generic_multi_mod(ctx.crt, buf_a, a, na, e);
        generic_multi_mod(ctx.crt, buf_b, b, nb, e);
    }
    for (uint32_t p = 0; p < m; ++p) {
        if (na < work_len) std::memset(buf_a[p] + na, 0, (work_len - na) * sizeof(uint64_t));
        if (nb < work_len) std::memset(buf_b[p] + nb, 0, (work_len - nb) * sizeof(uint64_t));
    }

    const bool fuse = has_cap(port.info.caps, ntt_cap::fuse_crt_scale);
    const size_t spec_bytes = take_bytes(alloc_len * sizeof(uint64_t));
    auto *spec_a_all = e.stack.take(size_t(m) * spec_bytes, 64);
    auto *spec_b_all = e.stack.take(size_t(m) * spec_bytes, 64);
    const size_t per_worker_scratch = take_bytes(ctx.ntt_lay.scratch_bytes);
    const bool use_team = (e.team.t && e.team.width > 1 && m >= 4 && work_len >= 256);
    const unsigned nworkers = use_team ? sbn4::algo::min(e.team.width, unsigned(m)) : 1u;
    uint8_t *worker_scratch = per_worker_scratch ? static_cast<uint8_t *>(e.stack.take(size_t(nworkers) * per_worker_scratch, 64))
                                                 : nullptr;

    auto run_prime = [&](uint32_t p, frame &w_fr) noexcept {
        uint8_t *sa = static_cast<uint8_t *>(spec_a_all) + size_t(p) * spec_bytes;
        uint8_t *sb = static_cast<uint8_t *>(spec_b_all) + size_t(p) * spec_bytes;
        const uint64_t extra = fuse ? ctx.crt.m_r_inv[p] : 1ull;
        const exec serial_e{w_fr, {}};
        port.forward(ctx.prime_ctx, p, sa, buf_a[p], work_len, serial_e);
        port.forward(ctx.prime_ctx, p, sb, buf_b[p], work_len, serial_e);
        port.pointwise_mul(ctx.prime_ctx, p, sa, sa, sb, work_len);
        port.inverse(ctx.prime_ctx, p, buf_a[p], sa, work_len, extra, serial_e);
        if (!fuse) {
            const uint64_t pr = ctx.crt.primes[p];
            const uint64_t sc_m = ctx.crt.m_r_inv[p];
            for (size_t i = 0; i < out_len; ++i) mid_ptrs[p][i] = uint64_t((u128(mid_ptrs[p][i]) * sc_m) % pr);
        }
    };

    if (use_team) {
        struct job {
            decltype(run_prime) *fn;
            uint32_t m;
            uint8_t *scratch_base;
            size_t per_w;
        } jb{&run_prime, m, worker_scratch, per_worker_scratch};
        e.team.t->run(team_view{e.team.t, e.team.base, nworkers},
                      [](void *ctx_p, unsigned rank, unsigned width) noexcept {
                          const auto &j = *static_cast<const job *>(ctx_p);
                          frame w_fr(j.per_w ? (j.scratch_base + size_t(rank) * j.per_w) : nullptr, j.per_w);
                          const uint32_t lo = (j.m * rank) / width;
                          const uint32_t hi = (j.m * (rank + 1)) / width;
                          for (uint32_t p = lo; p < hi; ++p) (*j.fn)(p, w_fr);
                      },
                      &jb);
    } else {
        frame w_fr(worker_scratch, per_worker_scratch);
        for (uint32_t p = 0; p < m; ++p) run_prime(p, w_fr);
    }

    if (port.explicit_crt) {
        port.explicit_crt(ctx.crt_priv, ctx.prime_ctx, r, out_len, nm, mid_ptrs, m, e);
    } else {
        generic_explicit_crt(ctx.crt, r, out_len, mid_ptrs, e);
    }
}

size_t crt_ntt_scratch_bytes(const poly_mod_ctx &ctx, size_t work_len) noexcept {
    const size_t alloc_len = sbn4::algo::max(size_t(64), next_pow2(work_len));
    const size_t buf_stride = alloc_len + 16;
    const size_t m = ctx.crt_primes;
    const size_t bufs = take_bytes(m * buf_stride * sizeof(uint64_t)) * 3 + take_bytes(m * sizeof(uint64_t *)) * 5;
    const size_t specs = m * take_bytes(alloc_len * sizeof(uint64_t)) * 3;
    return bufs + specs + take_bytes((ctx.ring.nm + 2) * sizeof(core::limb)) +
           size_t(m) * take_bytes(ctx.ntt_lay.scratch_bytes) + 4096;
}

// Paired cyclic CRT-NTT middle product: shares multi_mod(a) and forward(a) across both b1 and b2!
// Computes r1 = mulmid(a, na, b1, nb1) and r2 = mulmid(a, na, b2, nb2) at work_len = next_pow2(na).
void crt_ntt_mulmid_pair_exec(const poly_mod_ctx &ctx, const exec &e, core::limb *r1, core::limb *r2,
                              const core::limb *a, size_t na, const core::limb *b1, size_t nb1, const core::limb *b2,
                              size_t nb2) noexcept {
    const ntt_port &port = *ctx.port;
    const uint32_t m = ctx.crt_primes;
    const size_t nm = ctx.ring.nm;
    const size_t out1 = na - nb1 + 1;
    const size_t out2 = na - nb2 + 1;
    const size_t work_len = sbn4::algo::max(size_t(8), next_pow2(na));
    const size_t alloc_len = sbn4::algo::max(size_t(64), work_len);
    const size_t buf_stride = alloc_len + 16;

    frame_scope sc(e.stack);
    auto **buf_a = e.stack.take<uint64_t *>(m);
    auto **buf_b1 = e.stack.take<uint64_t *>(m);
    auto **buf_b2 = e.stack.take<uint64_t *>(m);
    auto **mid1 = e.stack.take<uint64_t *>(m);
    auto **mid2 = e.stack.take<uint64_t *>(m);
    auto *raw_a = e.stack.take<uint64_t>(size_t(m) * buf_stride);
    auto *raw_b1 = e.stack.take<uint64_t>(size_t(m) * buf_stride);
    auto *raw_b2 = e.stack.take<uint64_t>(size_t(m) * buf_stride);
    for (uint32_t p = 0; p < m; ++p) {
        buf_a[p] = raw_a + size_t(p) * buf_stride;
        buf_b1[p] = raw_b1 + size_t(p) * buf_stride;
        buf_b2[p] = raw_b2 + size_t(p) * buf_stride;
        mid1[p] = buf_b1[p] + (nb1 - 1);
        mid2[p] = buf_b2[p] + (nb2 - 1);
    }

    if (port.multi_mod) {
        port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_a, m, a, na, nm, e);
        port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_b1, m, b1, nb1, nm, e);
        port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_b2, m, b2, nb2, nm, e);
    } else {
        generic_multi_mod(ctx.crt, buf_a, a, na, e);
        generic_multi_mod(ctx.crt, buf_b1, b1, nb1, e);
        generic_multi_mod(ctx.crt, buf_b2, b2, nb2, e);
    }
    for (uint32_t p = 0; p < m; ++p) {
        if (na < work_len) std::memset(buf_a[p] + na, 0, (work_len - na) * sizeof(uint64_t));
        if (nb1 < work_len) std::memset(buf_b1[p] + nb1, 0, (work_len - nb1) * sizeof(uint64_t));
        if (nb2 < work_len) std::memset(buf_b2[p] + nb2, 0, (work_len - nb2) * sizeof(uint64_t));
    }

    const bool fuse = has_cap(port.info.caps, ntt_cap::fuse_crt_scale);
    const size_t spec_bytes = take_bytes(alloc_len * sizeof(uint64_t));
    auto *spec_a_all = e.stack.take(size_t(m) * spec_bytes, 64);
    auto *spec_b1_all = e.stack.take(size_t(m) * spec_bytes, 64);
    auto *spec_b2_all = e.stack.take(size_t(m) * spec_bytes, 64);
    const size_t per_worker_scratch = take_bytes(ctx.ntt_lay.scratch_bytes);
    const bool use_team = (e.team.t && e.team.width > 1 && m >= 4 && work_len >= 256);
    const unsigned nworkers = use_team ? sbn4::algo::min(e.team.width, unsigned(m)) : 1u;
    uint8_t *worker_scratch = per_worker_scratch ? static_cast<uint8_t *>(e.stack.take(size_t(nworkers) * per_worker_scratch, 64))
                                                 : nullptr;

    auto run_prime = [&](uint32_t p, frame &w_fr) noexcept {
        uint8_t *sa = static_cast<uint8_t *>(spec_a_all) + size_t(p) * spec_bytes;
        uint8_t *sb1 = static_cast<uint8_t *>(spec_b1_all) + size_t(p) * spec_bytes;
        uint8_t *sb2 = static_cast<uint8_t *>(spec_b2_all) + size_t(p) * spec_bytes;
        const uint64_t extra = fuse ? ctx.crt.m_r_inv[p] : 1ull;
        const exec serial_e{w_fr, {}};
        port.forward(ctx.prime_ctx, p, sa, buf_a[p], work_len, serial_e);
        port.forward(ctx.prime_ctx, p, sb1, buf_b1[p], work_len, serial_e);
        port.pointwise_mul(ctx.prime_ctx, p, sb1, sa, sb1, work_len);
        port.inverse(ctx.prime_ctx, p, buf_b1[p], sb1, work_len, extra, serial_e);
        port.forward(ctx.prime_ctx, p, sb2, buf_b2[p], work_len, serial_e);
        port.pointwise_mul(ctx.prime_ctx, p, sb2, sa, sb2, work_len);
        port.inverse(ctx.prime_ctx, p, buf_b2[p], sb2, work_len, extra, serial_e);
        if (!fuse) {
            const uint64_t pr = ctx.crt.primes[p];
            const uint64_t sc_m = ctx.crt.m_r_inv[p];
            for (size_t i = 0; i < out1; ++i) mid1[p][i] = uint64_t((u128(mid1[p][i]) * sc_m) % pr);
            for (size_t i = 0; i < out2; ++i) mid2[p][i] = uint64_t((u128(mid2[p][i]) * sc_m) % pr);
        }
    };

    if (use_team) {
        struct job {
            decltype(run_prime) *fn;
            uint32_t m;
            uint8_t *scratch_base;
            size_t per_w;
        } jb{&run_prime, m, worker_scratch, per_worker_scratch};
        e.team.t->run(team_view{e.team.t, e.team.base, nworkers},
                      [](void *ctx_p, unsigned rank, unsigned width) noexcept {
                          const auto &j = *static_cast<const job *>(ctx_p);
                          frame w_fr(j.per_w ? (j.scratch_base + size_t(rank) * j.per_w) : nullptr, j.per_w);
                          const uint32_t lo = (j.m * rank) / width;
                          const uint32_t hi = (j.m * (rank + 1)) / width;
                          for (uint32_t p = lo; p < hi; ++p) (*j.fn)(p, w_fr);
                      },
                      &jb);
    } else {
        frame w_fr(worker_scratch, per_worker_scratch);
        for (uint32_t p = 0; p < m; ++p) run_prime(p, w_fr);
    }

    if (port.explicit_crt) {
        port.explicit_crt(ctx.crt_priv, ctx.prime_ctx, r1, out1, nm, mid1, m, e);
        port.explicit_crt(ctx.crt_priv, ctx.prime_ctx, r2, out2, nm, mid2, m, e);
    } else {
        generic_explicit_crt(ctx.crt, r1, out1, mid1, e);
        generic_explicit_crt(ctx.crt, r2, out2, mid2, e);
    }
}

// Fused CRT-NTT Newton inversion doubling step: computes g[k .. k2 - 1] from f_pad[1 .. k2 - 1] and g[0 .. k - 1],
// sharing multi_mod(g) and forward(g) across both mulmid(f, g) and low_mul(g, h_hi) and running explicit_crt only on
// the d = k2 - k needed output coefficients!
void crt_ntt_inv_step(const poly_mod_ctx &ctx, const exec &e, core::limb *g, const core::limb *f_pad, size_t k,
                      size_t k2) noexcept {
    const ntt_port &port = *ctx.port;
    const uint32_t m = ctx.crt_primes;
    const size_t nm = ctx.ring.nm;
    const size_t d = k2 - k;
    const size_t work_len = sbn4::algo::max(size_t(8), next_pow2(k2 - 1));
    const size_t alloc_len = sbn4::algo::max(size_t(64), work_len);
    const size_t buf_stride = alloc_len + 16;

    frame_scope sc(e.stack);
    auto **buf_f = e.stack.take<uint64_t *>(m);
    auto **buf_g = e.stack.take<uint64_t *>(m);
    auto **mid_f = e.stack.take<uint64_t *>(m);
    auto *raw_f = e.stack.take<uint64_t>(size_t(m) * buf_stride);
    auto *raw_g = e.stack.take<uint64_t>(size_t(m) * buf_stride);
    for (uint32_t p = 0; p < m; ++p) {
        buf_f[p] = raw_f + size_t(p) * buf_stride;
        buf_g[p] = raw_g + size_t(p) * buf_stride;
        mid_f[p] = buf_f[p] + (k - 1);
    }

    if (port.multi_mod) {
        port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_f, m, f_pad + nm, k2 - 1, nm, e);
        port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_g, m, g, k, nm, e);
    } else {
        generic_multi_mod(ctx.crt, buf_f, f_pad + nm, k2 - 1, e);
        generic_multi_mod(ctx.crt, buf_g, g, k, e);
    }
    for (uint32_t p = 0; p < m; ++p) {
        if (k2 - 1 < work_len) std::memset(buf_f[p] + (k2 - 1), 0, (work_len - (k2 - 1)) * sizeof(uint64_t));
        if (k < work_len) std::memset(buf_g[p] + k, 0, (work_len - k) * sizeof(uint64_t));
    }

    const bool fuse = has_cap(port.info.caps, ntt_cap::fuse_crt_scale);
    const size_t spec_bytes = take_bytes(alloc_len * sizeof(uint64_t));
    auto *spec_f_all = e.stack.take(size_t(m) * spec_bytes, 64);
    auto *spec_g_all = e.stack.take(size_t(m) * spec_bytes, 64);
    const size_t per_worker_scratch = take_bytes(ctx.ntt_lay.scratch_bytes);
    const bool use_team = (e.team.t && e.team.width > 1 && m >= 4 && work_len >= 256);
    const unsigned nworkers = use_team ? sbn4::algo::min(e.team.width, unsigned(m)) : 1u;
    uint8_t *worker_scratch = per_worker_scratch ? static_cast<uint8_t *>(e.stack.take(size_t(nworkers) * per_worker_scratch, 64))
                                                 : nullptr;

    // Phase 1: h_hi = mulmid(f_pad + 1, k2 - 1, g, k); KEEP spec_g_all alive for Phase 2!
    auto run_p1 = [&](uint32_t p, frame &w_fr) noexcept {
        uint8_t *sf = static_cast<uint8_t *>(spec_f_all) + size_t(p) * spec_bytes;
        uint8_t *sg = static_cast<uint8_t *>(spec_g_all) + size_t(p) * spec_bytes;
        const uint64_t extra = fuse ? ctx.crt.m_r_inv[p] : 1ull;
        const exec serial_e{w_fr, {}};
        port.forward(ctx.prime_ctx, p, sf, buf_f[p], work_len, serial_e);
        port.forward(ctx.prime_ctx, p, sg, buf_g[p], work_len, serial_e);
        port.pointwise_mul(ctx.prime_ctx, p, sf, sf, sg, work_len);
        port.inverse(ctx.prime_ctx, p, buf_f[p], sf, work_len, extra, serial_e);
        if (!fuse) {
            const uint64_t pr = ctx.crt.primes[p];
            const uint64_t sc_m = ctx.crt.m_r_inv[p];
            for (size_t i = 0; i < d; ++i) mid_f[p][i] = uint64_t((u128(mid_f[p][i]) * sc_m) % pr);
        }
    };
    if (use_team) {
        struct job { decltype(run_p1) *fn; uint32_t m; uint8_t *sb; size_t pw; } jb{&run_p1, m, worker_scratch, per_worker_scratch};
        e.team.t->run(team_view{e.team.t, e.team.base, nworkers},
                      [](void *cp, unsigned rank, unsigned width) noexcept {
                          const auto &j = *static_cast<const job *>(cp);
                          frame wf(j.pw ? (j.sb + size_t(rank) * j.pw) : nullptr, j.pw);
                          const uint32_t lo = (j.m * rank) / width, hi = (j.m * (rank + 1)) / width;
                          for (uint32_t p = lo; p < hi; ++p) (*j.fn)(p, wf);
                      },
                      &jb);
    } else {
        frame wf(worker_scratch, per_worker_scratch);
        for (uint32_t p = 0; p < m; ++p) run_p1(p, wf);
    }

    auto *h_hi = e.stack.take<core::limb>(d * nm);
    if (port.explicit_crt) port.explicit_crt(ctx.crt_priv, ctx.prime_ctx, h_hi, d, nm, mid_f, m, e);
    else generic_explicit_crt(ctx.crt, h_hi, d, mid_f, e);

    // Phase 2: gh[0..d) = (g[0..k) * h_hi[0..d)) mod x^d, reusing spec_g_all!
    // Degree <= k + d - 2 = k2 - 2 < work_len => ZERO cyclic wrap!
    if (port.multi_mod) port.multi_mod(ctx.crt_priv, ctx.prime_ctx, buf_f, m, h_hi, d, nm, e);
    else generic_multi_mod(ctx.crt, buf_f, h_hi, d, e);
    for (uint32_t p = 0; p < m; ++p) {
        if (d < work_len) std::memset(buf_f[p] + d, 0, (work_len - d) * sizeof(uint64_t));
    }

    auto run_p2 = [&](uint32_t p, frame &w_fr) noexcept {
        uint8_t *sf = static_cast<uint8_t *>(spec_f_all) + size_t(p) * spec_bytes;
        uint8_t *sg = static_cast<uint8_t *>(spec_g_all) + size_t(p) * spec_bytes;
        const uint64_t extra = fuse ? ctx.crt.m_r_inv[p] : 1ull;
        const exec serial_e{w_fr, {}};
        port.forward(ctx.prime_ctx, p, sf, buf_f[p], work_len, serial_e);
        port.pointwise_mul(ctx.prime_ctx, p, sf, sf, sg, work_len);
        port.inverse(ctx.prime_ctx, p, buf_f[p], sf, work_len, extra, serial_e);
        if (!fuse) {
            const uint64_t pr = ctx.crt.primes[p];
            const uint64_t sc_m = ctx.crt.m_r_inv[p];
            for (size_t i = 0; i < d; ++i) buf_f[p][i] = uint64_t((u128(buf_f[p][i]) * sc_m) % pr);
        }
    };
    if (use_team) {
        struct job { decltype(run_p2) *fn; uint32_t m; uint8_t *sb; size_t pw; } jb{&run_p2, m, worker_scratch, per_worker_scratch};
        e.team.t->run(team_view{e.team.t, e.team.base, nworkers},
                      [](void *cp, unsigned rank, unsigned width) noexcept {
                          const auto &j = *static_cast<const job *>(cp);
                          frame wf(j.pw ? (j.sb + size_t(rank) * j.pw) : nullptr, j.pw);
                          const uint32_t lo = (j.m * rank) / width, hi = (j.m * (rank + 1)) / width;
                          for (uint32_t p = lo; p < hi; ++p) (*j.fn)(p, wf);
                      },
                      &jb);
    } else {
        frame wf(worker_scratch, per_worker_scratch);
        for (uint32_t p = 0; p < m; ++p) run_p2(p, wf);
    }

    if (port.explicit_crt) port.explicit_crt(ctx.crt_priv, ctx.prime_ctx, g + k * nm, d, nm, buf_f, m, e);
    else generic_explicit_crt(ctx.crt, g + k * nm, d, buf_f, e);
    for (size_t i = 0; i < d; ++i) ctx.ring.neg(g + (k + i) * nm, g + (k + i) * nm);
}

// Fast O(n^2) delayed-REDC basecase series inversion for small n <= 16 (zero Newton/dispatch overhead!).
// Computes g[0..n) = f(x)^(-1) mod x^n given f[0] == one_domain. Returns true if handled.
bool inv_series_basecase(const poly_mod_ctx &ctx, core::limb *g, const core::limb *f_pad, size_t n,
                         frame &scratch) noexcept {
    const mod_ring &ring = ctx.ring;
    const size_t nm = ring.nm;
    std::memcpy(g, ctx.one_domain, nm * sizeof(core::limb));
    if (n <= 1) return true;

    if (nm == 1) {
        const uint64_t mod = ring.m[0];
        const unsigned lz = ring.lz;
        const uint64_t dn = ring.m_top_norm;
        const uint64_t inv21 = ring.m_inv21;
        uint64_t fm[32];
        if (ring.odd && !ring.mont_domain) {
            for (size_t i = 1; i < n; ++i) fm[i] = ring.m64.to(f_pad[i]);
        } else {
            for (size_t i = 1; i < n; ++i) fm[i] = f_pad[i];
        }
        for (size_t k = 1; k < n; ++k) {
            uint64_t s0 = 0, s1 = 0, s2 = 0;
            for (size_t i = 1; i <= k; ++i) {
                const u128 p = u128(fm[i]) * g[k - i];
                const u128 lo = u128(s0) + uint64_t(p);
                s0 = uint64_t(lo);
                const u128 hi = u128(s1) + uint64_t(p >> 64) + uint64_t(lo >> 64);
                s1 = uint64_t(hi);
                s2 += uint64_t(hi >> 64);
            }
            const uint64_t rem1 = uint64_t(((u128(s2) << 64) | s1) % mod);
            uint64_t val = 0;
            if (ring.odd) {
                val = ring.m64.redc((u128(rem1) << 64) | s0);
            } else {
                const uint64_t nh = (rem1 << lz) | (lz ? (s0 >> (64 - lz)) : 0);
                const uint64_t nl = s0 << lz;
                uint64_t rn = 0;
                (void)core::divword::div_2by1(rn, nh, nl, dn, inv21);
                val = rn >> lz;
            }
            g[k] = val ? (mod - val) : 0;
        }
        return true;
    }

    if (ring.odd && nm <= core::mont::max_limbs) {
        frame_scope sc(scratch);
        const core::limb *fp = f_pad;
        if (!ring.mont_domain) {
            auto *fm = scratch.take<core::limb>(n * nm);
            for (size_t i = 1; i < n; ++i) core::mont::to(ring.mfix, fm + i * nm, f_pad + i * nm);
            fp = fm;
        }
        core::limb acc[2 * core::mont::max_limbs + 1];
        core::limb prod[2 * core::mont::max_limbs];
        core::limb tmp[core::mont::max_limbs];
        for (size_t k = 1; k < n; ++k) {
            std::memset(acc, 0, (2 * nm + 1) * sizeof(core::limb));
            for (size_t i = 1; i <= k; ++i) {
                core::mul_basecase(prod, fp + i * nm, nm, g + (k - i) * nm, nm);
                acc[2 * nm] += core::add_n(acc, acc, prod, 2 * nm);
            }
            ring.reduce_n_plus_1(acc + nm, acc + nm);
            core::mont::redc(ring.mfix, tmp, acc);
            ring.neg(g + k * nm, tmp);
        }
        return true;
    }
    return false;
}

}  // namespace

status poly_ctx_bytes(size_t nm, size_t max_poly_len, size_t &persist_bytes, size_t &scratch_bytes,
                      const ntt_port *forced_port) noexcept {
    if (nm == 0) return status{code::unsupported, subject::domain, 0, 0, 0};
    const size_t max_len = sbn4::algo::max(size_t(64), next_pow2(max_poly_len ? max_poly_len : 64));
    const size_t max_bits = nm * 64;
    const size_t min_bits = (nm - 1) * 64 + 1;
    const ntt_port *port = select_ntt_port(max_bits, max_len, forced_port);
    uint32_t m = port ? crt_primes_needed(*port, max_bits, max_len) : 0u;
    if (!port) {
        // An nm-limb modulus with leading zeros (e.g. 1480-bit 24-limb) may still fit the port with up to max_primes!
        port = select_ntt_port(min_bits, max_len, forced_port);
        if (port) m = port->info.max_primes;
    }

    persist_bytes = take_bytes(nm * sizeof(core::limb)) * 3 + 256;   // modulus + one_domain + optional r_inv
    scratch_bytes = 4096;
    if (!port) {
        if (forced_port) return status{code::unsupported, subject::size_limit, 0, nm, forced_port->info.max_primes};
        return ok_status();   // KS-only mode: zero CRT/NTT tables needed!
    }
    ntt_layout lay{};
    const status st = port->query({m, max_len, true}, lay);
    if (!st.ok()) return st;
    persist_bytes += lay.prime_ctx_bytes + lay.crt_priv_bytes + crt_common_bytes(m, nm) + 512;
    scratch_bytes = sbn4::algo::max(scratch_bytes, crt_common_scratch_bytes(m, nm) + lay.scratch_bytes + 512);
    return ok_status();
}

status poly_ctx_init(poly_mod_ctx &ctx, frame &persist, const exec &e, const core::limb *m_in, size_t nm,
                     size_t max_poly_len, bool mont_domain, const ntt_port *forced_port) noexcept {
    ctx = poly_mod_ctx{};
    nm = strip_limbs(m_in, nm);
    if (nm == 0 || (nm == 1 && m_in[0] < 2)) return status{code::unsupported, subject::domain, 0, 0, 0};

    size_t need_p = 0, need_s = 0;
    const status qs = poly_ctx_bytes(nm, max_poly_len, need_p, need_s, forced_port);
    if (!qs.ok()) return qs;
    if (persist.room(64) < need_p) return status{code::insufficient, subject::memory_bytes, 0, need_p, persist.room(64)};
    if (e.stack.room(64) < need_s) return status{code::insufficient, subject::memory_bytes, 0, need_s, e.stack.room(64)};

    auto *m_copy = persist.take<core::limb>(nm);
    std::memcpy(m_copy, m_in, nm * sizeof(core::limb));
    ctx.ring.init(m_copy, nm, mont_domain);

    ctx.one_domain = persist.take<core::limb>(nm);
    if (!ctx.ring.mont_domain) {
        std::memset(ctx.one_domain, 0, nm * sizeof(core::limb));
        ctx.one_domain[0] = 1;
    } else if (nm == 1) {
        ctx.one_domain[0] = ctx.ring.m64.one;
    } else if (nm <= core::mont::max_limbs) {
        std::memcpy(ctx.one_domain, ctx.ring.mfix.one, nm * sizeof(core::limb));
    } else {
        compute_r_mod_n(ctx.one_domain, m_copy, nm);
    }

    // Precompute compact u52x8 basecase constants once per modulus (odd N, 2 <= nm <= 16).
    if (ctx.ring.odd && nm >= 2 && nm <= core::mont::max_limbs) {
        const uint8_t bkt = select_u52_bucket(ctx.ring.bits);
        if (bkt != 0) {
            constexpr uint64_t m52 = (uint64_t(1) << 52) - 1;
            ctx.u52.bucket = bkt;
            const size_t slack = size_t(52) * bkt - ctx.ring.bits;
            ctx.u52.headroom = slack >= 16 ? 65536u : (uint32_t(1) << slack);
            for (unsigned d = 0; d < bkt; ++d) {
                const unsigned bit = d * 52;
                const unsigned wi = bit >> 6, sh = bit & 63u;
                uint64_t v = (wi < nm) ? (m_copy[wi] >> sh) : 0;
                if (sh > 12 && wi + 1 < nm) v |= m_copy[wi + 1] << (64 - sh);
                ctx.u52.n[d] = v & m52;
            }
            uint64_t inv = (3 * m_copy[0]) ^ 2;
            for (int it = 0; it < 4; ++it) inv *= 2 - m_copy[0] * inv;
            ctx.u52.n0inv = (0 - inv) & m52;
            // scale = 2^E mod N in [0, N): R_52^2 (std) or R_52^2 * R_64^-1 (mont_domain).
            const size_t exp_e = ctx.ring.mont_domain ? (size_t(104) * bkt - 64 * nm) : (size_t(104) * bkt);
            core::limb base_m[core::mont::max_limbs];
            core::limb acc_m[core::mont::max_limbs];
            core::limb scale_std[core::mont::max_limbs];
            ctx.ring.add(base_m, ctx.ring.mfix.one, ctx.ring.mfix.one);
            std::memcpy(acc_m, ctx.ring.mfix.one, nm * sizeof(core::limb));
            for (int bit = 63 - __builtin_clzll(uint64_t(exp_e)); bit >= 0; --bit) {
                core::mont::sqr(ctx.ring.mfix, acc_m, acc_m);
                if ((exp_e >> bit) & 1u) core::mont::mul(ctx.ring.mfix, acc_m, acc_m, base_m);
            }
            core::mont::from(ctx.ring.mfix, scale_std, acc_m);
            for (unsigned d = 0; d < bkt; ++d) {
                const unsigned bit = d * 52;
                const unsigned wi = bit >> 6, sh = bit & 63u;
                uint64_t v = (wi < nm) ? (scale_std[wi] >> sh) : 0;
                if (sh > 12 && wi + 1 < nm) v |= scale_std[wi + 1] << (64 - sh);
                ctx.u52.scale[d] = v & m52;
            }
        }
    }

    const size_t max_len = sbn4::algo::max(size_t(64), next_pow2(max_poly_len ? max_poly_len : 64));
    const ntt_port *port = select_ntt_port(ctx.ring.bits, max_len, forced_port);
    if (!port) {
        if (forced_port) return status{code::unsupported, subject::size_limit, 0, ctx.ring.bits, forced_port->info.max_primes};
        ctx.use_ks_only = true;
        if (ctx.ring.mont_domain) {
            ctx.crt.r_inv_mod_n = persist.take<core::limb>(nm);
            compute_r_inv_mod_n_ops(ctx.crt.r_inv_mod_n, m_copy, nm);
        }
        return ok_status();
    }

    ctx.port = port;
    ctx.max_ntt_len = max_len;
    ctx.crt_primes = crt_primes_needed(*port, ctx.ring.bits, max_len);
    const status st = port->query({ctx.crt_primes, max_len, true}, ctx.ntt_lay);
    if (!st.ok()) return st;

    ctx.prime_ctx = persist.take(ctx.ntt_lay.prime_ctx_bytes, 64);
    {
        frame_scope sc(e.stack);
        port->init_primes(ctx.prime_ctx, ctx.crt_primes, max_len, e.stack);
    }

    crt_common_init(ctx.crt, ctx.ring, *port, ctx.crt_primes, persist, e);
    if (ctx.ntt_lay.crt_priv_bytes && port->crt_init) {
        ctx.crt_priv = persist.take(ctx.ntt_lay.crt_priv_bytes, 64);
        frame_scope sc(e.stack);
        port->crt_init(ctx.crt_priv, ctx.crt, persist, e.stack);
    }
    return ok_status();
}

size_t poly_mul_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb, const plan::tuning &tu) noexcept {
    if (na == 0 || nb == 0) return 0;
    const size_t out_len = na + nb - 1;
    if (should_use_crt_ntt(ctx, na, nb, out_len)) return crt_ntt_scratch_bytes(ctx, out_len);
    if (ctx.use_ks_only || (ctx.port && out_len > ctx.max_ntt_len)) {
        if (should_use_ks(ctx, na, nb)) return mul_ks_bytes(ctx, na, nb, tu);
    }
    return mul_small_bytes(ctx, na, nb);
}

size_t poly_mulmid_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb, const plan::tuning &tu) noexcept {
    if (na < nb || nb == 0) return 0;
    if (should_use_crt_ntt(ctx, na, nb, na, true)) return crt_ntt_scratch_bytes(ctx, na);
    if (ctx.use_ks_only || (ctx.port && na > ctx.max_ntt_len)) {
        if (should_use_ks(ctx, na, nb)) return mulmid_ks_bytes(ctx, na, nb, tu);
    }
    return mul_small_bytes(ctx, na, nb);
}

status poly_mul(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                const core::limb *b, size_t nb, const plan::tuning &tu) noexcept {
    if (na == 0 || nb == 0) return ok_status();
    const size_t out_len = na + nb - 1;
    const size_t need = poly_mul_bytes(ctx, na, nb, tu);
    if (e.stack.room(64) < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room(64)};

    if (should_use_crt_ntt(ctx, na, nb, out_len, false)) {
        crt_ntt_mul_exec(ctx, e, r, a, na, b, nb);
        return ok_status();
    }
    if ((ctx.use_ks_only || (ctx.port && out_len > ctx.max_ntt_len)) && should_use_ks(ctx, na, nb)) {
        return mul_ks_exec(ctx, e, r, a, na, b, nb, tu);
    }
    mul_small_dispatch(ctx, e, r, a, na, b, nb);
    return ok_status();
}

status poly_sqr(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                const plan::tuning &tu) noexcept {
    return poly_mul(ctx, e, r, a, na, a, na, tu);
}

status poly_mulmid(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *a, size_t na,
                   const core::limb *b, size_t nb, const plan::tuning &tu) noexcept {
    if (nb == 0 || na < nb) return status{code::unsupported, subject::domain, 0, na, nb};
    const size_t need = poly_mulmid_bytes(ctx, na, nb, tu);
    if (e.stack.room(64) < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room(64)};

    if (should_use_crt_ntt(ctx, na, nb, na, true)) {
        crt_ntt_mulmid_exec(ctx, e, r, a, na, b, nb);
        return ok_status();
    }
    if ((ctx.use_ks_only || (ctx.port && na > ctx.max_ntt_len)) && should_use_ks(ctx, na, nb)) {
        return mulmid_ks_exec(ctx, e, r, a, na, b, nb, tu);
    }
    mulmid_small_dispatch(ctx, e, r, a, na, b, nb);
    return ok_status();
}

size_t poly_mulmid_pair_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb1, size_t nb2,
                              const plan::tuning &tu) noexcept {
    return sbn4::algo::max(poly_mulmid_bytes(ctx, na, nb1, tu), poly_mulmid_bytes(ctx, na, nb2, tu));
}

status poly_mulmid_pair(const poly_mod_ctx &ctx, const exec &e, core::limb *r1, core::limb *r2, const core::limb *a,
                        size_t na, const core::limb *b1, size_t nb1, const core::limb *b2, size_t nb2,
                        const plan::tuning &tu) noexcept {
    if (nb1 == 0 || nb2 == 0 || na < nb1 || na < nb2) return status{code::unsupported, subject::domain, 0, na, nb1};
    const size_t need = poly_mulmid_pair_bytes(ctx, na, nb1, nb2, tu);
    if (e.stack.room(64) < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room(64)};

    if (should_use_crt_ntt(ctx, na, sbn4::algo::min(nb1, nb2), na, true)) {
        crt_ntt_mulmid_pair_exec(ctx, e, r1, r2, a, na, b1, nb1, b2, nb2);
        return ok_status();
    }
    status st = poly_mulmid(ctx, e, r1, a, na, b1, nb1, tu);
    if (!st.ok()) return st;
    return poly_mulmid(ctx, e, r2, a, na, b2, nb2, tu);
}

size_t poly_inv_series_bytes(const poly_mod_ctx &ctx, size_t n, const plan::tuning &tu) noexcept {
    if (n <= 1) return 0;
    const size_t nm = ctx.ring.nm;
    const size_t k = (n + 1) / 2;
    const size_t h_len = n - k;
    return take_bytes((n + 2 * h_len + n + 4) * nm * sizeof(core::limb)) +
           sbn4::algo::max(poly_mulmid_bytes(ctx, n - 1, k, tu), poly_mul_bytes(ctx, k, h_len, tu)) + 2048;
}

status poly_inv_series(const poly_mod_ctx &ctx, const exec &e, core::limb *r, const core::limb *f, size_t nf, size_t n,
                       const plan::tuning &tu) noexcept {
    if (n == 0) return ok_status();
    if (nf == 0) return status{code::unsupported, subject::domain, 0, 0, 1};
    const size_t nm = ctx.ring.nm;
    // Verify f[0] == 1 (in ctx's domain): monic reversed polynomials always satisfy this with zero inversions.
    if (cmp_n(f, ctx.one_domain, nm) != 0) return status{code::unsupported, subject::domain, 0, 0, 1};
    if (n == 1) {
        std::memcpy(r, ctx.one_domain, nm * sizeof(core::limb));
        return ok_status();
    }
    const bool has_u52 =
        (ctx.u52.bucket != 0 && ctx.port && ctx.port->u52_hooks && ctx.port->u52_hooks->mul_window_aos);
    const size_t k_base_lim =
        has_u52 ? 8u : ((nm == 1) ? 20u : (nm <= 4 ? 16u : (nm <= 8 ? 16u : 12u)));
    if (n <= k_base_lim && (nm == 1 || (ctx.ring.odd && nm <= core::mont::max_limbs))) {
        const size_t base_need = take_bytes(2 * n * nm * sizeof(core::limb)) + 128;
        if (e.stack.room(64) < base_need)
            return status{code::insufficient, subject::memory_bytes, 0, base_need, e.stack.room(64)};
        frame_scope bsc(e.stack);
        auto *f_pad = e.stack.take<core::limb>(n * nm);
        const size_t copy_n = nf < n ? nf : n;
        std::memcpy(f_pad, f, copy_n * nm * sizeof(core::limb));
        if (copy_n < n) std::memset(f_pad + copy_n * nm, 0, (n - copy_n) * nm * sizeof(core::limb));
        if (inv_series_basecase(ctx, r, f_pad, n, e.stack)) return ok_status();
    }
    const size_t need = poly_inv_series_bytes(ctx, n, tu);
    if (e.stack.room(64) < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room(64)};

    frame_scope sc(e.stack);
    // Copy f (padded to n) so r may alias f cleanly.
    auto *f_pad = e.stack.take<core::limb>(n * nm);
    const size_t copy_n = nf < n ? nf : n;
    std::memcpy(f_pad, f, copy_n * nm * sizeof(core::limb));
    if (copy_n < n) std::memset(f_pad + copy_n * nm, 0, (n - copy_n) * nm * sizeof(core::limb));

    // Build exact precision ladder down to basecase k0 <= k_base_lim (or 1 if general fallback).
    const bool has_base = (nm == 1 || (ctx.ring.odd && nm <= core::mont::max_limbs));
    const size_t stop_at = has_base ? k_base_lim : 1u;
    size_t steps[64];
    unsigned ns = 0;
    size_t k0 = n;
    while (k0 > stop_at) {
        steps[ns++] = k0;
        k0 = (k0 + 1) >> 1;
    }

    auto *g = e.stack.take<core::limb>(n * nm);
    if (has_base) {
        (void)inv_series_basecase(ctx, g, f_pad, k0, e.stack);
    } else {
        std::memcpy(g, ctx.one_domain, nm * sizeof(core::limb));
    }
    size_t k = k0;

    auto *h_hi = e.stack.take<core::limb>(n * nm);
    auto *gh = e.stack.take<core::limb>(n * nm);

    for (unsigned s = ns; s-- > 0;) {
        const size_t k2 = steps[s];     // k < k2 <= 2*k
        const size_t d = k2 - k;        // number of new coefficients to compute (1 <= d <= k)

        if (should_use_crt_ntt(ctx, k2 - 1, k, k2 - 1, true)) {
            crt_ntt_inv_step(ctx, e, g, f_pad, k, k2);
            k = k2;
            continue;
        }

        // 1. h_hi[0 .. d) = coeffs [k .. k2 - 1] of f * g = mulmid(f_pad[1 .. k2 - 1], k2 - 1, g, k).
        status st = poly_mulmid(ctx, e, h_hi, f_pad + nm, k2 - 1, g, k, tu);
        if (!st.ok()) return st;

        // 2. gh[0 .. d) = (g[0 .. d) * h_hi[0 .. d)) mod x^d (truncated low half directly when u52 applies!).
        if (has_u52 && d >= 5 && 2 * d < 15u * size_t(ctx.u52.headroom) &&
            !should_use_crt_ntt(ctx, d, d, 2 * d - 1, false)) {
            ctx.port->u52_hooks->mul_window_aos(gh, g, d, h_hi, d, 0, d, nm, ctx.u52, e.stack);
        } else {
            st = poly_mul(ctx, e, gh, g, d, h_hi, d, tu);
            if (!st.ok()) return st;
        }

        // 3. g[k + i] = -gh[i] mod N for i = 0 .. d - 1.
        for (size_t i = 0; i < d; ++i) ctx.ring.neg(g + (k + i) * nm, gh + i * nm);
        k = k2;
    }

    std::memcpy(r, g, n * nm * sizeof(core::limb));
    return ok_status();
}

size_t poly_divrem_monic_bytes(const poly_mod_ctx &ctx, size_t na, size_t nb, const plan::tuning &tu) noexcept {
    if (nb <= 1 || na < nb) return 0;
    const size_t nm = ctx.ring.nm;
    const size_t qn = na - nb + 1;
    const size_t bn = nb - 1;
    if (qn <= 12 || bn <= 12) return take_bytes((na + qn + 4) * nm * sizeof(core::limb)) + 1024;
    const size_t bufs = take_bytes((na + nb + 3 * qn + na + 8) * nm * sizeof(core::limb));
    const size_t work = sbn4::algo::max({poly_inv_series_bytes(ctx, qn, tu), poly_mul_bytes(ctx, qn, qn, tu),
                                         poly_mul_bytes(ctx, qn, bn, tu)});
    return bufs + work + 2048;
}

status poly_divrem_monic(const poly_mod_ctx &ctx, const exec &e, core::limb *q, core::limb *rem, const core::limb *a,
                         size_t na, const core::limb *b, size_t nb, const plan::tuning &tu) noexcept {
    if (nb == 0) return status{code::unsupported, subject::domain, 0, 0, 1};
    const size_t nm = ctx.ring.nm;
    if (cmp_n(b + (nb - 1) * nm, ctx.one_domain, nm) != 0)
        return status{code::unsupported, subject::domain, 0, 0, 1};
    const size_t bn = nb - 1;   // degree of b (remainder length)
    if (na < nb) {
        if (rem) {
            if (na && rem != a) std::memcpy(rem, a, na * nm * sizeof(core::limb));
            if (na < bn) std::memset(rem + na * nm, 0, (bn - na) * nm * sizeof(core::limb));
        }
        return ok_status();
    }
    if (nb == 1) {
        if (q && q != a) std::memcpy(q, a, na * nm * sizeof(core::limb));
        return ok_status();
    }
    const size_t need = poly_divrem_monic_bytes(ctx, na, nb, tu);
    if (e.stack.room(64) < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room(64)};

    const size_t qn = na - nb + 1;
    frame_scope sc(e.stack);

    // Small synthetic division directly in Z / N Z when qn or deg(b) is tiny (no inversion overhead).
    if ((qn <= 12 || bn <= 12) && (ctx.ring.nm == 1 || (ctx.ring.odd && ctx.ring.nm <= core::mont::max_limbs))) {
        auto *w = e.stack.take<core::limb>(na * nm);
        auto *qbuf = e.stack.take<core::limb>(qn * nm);
        std::memcpy(w, a, na * nm * sizeof(core::limb));
        core::limb prod[core::mont::max_limbs];
        for (size_t i = qn; i-- > 0;) {
            const core::limb *qi = w + (i + bn) * nm;
            std::memcpy(qbuf + i * nm, qi, nm * sizeof(core::limb));
            if (is_zero_n(qi, nm)) continue;
            for (size_t j = 0; j < bn; ++j) {
                ctx.ring.mul_small(prod, qi, b + j * nm);
                ctx.ring.sub(w + (i + j) * nm, w + (i + j) * nm, prod);
            }
        }
        if (q) std::memcpy(q, qbuf, qn * nm * sizeof(core::limb));
        if (rem) std::memcpy(rem, w, bn * nm * sizeof(core::limb));
        return ok_status();
    }

    // Fast Newton division: rev(q) = rev(a) * inv_series(rev(b), qn) mod x^qn.
    auto *brev = e.stack.take<core::limb>(nb * nm);
    for (size_t i = 0; i < nb; ++i) std::memcpy(brev + i * nm, b + (nb - 1 - i) * nm, nm * sizeof(core::limb));
    auto *binv = e.stack.take<core::limb>(qn * nm);
    status st = poly_inv_series(ctx, e, binv, brev, nb, qn, tu);
    if (!st.ok()) return st;

    auto *arev = e.stack.take<core::limb>(qn * nm);
    for (size_t i = 0; i < qn; ++i) std::memcpy(arev + i * nm, a + (na - 1 - i) * nm, nm * sizeof(core::limb));

    auto *qrev_full = e.stack.take<core::limb>((2 * qn - 1) * nm);
    st = poly_mul(ctx, e, qrev_full, arev, qn, binv, qn, tu);
    if (!st.ok()) return st;

    auto *qbuf = e.stack.take<core::limb>(qn * nm);
    for (size_t i = 0; i < qn; ++i) std::memcpy(qbuf + i * nm, qrev_full + (qn - 1 - i) * nm, nm * sizeof(core::limb));

    if (rem) {
        // rem = (a - q * b_low) mod x^bn (we only need the low `bn` coefficients of q * b!).
        const size_t ql_lo = qn < bn ? qn : bn;
        auto *qb = e.stack.take<core::limb>((ql_lo + bn - 1) * nm);
        st = poly_mul(ctx, e, qb, qbuf, ql_lo, b, bn, tu);
        if (!st.ok()) return st;
        for (size_t i = 0; i < bn; ++i) ctx.ring.sub(rem + i * nm, a + i * nm, qb + i * nm);
    }
    if (q) std::memcpy(q, qbuf, qn * nm * sizeof(core::limb));
    return ok_status();
}

status poly_rem_monic(const poly_mod_ctx &ctx, const exec &e, core::limb *rem, const core::limb *a, size_t na,
                      const core::limb *b, size_t nb, const plan::tuning &tu) noexcept {
    return poly_divrem_monic(ctx, e, nullptr, rem, a, na, b, nb, tu);
}

}  // namespace sbn4::poly
