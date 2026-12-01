// SPDX-License-Identifier: LGPL-3.0-or-later
// Shared algebraic CRT setup, generic prime-width-agnostic Multi-Mod / Explicit CRT,
// port selector, and portable reference NTT port over the 64-prime p48 bank.
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/div_word.hpp"
#include "core/word.hpp"
#include "poly/gen/p48_primes.hpp"
#include "poly/ntt_port.hpp"
#include <cmath>
#include <cstring>

namespace sbn4::poly {

namespace {

inline uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t p) noexcept {
    return uint64_t((u128(a) * b) % p);
}

inline uint64_t powmod_u64(uint64_t a, uint64_t e, uint64_t p) noexcept {
    uint64_t r = 1;
    a %= p;
    for (; e; e >>= 1, a = mulmod_u64(a, a, p))
        if (e & 1) r = mulmod_u64(r, a, p);
    return r;
}

inline uint64_t invmod_u64(uint64_t a, uint64_t p) noexcept { return powmod_u64(a, p - 2, p); }

// Compute 2^(-64 * nm) mod N for odd N into out[0..nm).
void compute_r_inv_mod_n(core::limb *out, const core::limb *m, size_t nm) noexcept {
    std::memset(out, 0, nm * sizeof(core::limb));
    out[0] = 1;
    const size_t total_bits = 64 * nm;
    for (size_t step = 0; step < total_bits; ++step) {
        core::limb top = 0;
        if (out[0] & 1) top = core::add_n(out, out, m, nm);
        for (size_t i = 0; i + 1 < nm; ++i) out[i] = (out[i] >> 1) | (out[i + 1] << 63);
        out[nm - 1] = (out[nm - 1] >> 1) | (top << 63);
    }
}

// Multiply nm-limb x (< N) by scalar s (< 2^62) mod N into dst[0..nm).
void mul_scalar_mod_n(core::limb *dst, const core::limb *x, uint64_t s, const mod_ring &ring,
                      core::limb *tmp_np1) noexcept {
    const size_t nm = ring.nm;
    tmp_np1[nm] = core::mul_1(tmp_np1, x, nm, s);
    ring.reduce_n_plus_1(dst, tmp_np1);
}

// Multiply nm-limb x (< N) by nm-limb y (< N) mod N using scalar schoolbook + reduce (setup only, nm <= 32).
void mul_mod_n_setup(core::limb *dst, const core::limb *x, const core::limb *y, const mod_ring &ring,
                     core::limb *tmp_2n) noexcept {
    const size_t nm = ring.nm;
    if (nm == 1) {
        const u128 p = u128(x[0]) * y[0];
        tmp_2n[0] = core::limb(p);
        tmp_2n[1] = core::limb(p >> 64);
        ring.reduce_n_plus_1(dst, tmp_2n);
        return;
    }
    if (ring.odd && nm <= core::mont::max_limbs) {
        core::limb xm[core::mont::max_limbs];
        core::mont::to(ring.mfix, xm, x);
        core::mont::mul(ring.mfix, dst, xm, y);
        return;
    }
    // General fallback (even N or nm > 16 during setup): Horner by limb of y using reduce_n_plus_1.
    std::memset(dst, 0, nm * sizeof(core::limb));
    core::limb *acc = tmp_2n;   // nm + 1 limbs
    for (size_t j = nm; j-- > 0;) {
        // dst = (dst * 2^64 + x * y[j]) mod N
        // First shift dst left by 1 limb and reduce:
        acc[0] = 0;
        std::memcpy(acc + 1, dst, nm * sizeof(core::limb));
        ring.reduce_n_plus_1(dst, acc);
        // Split y[j] into two 32-bit halves so reduce_n_plus_1 always sees < 2^32 * N.
        const uint64_t y_hi = y[j] >> 32;
        const uint64_t y_lo = y[j] & 0xFFFFFFFFull;
        if (y_hi) {
            acc[nm] = core::mul_1(acc, x, nm, y_hi);
            ring.reduce_n_plus_1(acc, acc);
            // Multiply by 2^32:
            core::limb carry = 0;
            for (size_t t = 0; t < nm; ++t) {
                const core::limb v = acc[t];
                acc[t] = (v << 32) | carry;
                carry = v >> 32;
            }
            acc[nm] = carry;
            ring.reduce_n_plus_1(acc, acc);
            ring.add(dst, dst, acc);
        }
        if (y_lo) {
            acc[nm] = core::mul_1(acc, x, nm, y_lo);
            ring.reduce_n_plus_1(acc, acc);
            ring.add(dst, dst, acc);
        }
    }
}

// ---- Portable reference NTT port (p48 primes, scalar radix-2 DIT/DIF) ----

struct portable_prime_ctx {
    uint32_t m = 0;
    size_t max_len = 0;
    uint64_t *fwd_roots = nullptr;   // m * max_len (packed per prime: level-by-level twiddles)
    uint64_t *inv_roots = nullptr;   // m * max_len
    uint64_t *p = nullptr;           // m
};

status portable_query(const ntt_req &req, ntt_layout &out) noexcept {
    if (req.num_primes == 0 || req.num_primes > gen::p48_max_primes)
        return status{code::unsupported, subject::size_limit, 0, req.num_primes, gen::p48_max_primes};
    size_t k = 1;
    unsigned lg = 0;
    while (k < req.max_len) {
        k <<= 1;
        ++lg;
    }
    if (lg > gen::p48_min_root_log)
        return status{code::unsupported, subject::size_limit, 0, lg, gen::p48_min_root_log};
    const size_t m = req.num_primes;
    out.prime_ctx_bytes = take_bytes(sizeof(portable_prime_ctx)) + 2 * take_bytes(m * k * sizeof(uint64_t)) +
                          take_bytes(m * sizeof(uint64_t)) + 256;
    out.crt_priv_bytes = 0;
    out.spec_slot_bytes = take_bytes(k * sizeof(uint64_t));
    out.scratch_bytes = 256;
    return ok_status();
}

void portable_init_primes(void *prime_ctx_mem, uint32_t m, size_t max_len, frame &) noexcept {
    size_t k = 1;
    unsigned lg = 0;
    while (k < max_len) {
        k <<= 1;
        ++lg;
    }
    // Lay out header directly at prime_ctx_mem (8B+ aligned) and 64B-aligned sub-arrays after it.
    auto *ctx = static_cast<portable_prime_ctx *>(prime_ctx_mem);
    const size_t cap = take_bytes(sizeof(portable_prime_ctx)) + 2 * take_bytes(size_t(m) * k * sizeof(uint64_t)) +
                       take_bytes(size_t(m) * sizeof(uint64_t)) + 256;
    frame pf(static_cast<uint8_t *>(prime_ctx_mem) + sizeof(portable_prime_ctx), cap - sizeof(portable_prime_ctx));
    ctx->m = m;
    ctx->max_len = k;
    ctx->fwd_roots = pf.take<uint64_t>(size_t(m) * k);
    ctx->inv_roots = pf.take<uint64_t>(size_t(m) * k);
    ctx->p = pf.take<uint64_t>(m);

    for (uint32_t r = 0; r < m; ++r) {
        const auto &e = gen::p48_bank[r];
        const uint64_t p = e.p;
        ctx->p[r] = p;
        // Compute primitive k-th root of unity z = root_top^(2^(root_log - lg)) mod p.
        uint64_t zf = e.root_top;
        uint64_t zi = e.root_top_inv;
        for (unsigned s = lg; s < e.root_log; ++s) {
            zf = mulmod_u64(zf, zf, p);
            zi = mulmod_u64(zi, zi, p);
        }
        uint64_t *fr = ctx->fwd_roots + size_t(r) * k;
        uint64_t *ir = ctx->inv_roots + size_t(r) * k;
        // Store powers for each butterfly stage m_len = 2, 4, ..., k:
        // At stage half = m_len / 2, slot [half + j] holds (z^(k / m_len))^j.
        fr[0] = 1;
        ir[0] = 1;
        for (size_t half = 1; half < k; half <<= 1) {
            const size_t step = k / (2 * half);
            const uint64_t wf = powmod_u64(zf, step, p);
            const uint64_t wi = powmod_u64(zi, step, p);
            uint64_t cf = 1, ci = 1;
            for (size_t j = 0; j < half; ++j) {
                fr[half + j] = cf;
                ir[half + j] = ci;
                cf = mulmod_u64(cf, wf, p);
                ci = mulmod_u64(ci, wi, p);
            }
        }
    }
}

void portable_forward(const void *prime_ctx_mem, uint32_t p_idx, void *spec_out, const uint64_t *in, size_t len,
                      const exec &) noexcept {
    const auto &ctx = *static_cast<const portable_prime_ctx *>(prime_ctx_mem);
    const uint64_t p = ctx.p[p_idx];
    const uint64_t *fr = ctx.fwd_roots + size_t(p_idx) * ctx.max_len;
    auto *a = static_cast<uint64_t *>(spec_out);
    if (a != in) std::memcpy(a, in, len * sizeof(uint64_t));

    // Gentleman-Sande DIF (standard order -> bit-reversed order; matches DIT inverse with no bit-reversal!).
    for (size_t half = len >> 1; half >= 1; half >>= 1) {
        const uint64_t *w = fr + half;
        for (size_t base = 0; base < len; base += half << 1) {
            for (size_t j = 0; j < half; ++j) {
                const uint64_t u = a[base + j];
                const uint64_t v = a[base + j + half];
                uint64_t s = u + v;
                if (s >= p) s -= p;
                const uint64_t d = u >= v ? (u - v) : (u + p - v);
                a[base + j] = s;
                a[base + j + half] = mulmod_u64(d, w[j], p);
            }
        }
    }
}

void portable_pointwise_mul(const void *prime_ctx_mem, uint32_t p_idx, void *spec_dst, const void *spec_a,
                            const void *spec_b, size_t len) noexcept {
    const auto &ctx = *static_cast<const portable_prime_ctx *>(prime_ctx_mem);
    const uint64_t p = ctx.p[p_idx];
    auto *dst = static_cast<uint64_t *>(spec_dst);
    const auto *a = static_cast<const uint64_t *>(spec_a);
    const auto *b = static_cast<const uint64_t *>(spec_b);
    for (size_t i = 0; i < len; ++i) dst[i] = mulmod_u64(a[i], b[i], p);
}

void portable_pointwise_fma(const void *prime_ctx_mem, uint32_t p_idx, void *spec_acc, const void *spec_a,
                            const void *spec_b, size_t len) noexcept {
    const auto &ctx = *static_cast<const portable_prime_ctx *>(prime_ctx_mem);
    const uint64_t p = ctx.p[p_idx];
    auto *acc = static_cast<uint64_t *>(spec_acc);
    const auto *a = static_cast<const uint64_t *>(spec_a);
    const auto *b = static_cast<const uint64_t *>(spec_b);
    for (size_t i = 0; i < len; ++i) {
        uint64_t s = acc[i] + mulmod_u64(a[i], b[i], p);
        if (s >= p) s -= p;
        acc[i] = s;
    }
}

void portable_inverse(const void *prime_ctx_mem, uint32_t p_idx, uint64_t *out, void *spec_in, size_t len,
                      uint64_t extra_scale, const exec &) noexcept {
    const auto &ctx = *static_cast<const portable_prime_ctx *>(prime_ctx_mem);
    const uint64_t p = ctx.p[p_idx];
    const uint64_t *ir = ctx.inv_roots + size_t(p_idx) * ctx.max_len;
    auto *a = static_cast<uint64_t *>(spec_in);

    // Cooley-Tukey DIT (bit-reversed order -> standard order).
    for (size_t half = 1; half < len; half <<= 1) {
        const uint64_t *w = ir + half;
        for (size_t base = 0; base < len; base += half << 1) {
            for (size_t j = 0; j < half; ++j) {
                const uint64_t u = a[base + j];
                const uint64_t v = mulmod_u64(a[base + j + half], w[j], p);
                uint64_t s = u + v;
                if (s >= p) s -= p;
                const uint64_t d = u >= v ? (u - v) : (u + p - v);
                a[base + j] = s;
                a[base + j + half] = d;
            }
        }
    }
    const uint64_t len_inv = invmod_u64(uint64_t(len), p);
    const uint64_t sc = mulmod_u64(len_inv, extra_scale % p, p);
    for (size_t i = 0; i < len; ++i) out[i] = mulmod_u64(a[i], sc, p);
}

constexpr ntt_port k_portable_port = {
    {
        "p48_portable",
        48,
        uint8_t(gen::p48_min_root_log),
        uint16_t(gen::p48_max_primes),
        uint32_t(ntt_cap::stored_spectrum) | uint32_t(ntt_cap::fuse_crt_scale) | uint32_t(ntt_cap::pointwise_fma),
        gen::p48_primes,
    },
    portable_query,
    portable_init_primes,
    portable_forward,
    portable_pointwise_mul,
    portable_inverse,
    nullptr,   // tft_round_len
    nullptr,   // tft_forward
    nullptr,   // tft_inverse
    portable_pointwise_fma,
    nullptr,   // crt_init
    nullptr,   // multi_mod
    nullptr,   // explicit_crt
    nullptr,   // u52_hooks
};

}  // namespace

const ntt_port &ntt_port_portable() noexcept { return k_portable_port; }

uint32_t crt_primes_needed(const ntt_port &port, size_t mod_bits, size_t max_terms) noexcept {
    // Need prod(p[0..m)) > 4 * max_terms * N^2 (2 bits slack => X/M < 0.25 => +0.25 bias lands in [q+0.25, q+0.50]).
    const double need_bits = 2.0 * double(mod_bits) + std::log2(double(max_terms > 1 ? max_terms : 1)) + 2.05;
    double acc_bits = 0.0;
    for (uint32_t r = 0; r < port.info.max_primes; ++r) {
        acc_bits += std::log2(double(port.info.primes[r]));
        if (acc_bits >= need_bits) return r + 1;
    }
    return 0;
}

const ntt_port *select_ntt_port(size_t mod_bits, size_t max_len, const ntt_port *forced) noexcept {
    auto fits = [&](const ntt_port &p) noexcept -> bool {
        size_t k = 1;
        unsigned lg = 0;
        while (k < max_len) {
            k <<= 1;
            ++lg;
        }
        if (lg > p.info.max_log2_len) return false;
        const uint32_t m = crt_primes_needed(p, mod_bits, max_len);
        return m > 0 && m <= p.info.max_primes;
    };
    if (forced) return fits(*forced) ? forced : nullptr;
    const ntt_port &fast = ntt_port_p48_ifma();
    if (fits(fast)) return &fast;
    return nullptr;
}

size_t crt_common_bytes(uint32_t m, size_t nm) noexcept {
    return take_bytes(size_t(m) * sizeof(uint64_t)) * 2 + take_bytes(size_t(m) * sizeof(uint8_t)) +
           take_bytes(size_t(m) * nm * sizeof(core::limb)) + take_bytes(nm * sizeof(core::limb)) * 2 + 256;
}

size_t crt_common_scratch_bytes(uint32_t m, size_t nm) noexcept {
    return take_bytes(size_t(m + 1) * nm * sizeof(core::limb)) * 2 + take_bytes((2 * nm + 2) * sizeof(core::limb)) + 256;
}

void crt_common_init(crt_common &out, const mod_ring &ring, const ntt_port &port, uint32_t m, frame &persist,
                     const exec &e) noexcept {
    const size_t nm = ring.nm;
    out.ring = &ring;
    out.m = m;
    out.primes = port.info.primes;
    out.m_r_inv = persist.take<uint64_t>(m);
    out.recip64 = persist.take<uint64_t>(m);
    out.recip_shift = persist.take<uint8_t>(m);
    out.alpha = persist.take<core::limb>(size_t(m) * nm);
    out.mu_neg = persist.take<core::limb>(nm);
    out.r_inv_mod_n = ring.mont_domain ? persist.take<core::limb>(nm) : nullptr;

    for (uint32_t r = 0; r < m; ++r) {
        const uint64_t pr = out.primes[r];
        // M_r mod p_r = prod_{j != r} p_j mod p_r
        uint64_t prod = 1;
        for (uint32_t j = 0; j < m; ++j)
            if (j != r) prod = mulmod_u64(prod, out.primes[j] % pr, pr);
        out.m_r_inv[r] = invmod_u64(prod, pr);
        const unsigned h = 64u - unsigned(__builtin_clzll(pr));
        out.recip_shift[r] = uint8_t(h - 1u);
        // Normalized 64-bit reciprocal floor(2^(64 + h - 1) / pr): use reciprocal_2by1 on pr << (64 - h) or exact u128.
        const unsigned sh = 64u - h;
        const uint64_t p_norm = pr << sh;
        // 2^(64 + h - 1) / pr = 2^127 / p_norm = floor((2^127) / p_norm).
        // Using reciprocal_2by1(p_norm) = floor((2^128 - 1)/p_norm) - 2^64 = v:
        // (2^64 + v) / 2 = floor(2^127 / p_norm) within 1; verify exact by 1 multiplication.
        const uint64_t v = core::divword::reciprocal_2by1(p_norm);
        uint64_t q = (uint64_t(1) << 63) | (v >> 1);
        // Check q * p_norm <= 2^127 < (q + 1) * p_norm:
        const u128 qp = u128(q) * p_norm;
        const u128 two127 = u128(1) << 127;
        if (qp > two127) --q;
        else if (two127 - qp >= p_norm) ++q;
        out.recip64[r] = q;
    }

    frame_scope sc(e.stack);
    auto *pref = e.stack.take<core::limb>(size_t(m + 1) * nm);
    auto *suff = e.stack.take<core::limb>(size_t(m + 1) * nm);
    auto *tmp = e.stack.take<core::limb>(2 * nm + 2);

    // pref[0] = scale = R^-1 mod N (when mont_domain) or 1 (standard domain).
    std::memset(pref, 0, nm * sizeof(core::limb));
    if (ring.mont_domain) {
        if (nm == 1) {
            out.r_inv_mod_n[0] = ring.m64.from(1);
        } else if (nm <= core::mont::max_limbs) {
            core::limb u1[core::mont::max_limbs]{};
            u1[0] = 1;
            core::mont::from(ring.mfix, out.r_inv_mod_n, u1);
        } else {
            compute_r_inv_mod_n(out.r_inv_mod_n, ring.m, nm);
        }
        std::memcpy(pref, out.r_inv_mod_n, nm * sizeof(core::limb));
    } else {
        pref[0] = 1;
    }

    for (uint32_t r = 0; r < m; ++r) {
        mul_scalar_mod_n(pref + size_t(r + 1) * nm, pref + size_t(r) * nm, out.primes[r], ring, tmp);
    }

    // suff[m] = 1
    std::memset(suff + size_t(m) * nm, 0, nm * sizeof(core::limb));
    suff[size_t(m) * nm] = 1;
    for (uint32_t r = m; r-- > 0;) {
        mul_scalar_mod_n(suff + size_t(r) * nm, suff + size_t(r + 1) * nm, out.primes[r], ring, tmp);
    }

    // alpha[r] = pref[r] * suff[r + 1] mod N = (M_r * scale) mod N
    for (uint32_t r = 0; r < m; ++r) {
        mul_mod_n_setup(out.alpha + size_t(r) * nm, pref + size_t(r) * nm, suff + size_t(r + 1) * nm, ring, tmp);
    }
    // mu_neg = (-M * scale) mod N = (-pref[m]) mod N
    ring.neg(out.mu_neg, pref + size_t(m) * nm);
}

void generic_multi_mod(const crt_common &cc, uint64_t *const *prime_bufs, const core::limb *coeffs, size_t count,
                       const exec &) noexcept {
    const size_t nm = cc.ring->nm;
    const uint32_t m = cc.m;
    for (uint32_t r = 0; r < m; ++r) {
        const uint64_t pr = cc.primes[r];
        const unsigned lz = unsigned(__builtin_clzll(pr));
        const uint64_t pn = pr << lz;
        const uint64_t inv21 = core::divword::reciprocal_2by1(pn);
        uint64_t *dst = prime_bufs[r];
        for (size_t i = 0; i < count; ++i) {
            const core::limb *c = coeffs + i * nm;
            uint64_t rem = 0;
            for (size_t t = nm; t-- > 0;) {
                const uint64_t lo = c[t];
                // (rem * 2^64 + lo) mod pr, with rem < pr:
                const uint64_t nh = (rem << lz) | (lz ? (lo >> (64 - lz)) : 0);
                const uint64_t nl = lo << lz;
                uint64_t rn = 0;
                (void)core::divword::div_2by1(rn, nh, nl, pn, inv21);
                rem = rn >> lz;
            }
            dst[i] = rem;
        }
    }
}

void generic_explicit_crt(const crt_common &cc, core::limb *out_coeffs, size_t count,
                          const uint64_t *const *prime_bufs, const exec &e) noexcept {
    const mod_ring &ring = *cc.ring;
    const size_t nm = ring.nm;
    const uint32_t m = cc.m;
    frame_scope sc(e.stack);
    auto *acc = e.stack.take<core::limb>(nm + 1);
    for (size_t i = 0; i < count; ++i) {
        std::memset(acc, 0, (nm + 1) * sizeof(core::limb));
        u128 q_acc = u128(1) << 62;   // +0.25 bias in Q0.64 (exact given 4-bit CRT slack)
        for (uint32_t r = 0; r < m; ++r) {
            const uint64_t u = prime_bufs[r][i];
            if (!u) continue;
            const uint64_t t = uint64_t((u128(u) * cc.recip64[r]) >> cc.recip_shift[r]);
            q_acc += t;
            acc[nm] += core::addmul_1(acc, cc.alpha + size_t(r) * nm, nm, u);
        }
        const uint64_t q = uint64_t(q_acc >> 64);
        if (q) acc[nm] += core::addmul_1(acc, cc.mu_neg, nm, q);
        ring.reduce_n_plus_1(out_coeffs + i * nm, acc);
    }
}

}  // namespace sbn4::poly
