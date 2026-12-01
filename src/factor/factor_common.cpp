// SPDX-License-Identifier: LGPL-3.0-or-later
#include "factor/factor_common.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/mont/mont.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include <cstring>

namespace sbn4::factor::detail {

namespace {

inline size_t take_bytes(size_t n) noexcept { return (n + 63u) & ~size_t(63u); }

inline size_t strip_limbs(const core::limb *a, size_t n) noexcept {
    while (n && a[n - 1] == 0) --n;
    return n;
}

inline uint64_t gcd64_u(uint64_t a, uint64_t b) noexcept {
    while (b) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline size_t bit_len_limbs(const core::limb *a, size_t n) noexcept {
    n = strip_limbs(a, n);
    if (n == 0) return 0;
    return (n - 1) * 64 + size_t(64 - __builtin_clzll(a[n - 1]));
}

// Binary-splitting product of 64-bit word array w[0..nw) into dst[0..nw), returning stripped limb length.
status prod_words_bsplit(const exec &e, core::limb *dst, size_t &dn, const uint64_t *w, size_t nw,
                         const plan::tuning &tu) noexcept {
    if (nw == 0) {
        dst[0] = 1;
        dn = 1;
        return ok_status();
    }
    if (nw == 1) {
        dst[0] = w[0];
        dn = w[0] ? 1 : 0;
        return ok_status();
    }
    frame_scope sc(e.stack);
    auto *cur = e.stack.take<core::limb>(nw + 4);
    auto *nxt = e.stack.take<core::limb>(nw + 4);
    auto *cur_off = e.stack.take<size_t>(nw + 1);
    auto *nxt_off = e.stack.take<size_t>(nw + 1);
    size_t cnt = nw;
    for (size_t i = 0; i < nw; ++i) {
        cur[i] = w[i];
        cur_off[i] = i;
    }
    cur_off[nw] = nw;

    while (cnt > 1) {
        size_t ncnt = 0;
        size_t out_pos = 0;
        nxt_off[0] = 0;
        for (size_t i = 0; i < cnt; i += 2) {
            const size_t a0 = cur_off[i], an = cur_off[i + 1] - a0;
            if (i + 1 < cnt) {
                const size_t b0 = cur_off[i + 1], bn = cur_off[i + 2] - b0;
                const size_t san = strip_limbs(cur + a0, an);
                const size_t sbn = strip_limbs(cur + b0, bn);
                if (san == 0 || sbn == 0) {
                    nxt[out_pos++] = 0;
                } else {
                    const size_t pn = san + sbn;
                    status st = plan::mul_fresh(e, nxt + out_pos, cur + a0, san, cur + b0, sbn, false, tu);
                    if (!st.ok()) return st;
                    out_pos += strip_limbs(nxt + out_pos, pn);
                }
            } else {
                std::memcpy(nxt + out_pos, cur + a0, an * sizeof(core::limb));
                out_pos += an;
            }
            nxt_off[++ncnt] = out_pos;
        }
        core::limb *tp = cur; cur = nxt; nxt = tp;
        size_t *to = cur_off; cur_off = nxt_off; nxt_off = to;
        cnt = ncnt;
    }
    dn = strip_limbs(cur, cur_off[1]);
    if (dn) std::memcpy(dst, cur, dn * sizeof(core::limb));
    return ok_status();
}

// Add small positive uint64_t `v` into k[0..kn) (caller guarantees k has 1 extra headroom limb).
inline void add_u64_inplace(core::limb *k, size_t &kn, uint64_t v) noexcept {
    uint64_t carry = v;
    for (size_t i = 0; i < kn && carry; ++i) {
        const core::limb s = k[i] + carry;
        carry = (s < k[i]) ? 1 : 0;
        k[i] = s;
    }
    if (carry) k[kn++] = carry;
}

// Subtract small positive uint64_t `v` from k[0..kn) (precondition: k >= v).
inline void sub_u64_inplace(core::limb *k, size_t &kn, uint64_t v) noexcept {
    uint64_t borrow = v;
    for (size_t i = 0; i < kn && borrow; ++i) {
        const core::limb prev = k[i];
        k[i] = prev - borrow;
        borrow = (prev < borrow) ? 1 : 0;
    }
    kn = strip_limbs(k, kn);
}

inline void rshift1_inplace(core::limb *k, size_t &kn) noexcept {
    core::limb carry = 0;
    for (size_t i = kn; i-- > 0;) {
        const core::limb nxt = k[i] << 63;
        k[i] = (k[i] >> 1) | carry;
        carry = nxt;
    }
    if (kn && k[kn - 1] == 0) --kn;
}

// Encode odd big integer k[0..kn) into signed w-NAF wnaf_chunk inside `persist`.
status encode_wnaf_chunk(wnaf_chunk &out, frame &persist, frame &scratch, const core::limb *k, size_t kn,
                         uint8_t w) noexcept {
    out = wnaf_chunk{};
    kn = strip_limbs(k, kn);
    if (kn == 0) return ok_status();
    const size_t bits = bit_len_limbs(k, kn);
    frame_scope sc(scratch);
    auto *tmp = scratch.take<core::limb>(kn + 2);
    std::memcpy(tmp, k, kn * sizeof(core::limb));
    tmp[kn] = 0;
    size_t tn = kn;

    auto *raw = scratch.take<int16_t>(bits + 4);
    size_t raw_len = 0;
    const uint64_t mod_mask = (uint64_t(1) << w) - 1u;
    const int64_t half = int64_t(1) << (w - 1);
    const int64_t mod_val = int64_t(1) << w;

    while (tn > 0) {
        if (tmp[0] & 1u) {
            int64_t d = int64_t(tmp[0] & mod_mask);
            if (d >= half) {
                d -= mod_val;
                add_u64_inplace(tmp, tn, uint64_t(-d));
            } else {
                sub_u64_inplace(tmp, tn, uint64_t(d));
            }
            raw[raw_len++] = int16_t(d);
        } else {
            raw[raw_len++] = 0;
        }
        rshift1_inplace(tmp, tn);
    }

    while (raw_len > 0 && raw[raw_len - 1] == 0) --raw_len;
    if (raw_len == 0) return ok_status();
    SBN4_INVARIANT(raw[raw_len - 1] > 0 && (raw[raw_len - 1] & 1), "encode_wnaf: positive odd top digit");

    // Count non-zero digits below MSB.
    size_t nz = 0;
    for (size_t i = 0; i + 1 < raw_len; ++i) {
        if (raw[i] != 0) ++nz;
    }

    out.top_digit = uint16_t(raw[raw_len - 1]);
    out.nsteps = nz;
    out.steps = nz ? persist.take<wnaf_step>(nz) : nullptr;
    size_t prev_idx = raw_len - 1;
    size_t pos = 0;
    for (size_t i = raw_len - 1; i-- > 0;) {
        if (raw[i] != 0) {
            const size_t dist = prev_idx - i;
            SBN4_INVARIANT(dist >= 1 && dist <= 65535, "encode_wnaf: skip fits uint16_t");
            out.steps[pos++] = wnaf_step{uint16_t(dist), raw[i]};
            prev_idx = i;
        }
    }
    out.trailing_dbls = uint32_t(prev_idx);
    return ok_status();
}

}  // namespace

status for_each_prime_power_chunk(const exec &e, uint64_t B1, size_t chunk_bits,
                                  status (*on_chunk)(void *user, const core::limb *k, size_t kn) noexcept, void *user,
                                  const plan::tuning &tu) noexcept {
    if (B1 < 3) return ok_status();
    const size_t target_words = sbn4::algo::max(size_t(1), (chunk_bits + 63) >> 6);
    frame_scope sc(e.stack);
    auto *words = e.stack.take<uint64_t>(target_words + 16);
    auto *prod = e.stack.take<core::limb>(target_words + 20);
    size_t nw = 0;
    uint64_t cur_w = 1;

    auto flush_chunk = [&]() noexcept -> status {
        if (cur_w > 1) {
            words[nw++] = cur_w;
            cur_w = 1;
        }
        if (nw == 0) return ok_status();
        size_t pn = 0;
        status st = prod_words_bsplit(e, prod, pn, words, nw, tu);
        nw = 0;
        if (!st.ok()) return st;
        if (pn == 0) return ok_status();
        return on_chunk(user, prod, pn);
    };

    // Segmented sieve over [3, B1 + 1) in 131072-wide windows (zero heap, tiny L2-resident buffer!).
    constexpr uint64_t seg_span = 131072;
    const size_t max_seg_primes = size_t(nt::prime_count_upper(seg_span) + 64);
    auto *pbuf = e.stack.take<uint64_t>(max_seg_primes);

    for (uint64_t lo = 3; lo <= B1; lo += seg_span) {
        const uint64_t hi = (B1 + 1 - lo < seg_span) ? (B1 + 1) : (lo + seg_span);
        nt::prime_sieve_plan sp{};
        nt::prime_limits pl{0, 1};
        status st = nt::prime_sieve_query(lo, hi, pl, sp);
        if (!st.ok()) return st;
        if (e.stack.room(64) < sp.frame_bytes)
            return status{code::insufficient, subject::memory_bytes, 0, sp.frame_bytes, e.stack.room(64)};
        const uint64_t cnt = nt::prime_sieve_generate(sp, exec{e.stack, {}}, pbuf, max_seg_primes);
        SBN4_INVARIANT(cnt <= max_seg_primes, "prime_power_chunk: sieve cap");

        for (uint64_t idx = 0; idx < cnt; ++idx) {
            const uint64_t p = pbuf[idx];
            if (p < 3) continue;
            uint64_t pp = p;
            while (pp <= B1 / p) pp *= p;
            if (cur_w <= (~uint64_t(0)) / pp) {
                cur_w *= pp;
            } else {
                words[nw++] = cur_w;
                cur_w = pp;
                if (nw >= target_words) {
                    st = flush_chunk();
                    if (!st.ok()) return st;
                }
            }
        }
    }
    return flush_chunk();
}

void stage1_wnaf_bytes(uint64_t B1, uint8_t w, size_t &persist_bytes, size_t &scratch_bytes) noexcept {
    // Total bits of lcm(1..B1) ~ 1.443 * B1; w-NAF density <= 1/(w+1) + margin.
    const size_t est_bits = size_t((double(B1) * 1.50) + 256.0);
    const size_t est_steps = est_bits / (size_t(w) + 1) + (est_bits / 16384 + 4) * 32 + 256;
    const size_t est_chunks = est_bits / 8192 + 16;
    persist_bytes = take_bytes(est_chunks * sizeof(wnaf_chunk)) + take_bytes(est_steps * sizeof(wnaf_step)) + 4096;
    // Temporary scratch: prime sieve segment + word prod + raw w-NAF int16 array for 32K-bit chunk.
    nt::prime_sieve_plan sp{};
    nt::prime_limits pl{0, 1};
    const uint64_t hi = B1 + 1 > 131072 ? (B1 + 1) : 131072;
    const uint64_t lo = hi > 131072 ? (hi - 131072) : 3;
    (void)nt::prime_sieve_query(lo, hi, pl, sp);
    scratch_bytes = size_t(sp.frame_bytes) + (512u << 10);
}

status stage1_wnaf_build(stage1_wnaf_schedule &sched, frame &persist, const exec &e, uint64_t B1, uint8_t w,
                         size_t chunk_bits, const plan::tuning &tu) noexcept {
    sched = stage1_wnaf_schedule{};
    sched.w = choose_wnaf_w(B1, w);
    uint32_t e2 = 0;
    for (uint64_t pw = 2; pw <= B1; pw <<= 1) {
        ++e2;
        if (pw > B1 / 2) break;
    }
    sched.e2 = e2;
    if (B1 < 3) return ok_status();

    const size_t est_bits = size_t((double(B1) * 1.50) + 256.0);
    const size_t max_chunks = est_bits / sbn4::algo::max(size_t(512), chunk_bits / 2) + 16;
    if (persist.room(64) < take_bytes(max_chunks * sizeof(wnaf_chunk)))
        return status{code::insufficient, subject::memory_bytes, 0, take_bytes(max_chunks * sizeof(wnaf_chunk)),
                      persist.room(64)};
    sched.chunks = persist.take<wnaf_chunk>(max_chunks);

    struct build_ctx {
        stage1_wnaf_schedule *sched;
        frame *persist;
        frame *scratch;
        size_t max_chunks;
    } bctx{&sched, &persist, &e.stack, max_chunks};

    auto cb = [](void *user, const core::limb *k, size_t kn) noexcept -> status {
        auto &bc = *static_cast<build_ctx *>(user);
        SBN4_INVARIANT(bc.sched->nchunks < bc.max_chunks, "stage1_wnaf_build: chunk cap");
        wnaf_chunk ch{};
        status st = encode_wnaf_chunk(ch, *bc.persist, *bc.scratch, k, kn, bc.sched->w);
        if (!st.ok()) return st;
        if (ch.top_digit) {
            bc.sched->chunks[bc.sched->nchunks++] = ch;
            bc.sched->total_steps += ch.nsteps;
            bc.sched->total_bits += bit_len_limbs(k, kn);
        }
        return ok_status();
    };

    return for_each_prime_power_chunk(e, B1, chunk_bits, cb, &bctx, tu);
}

stage2_wheel_spec choose_stage2_wheel(uint64_t B1, uint64_t B2, size_t nm, stage2_policy policy,
                                      bool has_simd8_bsgs) noexcept {
    stage2_wheel_spec ws{};
    if (B2 <= B1 || policy == stage2_policy::none) {
        ws.j_lo = 1;
        ws.j_hi = 0;
        return ws;
    }
    const uint64_t span = B2 - B1;

    bool use_poly = false;
    if (policy == stage2_policy::poly) use_poly = true;
    else if (policy == stage2_policy::bsgs) use_poly = false;
    else {
        // Zen 5 measured crossover between 8-lane SIMD affine BSGS (mont8_stage2_bsgs) and src/poly/ multipoint eval:
        // ~10M span at <=256b (nm<=4), ~8M at 512b (nm<=8), ~6M at 1024b (nm>8); ~200K without SIMD8 BSGS.
        const uint64_t poly_thresh =
            has_simd8_bsgs ? (nm <= 4 ? 10000000ULL : (nm <= 8 ? 8000000ULL : 6000000ULL)) : 200000ULL;
        use_poly = (span > poly_thresh);
    }
    ws.use_poly = use_poly;

    struct wheel_opt {
        uint64_t D;
        size_t d_F;
    };
    static constexpr wheel_opt k_wheels[] = {
        {6, 1},         {30, 4},        {60, 8},        {210, 24},      {420, 48},
        {840, 96},      {2310, 240},    {4620, 480},    {9240, 960},    {30030, 2880},
        {60060, 5760},  {120120, 11520},{240240, 23040},
    };

    size_t pick = 3;   // default D=210
    if (!use_poly) {
        pick = (span <= 120000) ? 3 : 6;   // D=210 or D=2310
    } else {
        // Balance d_F against giant-step count so Stage 2B runs ~1..3 polynomial blocks (measured Zen 5 optimum).
        if (span <= 30000) pick = 3;              // D=210    (d_F=24)
        else if (span <= 120000) pick = 4;        // D=420    (d_F=48)
        else if (span <= 450000) pick = 5;        // D=840    (d_F=96)
        else if (span <= 1800000) pick = 6;       // D=2310   (d_F=240)
        else if (span <= 4500000) pick = 7;       // D=4620   (d_F=480)
        else if (span <= 30000000) pick = 8;      // D=9240   (d_F=960)
        else if (span <= 180000000) pick = 9;     // D=30030  (d_F=2880)
        else if (span <= 650000000ULL) pick = 10; // D=60060  (d_F=5760)
        else if (span <= 2500000000ULL) pick = 11;// D=120120 (d_F=11520)
        else pick = 12;                           // D=240240 (d_F=23040)
    }
    // Guarantee j_lo >= 1 (D / 2 <= B1 + 1) so giant step j = 0 (point at infinity) never occurs!
    while (pick > 0 && k_wheels[pick].D / 2 > B1 + 1) --pick;

    ws.D = k_wheels[pick].D;
    ws.d_F = k_wheels[pick].d_F;
    const uint64_t half_d = ws.D / 2;
    ws.j_lo = (B1 + 1 > half_d - 1) ? ((B1 + 1 - (half_d - 1) + ws.D - 1) / ws.D) : 1;
    if (ws.j_lo == 0) ws.j_lo = 1;
    ws.j_hi = (B2 + half_d - 1) / ws.D;
    if (ws.j_hi < ws.j_lo) ws.j_hi = ws.j_lo;
    return ws;
}

size_t fill_wheel_babies(uint64_t D, uint32_t *out, size_t cap) noexcept {
    size_t n = 0;
    const uint64_t half = D / 2;
    for (uint64_t i = 1; i < half; ++i) {
        if (gcd64_u(i, D) == 1) {
            if (n < cap) out[n] = uint32_t(i);
            ++n;
        }
    }
    return n;
}

status check_gcd_factor(const exec &e, const core::limb *a, size_t na, const core::limb *n, size_t nm,
                        core::limb *factor_out, size_t &factor_limbs, bool &found, bool &all_n,
                        const plan::tuning &tu) noexcept {
    found = false;
    all_n = false;
    factor_limbs = 0;
    const size_t sn = strip_limbs(n, nm);
    const size_t sa = strip_limbs(a, na);
    if (sa == 0) {
        all_n = true;
        return ok_status();
    }
    frame_scope sc(e.stack);
    auto *g = e.stack.take<core::limb>(sbn4::algo::max(sn, sa));
    size_t gn = 0;
    status st = plan::gcd_one(e, g, gn, a, sa, n, sn, tu);
    if (!st.ok()) return st;
    gn = strip_limbs(g, gn);
    if (gn == 0 || (gn == 1 && g[0] == 1)) return ok_status();
    if (gn == sn && std::memcmp(g, n, sn * sizeof(core::limb)) == 0) {
        all_n = true;
        return ok_status();
    }
    std::memcpy(factor_out, g, gn * sizeof(core::limb));
    factor_limbs = gn;
    found = true;
    return ok_status();
}

namespace {

status accum_vals_impl(const poly::poly_mod_ctx &ctx, const exec &e, core::limb *acc, const core::limb *vals,
                       size_t count, core::limb *factor_out, size_t &factor_limbs, bool &found, bool *had_zero_out,
                       const plan::tuning &tu) noexcept {
    found = false;
    factor_limbs = 0;
    if (had_zero_out) *had_zero_out = false;
    const size_t nm = ctx.ring.nm;
    const core::limb *n = ctx.ring.m;
    const bool fast_small = (nm == 1 || (ctx.ring.odd && nm <= core::mont::max_limbs));

    frame_scope sc(e.stack);
    auto *prev = e.stack.take<core::limb>(nm);
    auto *next = e.stack.take<core::limb>(nm);

    auto mul_one = [&](core::limb *dst, const core::limb *a, const core::limb *b) noexcept -> status {
        if (fast_small) {
            ctx.ring.mul_small(dst, a, b);
            return ok_status();
        }
        return poly::poly_mul(ctx, e, dst, a, 1, b, 1, tu);
    };

    auto is_zero_nm = [&](const core::limb *x) noexcept -> bool {
        for (size_t k = 0; k < nm; ++k)
            if (x[k] != 0) return false;
        return true;
    };

    constexpr size_t chunk = 64;
    for (size_t base = 0; base < count; base += chunk) {
        const size_t cnt = sbn4::algo::min(chunk, count - base);
        std::memcpy(prev, acc, nm * sizeof(core::limb));
        for (size_t j = 0; j < cnt; ++j) {
            status st = mul_one(next, acc, vals + (base + j) * nm);
            if (!st.ok()) return st;
            std::memcpy(acc, next, nm * sizeof(core::limb));
        }
        if (is_zero_nm(acc)) {
            // Exact factor-collision backtracking: replay the 64-element chunk from `prev` (guaranteed != 0 mod N!).
            std::memcpy(acc, prev, nm * sizeof(core::limb));
            for (size_t j = 0; j < cnt; ++j) {
                const core::limb *vj = vals + (base + j) * nm;
                if (is_zero_nm(vj)) {
                    if (had_zero_out) *had_zero_out = true;
                    continue;
                }
                status st = mul_one(next, acc, vj);
                if (!st.ok()) return st;
                if (is_zero_nm(next)) {
                    bool all_n = false;
                    st = check_gcd_factor(e, acc, nm, n, nm, factor_out, factor_limbs, found, all_n, tu);
                    if (!st.ok() || found) return st;
                    st = check_gcd_factor(e, vj, nm, n, nm, factor_out, factor_limbs, found, all_n, tu);
                    if (!st.ok() || found) return st;
                    continue;
                }
                std::memcpy(acc, next, nm * sizeof(core::limb));
            }
        }
    }
    return ok_status();
}

// Level-2 factor fallback: when a single polynomial evaluation P(x_k) = prod_m (x_k - y_m) vanishes mod N
// (because two distinct prime factors hit the SAME x_k with DIFFERENT y_m!), expand (x_k - y_m) individually!
status expand_zero_evals(const poly::poly_mod_ctx &ctx, const exec &e, const core::limb *vals,
                         const core::limb *eval_pts, size_t n_eval, const core::limb *other_roots, size_t n_other,
                         core::limb *factor_out, size_t &factor_limbs, bool &found,
                         const plan::tuning &tu) noexcept {
    found = false;
    factor_limbs = 0;
    const size_t nm = ctx.ring.nm;
    frame_scope sc(e.stack);
    auto *diffs = e.stack.take<core::limb>(n_other * nm);
    auto *sub_acc = e.stack.take<core::limb>(nm);

    for (size_t k = 0; k < n_eval; ++k) {
        bool z = true;
        for (size_t w = 0; w < nm; ++w)
            if (vals[k * nm + w] != 0) { z = false; break; }
        if (!z) continue;

        const core::limb *xk = eval_pts + k * nm;
        for (size_t m = 0; m < n_other; ++m)
            ctx.ring.sub(diffs + m * nm, xk, other_roots + m * nm);
        std::memcpy(sub_acc, ctx.one_domain, nm * sizeof(core::limb));
        status st = accum_vals_impl(ctx, e, sub_acc, diffs, n_other, factor_out, factor_limbs, found, nullptr, tu);
        if (!st.ok() || found) return st;
        bool all_n = false;
        st = check_gcd_factor(e, sub_acc, nm, ctx.ring.m, nm, factor_out, factor_limbs, found, all_n, tu);
        if (!st.ok() || found) return st;
    }
    return ok_status();
}

}  // namespace

status accum_vals_with_backtrack(const poly::poly_mod_ctx &ctx, const exec &e, core::limb *acc,
                                 const core::limb *vals, size_t count, core::limb *factor_out, size_t &factor_limbs,
                                 bool &found, const plan::tuning &tu) noexcept {
    return accum_vals_impl(ctx, e, acc, vals, count, factor_out, factor_limbs, found, nullptr, tu);
}

status stage2_poly_bytes(size_t nm, size_t d_F, size_t &total_bytes, const plan::tuning &tu) noexcept {
    const size_t max_len = sbn4::algo::max(size_t(64), d_F * 2 + 16);
    size_t ctx_p = 0, ctx_s = 0;
    status st = poly::poly_ctx_bytes(nm, max_len, ctx_p, ctx_s);
    if (!st.ok()) return st;
    // Upper bound for subproduct tree + poly_product_roots + poly_eval_multipoint_tree + giant/vals buffers.
    size_t levels = 1;
    for (size_t x = d_F; x > 1; x = (x + 1) >> 1) ++levels;
    const size_t tree_p = take_bytes((levels * d_F + 2 * d_F + 64) * nm * sizeof(core::limb)) +
                          take_bytes((4 * d_F + 64) * sizeof(size_t)) + 4096;
    // Conservative scratch estimate matching CRT-NTT / KS working buffers at length 2 * d_F.
    const size_t work_pow2 = [&]() noexcept {
        size_t k = 64;
        while (k < 2 * d_F + 2) k <<= 1;
        return k;
    }();
    const size_t est_m = (nm * 64 * 2 + 64) / 47 + 4;
    const size_t crt_work = take_bytes(est_m * (work_pow2 + 16) * sizeof(uint64_t)) * 6 +
                            take_bytes((8 * d_F + 64) * nm * sizeof(core::limb)) + 65536;
    // Also account for KS fallback when nm > 23 (> 1520 bits).
    size_t ks_work = 0;
    if (nm > 23) {
        const size_t w_limbs = (d_F + 1) * (nm + 2);
        plan::mul_plan mp{};
        plan::mul_limits ml{0, 1};
        (void)plan::mul_query(w_limbs, w_limbs, false, ml, mp, tu);
        ks_work = size_t(mp.frame_bytes) + take_bytes(w_limbs * 8 * sizeof(core::limb)) + 65536;
    }
    total_bytes = ctx_p + sbn4::algo::max(ctx_s, tree_p + sbn4::algo::max(crt_work, ks_work)) +
                  take_bytes((4 * d_F + 16) * nm * sizeof(core::limb)) + 65536;
    return ok_status();
}

status stage2_poly_run(const poly::poly_mod_ctx &ctx, const exec &e, const core::limb *baby_roots, size_t d_F,
                       uint64_t j_lo, uint64_t j_hi, giant_block_fn gen_fn, void *gen_user, core::limb *factor_out,
                       size_t &factor_limbs, bool &found, const plan::tuning &tu) noexcept {
    found = false;
    factor_limbs = 0;
    if (d_F == 0 || j_hi < j_lo) return ok_status();

    const size_t nm = ctx.ring.nm;
    const uint64_t total_giants = j_hi - j_lo + 1;
    frame_scope sc(e.stack);

    auto *acc = e.stack.take<core::limb>(nm);
    std::memcpy(acc, ctx.one_domain, nm * sizeof(core::limb));

    // Resultant duality fast path when total_giants < d_F (single giant block):
    // Build the smaller product tree T_G on `total_giants` giant roots, build F via poly_product_roots(d_F),
    // and evaluate F on T_G (prod_j F(g_j) == +/- prod_i G(b_i)), saving up to a full power-of-2 NTT level!
    if (total_giants < d_F) {
        const size_t ng = size_t(total_giants);
        auto *g_roots = e.stack.take<core::limb>(ng * nm);
        status st = gen_fn(gen_user, g_roots, j_lo, ng, factor_out, factor_limbs, found);
        if (!st.ok() || found) return st;

        const size_t tree_p = poly::poly_tree_persist_bytes(ctx, ng);
        if (e.stack.room(64) < tree_p)
            return status{code::insufficient, subject::memory_bytes, 0, tree_p, e.stack.room(64)};
        void *tree_mem = e.stack.take(tree_p, 64);
        frame tree_fr(tree_mem, tree_p);
        poly::poly_product_tree tree_G{};
        st = poly::poly_product_tree_build(ctx, tree_fr, e, tree_G, g_roots, ng, tu);
        if (!st.ok()) return st;

        auto *F_poly = e.stack.take<core::limb>((d_F + 1) * nm);
        auto *vals = e.stack.take<core::limb>(ng * nm);
        st = poly::poly_product_roots(ctx, e, F_poly, baby_roots, d_F, tu);
        if (!st.ok()) return st;

        st = poly::poly_eval_multipoint_tree(ctx, e, vals, F_poly, d_F + 1, tree_G, tu);
        if (!st.ok()) return st;

        bool had_zero = false;
        st = accum_vals_impl(ctx, e, acc, vals, ng, factor_out, factor_limbs, found, &had_zero, tu);
        if (!st.ok() || found) return st;
        if (had_zero) {
            st = expand_zero_evals(ctx, e, vals, g_roots, ng, baby_roots, d_F, factor_out, factor_limbs, found, tu);
            if (!st.ok() || found) return st;
        }

        bool all_n = false;
        return check_gcd_factor(e, acc, nm, ctx.ring.m, nm, factor_out, factor_limbs, found, all_n, tu);
    }

    // 1. Build reusable baby-step subproduct tree T_F once!
    const size_t tree_p = poly::poly_tree_persist_bytes(ctx, d_F);
    if (e.stack.room(64) < tree_p)
        return status{code::insufficient, subject::memory_bytes, 0, tree_p, e.stack.room(64)};
    void *tree_mem = e.stack.take(tree_p, 64);
    frame tree_fr(tree_mem, tree_p);
    poly::poly_product_tree tree_F{};
    status st = poly::poly_product_tree_build(ctx, tree_fr, e, tree_F, baby_roots, d_F, tu);
    if (!st.ok()) return st;

    auto *g_roots = e.stack.take<core::limb>(d_F * nm);
    auto *G_poly = e.stack.take<core::limb>((d_F + 1) * nm);
    auto *vals = e.stack.take<core::limb>(d_F * nm);

    // 2. Process giant steps [j_lo .. j_hi] in blocks of size d_F using resultant duality:
    //    prod_{j} F(g_j) = +/- prod_{i} G_k(f_i), reusing T_F + T_F.inv_root across ALL blocks!
    for (uint64_t j = j_lo; j <= j_hi;) {
        const uint64_t rem = j_hi - j + 1;
        const size_t blk = size_t(rem < d_F ? rem : d_F);

        st = gen_fn(gen_user, g_roots, j, blk, factor_out, factor_limbs, found);
        if (!st.ok() || found) return st;

        st = poly::poly_product_roots(ctx, e, G_poly, g_roots, blk, tu);
        if (!st.ok()) return st;

        st = poly::poly_eval_multipoint_tree(ctx, e, vals, G_poly, blk + 1, tree_F, tu);
        if (!st.ok()) return st;

        bool had_zero = false;
        st = accum_vals_impl(ctx, e, acc, vals, d_F, factor_out, factor_limbs, found, &had_zero, tu);
        if (!st.ok() || found) return st;
        if (had_zero) {
            st = expand_zero_evals(ctx, e, vals, baby_roots, d_F, g_roots, blk, factor_out, factor_limbs, found, tu);
            if (!st.ok() || found) return st;
        }

        j += blk;
    }

    // 3. Final GCD check (acc is guaranteed in [1, N - 1], so gcd(acc, N) < N!).
    bool all_n = false;
    return check_gcd_factor(e, acc, nm, ctx.ring.m, nm, factor_out, factor_limbs, found, all_n, tu);
}

}  // namespace sbn4::factor::detail
