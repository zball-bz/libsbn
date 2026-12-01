// SPDX-License-Identifier: LGPL-3.0-or-later
// Bernstein (2004) Product-Tree / Remainder-Tree Batch Smoothness Detector.
// Uses plan::mul_call (NTT48/PQ16/u52) and plan::fdiv_residue. Zero heap, zero TLS (contract 01).
#include "factor/gnfs/batch_smooth.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/div.hpp"
#include "plan/mul.hpp"
#include <cmath>
#include <cstring>

namespace sbn4::factor::gnfs {

namespace {

using nt::u128;

inline size_t est_prime_prod_limbs(uint32_t p_lo, uint32_t p_hi) noexcept {
    if (p_hi < 2u || p_hi < p_lo) return 1u;
    // Chebyshev theta(x) ~ x (upper bound <= 1.05 * x); bits <= 1.05 * (p_hi - p_lo + 16) / ln(2)
    const double span = double(p_hi) - (p_lo > 2u ? double(p_lo) * 0.90 : 0.0) + 64.0;
    const double bits = (span > 64.0 ? span : 64.0) * 1.55;
    return size_t(bits / 64.0) + 16u;
}

inline int cmp_limbs(const core::limb *a, size_t an, const core::limb *b, size_t bn) noexcept {
    while (an > 0 && a[an - 1] == 0) --an;
    while (bn > 0 && b[bn - 1] == 0) --bn;
    if (an != bn) return an < bn ? -1 : 1;
    for (size_t i = an; i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

// Fast 2-limb CIOS Montgomery squarer for odd m < 2^126.
struct mont128_sq {
    uint64_t m0, m1;
    uint64_t inv;
    u128 m;

    explicit mont128_sq(u128 mod) noexcept : m0(uint64_t(mod)), m1(uint64_t(mod >> 64)), inv(nt::binvert(m0)), m(mod) {}

    [[gnu::always_inline]] u128 mul(u128 a, u128 b) const noexcept {
        const uint64_t a0 = uint64_t(a), a1 = uint64_t(a >> 64);
        const uint64_t b0 = uint64_t(b), b1 = uint64_t(b >> 64);

        u128 p0 = u128(a0) * b0;
        uint64_t t0 = uint64_t(p0);
        u128 p1 = u128(a1) * b0 + (p0 >> 64);
        uint64_t t1 = uint64_t(p1);
        uint64_t t2 = uint64_t(p1 >> 64);

        uint64_t q = uint64_t(-t0 * inv);
        u128 r0 = u128(q) * m0 + t0;
        u128 r1 = u128(q) * m1 + t1 + (r0 >> 64);
        t0 = uint64_t(r1);
        u128 c = u128(t2) + (r1 >> 64);
        t1 = uint64_t(c);
        t2 = uint64_t(c >> 64);

        p0 = u128(a0) * b1 + t0;
        t0 = uint64_t(p0);
        p1 = u128(a1) * b1 + t1 + (p0 >> 64);
        t1 = uint64_t(p1);
        u128 p2 = u128(t2) + (p1 >> 64);
        t2 = uint64_t(p2);
        uint64_t t3 = uint64_t(p2 >> 64);

        q = uint64_t(-t0 * inv);
        r0 = u128(q) * m0 + t0;
        r1 = u128(q) * m1 + t1 + (r0 >> 64);
        const uint64_t out0 = uint64_t(r1);
        c = u128(t2) + (r1 >> 64);
        const uint64_t out1 = uint64_t(c);
        const uint64_t ovf = t3 + uint64_t(c >> 64);

        u128 res = (u128(out1) << 64) | out0;
        if (ovf || res >= m) res -= m;
        return res;
    }
};

// Exact fallback modular squaring for full 128-bit odd modulus >= 2^126.
u128 sqrmod_u128_full(u128 a, u128 m) noexcept {
    u128 res = 0;
    u128 add = a % m;
    u128 b = add;
    while (b > 0) {
        if (uint64_t(b) & 1ull) {
            const u128 d = m - add;
            res = (res >= d) ? (res - d) : (res + add);
        }
        const u128 d = m - add;
        add = (add >= d) ? (add - d) : (add + add);
        b >>= 1;
    }
    return res;
}

// Compute exact smooth part `gcd(z^(2^e_sq) mod m, m)` for odd m >= 3 and z = P mod m < m.
u128 extract_smooth_from_rem(u128 z, u128 m, uint32_t e_sq) noexcept {
    if (m <= 1u) return 1u;
    if (z == 0u) return m;
    if ((m >> 64) == 0u) {
        uint64_t z64 = uint64_t(z);
        const uint64_t m64 = uint64_t(m);
        for (uint32_t s = 0; s < e_sq && z64 != 0u; ++s) {
            z64 = uint64_t((u128(z64) * z64) % m64);
        }
        return z64 == 0u ? m : nt::gcd(u128(z64), m);
    }
    if ((m >> 126) == 0u) {
        // Since gcd(2^128, m) == 1, repeated Montgomery REDC squaring preserves gcd(z^(2^k), m) identically!
        const mont128_sq M(m);
        for (uint32_t s = 0; s < e_sq && z != 0u; ++s) z = M.mul(z, z);
        return z == 0u ? m : nt::gcd(z, m);
    }
    for (uint32_t s = 0; s < e_sq && z != 0u; ++s) z = sqrmod_u128_full(z, m);
    return z == 0u ? m : nt::gcd(z, m);
}

// Compute remainder `a mod b` into `r_out[0..bn)` and return normalized length `rn`.
// `r_out` must not overlap `a` or `b`. Uses `e_work.stack` as temporary scratch.
status limbs_mod(const exec &e_work, const core::limb *a, size_t an, const core::limb *b, size_t bn, core::limb *r_out,
                 size_t &rn_out, const plan::tuning &tu) noexcept {
    while (an > 0 && a[an - 1] == 0) --an;
    while (bn > 0 && b[bn - 1] == 0) --bn;
    SBN4_INVARIANT(bn > 0, "batch_smooth: zero divisor");
    if (an == 0) {
        rn_out = 0;
        return ok_status();
    }
    if (an < bn || (an == bn && cmp_limbs(a, an, b, bn) < 0)) {
        std::memcpy(r_out, a, an * sizeof(core::limb));
        rn_out = an;
        return ok_status();
    }
    if (bn == 1u) {
        const uint64_t d = b[0];
        u128 rem = 0;
        for (size_t i = an; i-- > 0;) rem = ((rem << 64) | a[i]) % d;
        const uint64_t r0 = uint64_t(rem);
        if (r0 == 0) {
            rn_out = 0;
        } else {
            r_out[0] = r0;
            rn_out = 1u;
        }
        return ok_status();
    }
    frame_scope sc(e_work.stack);
    const size_t qn = an - bn + 1u;
    core::limb *q = e_work.stack.take<core::limb>(qn);
    const status st = plan::fdiv_residue(e_work, q, r_out, a, an, b, bn, plan::residue_want::remainder, tu);
    if (!st.ok()) return st;
    size_t rn = bn;
    while (rn > 0 && r_out[rn - 1] == 0) --rn;
    rn_out = rn;
    return ok_status();
}

}  // namespace

void batch_smooth_build_bytes(uint32_t p_lo, uint32_t p_hi, size_t &persist_bytes, size_t &scratch_bytes) noexcept {
    const size_t pl = est_prime_prod_limbs(p_lo, p_hi);
    const size_t est_primes = (p_hi >= 16u) ? size_t(double(p_hi) / std::log(double(p_hi)) * 1.25 + 64.0) : 32u;
    persist_bytes = pl * sizeof(core::limb) + 256u;
    // Scratch: primes (uint64_t) + packed groups + 2 ping-pong tree buffers + mul_call scratch (~12 * pl limbs)
    scratch_bytes = est_primes * sizeof(uint64_t) + est_primes * sizeof(size_t) * 2u + pl * 20u * sizeof(core::limb) +
                    (2u << 20);
}

status batch_smooth_build(const exec &e, uint32_t p_lo, uint32_t p_hi, frame &persist, frame &scratch,
                          batch_smooth_ctx &out, const plan::tuning &tu) noexcept {
    out = {};
    out.p_lo = p_lo < 2u ? 2u : p_lo;
    out.p_hi = p_hi;
    if (p_hi < out.p_lo) return ok_status();

    size_t need_p = 0, need_s = 0;
    batch_smooth_build_bytes(out.p_lo, out.p_hi, need_p, need_s);
    if (persist.room() < need_p) return status{code::insufficient, subject::memory_bytes, 0, need_p, persist.room()};
    if (scratch.room() < need_s) return status{code::insufficient, subject::memory_bytes, 0, need_s, scratch.room()};

    frame_scope sc(scratch);

    // 1. Generate all primes in [p_lo, p_hi] via nt::prime_sieve
    nt::prime_sieve_plan sp{};
    nt::prime_limits plims{};
    plims.threads = 1;
    const status qs = nt::prime_sieve_query(out.p_lo, uint64_t(p_hi) + 1ull, plims, sp);
    if (!qs.ok()) return qs;
    const uint64_t pi_max = nt::prime_count_upper(p_hi > 16u ? p_hi : 16u) + 64u;
    if (scratch.room() < size_t(pi_max) * sizeof(uint64_t) + size_t(sp.frame_bytes) + 65536u)
        return status{code::insufficient, subject::memory_bytes, 0,
                      size_t(pi_max) * sizeof(uint64_t) + size_t(sp.frame_bytes) + 65536u, scratch.room()};

    uint64_t *primes = scratch.take<uint64_t>(size_t(pi_max));
    const exec sieve_exec{scratch, {}};
    const uint64_t np_all = nt::prime_sieve_generate(sp, sieve_exec, primes, pi_max);
    if (np_all == 0) return ok_status();
    out.num_primes = uint32_t(np_all);

    // 2. Pack primes in [p_lo, p_hi] into 64-bit word groups so the product tree is 3-4x shallower!
    const size_t max_grp = size_t(np_all) + 1u;
    core::limb *buf_a = scratch.take<core::limb>(est_prime_prod_limbs(out.p_lo, out.p_hi) + max_grp);
    core::limb *buf_b = scratch.take<core::limb>(est_prime_prod_limbs(out.p_lo, out.p_hi) + max_grp);
    size_t *off_a = scratch.take<size_t>(max_grp + 1u);
    size_t *off_b = scratch.take<size_t>(max_grp + 1u);

    size_t n_nodes = 0;
    uint64_t acc = 1u;
    for (uint64_t i = 0; i < np_all; ++i) {
        const uint64_t p = primes[i];
        if (acc > UINT64_MAX / p) {
            off_a[n_nodes] = n_nodes;
            buf_a[n_nodes] = acc;
            ++n_nodes;
            acc = p;
        } else {
            acc *= p;
        }
    }
    if (acc > 1u || n_nodes == 0) {
        off_a[n_nodes] = n_nodes;
        buf_a[n_nodes] = acc;
        ++n_nodes;
    }
    off_a[n_nodes] = n_nodes;

    // 3. Balanced binary product tree via plan::mul_call (NTT48 / PQ16 / u52)
    exec e_work{scratch, e.team};
    core::limb *src_w = buf_a, *dst_w = buf_b;
    size_t *src_o = off_a, *dst_o = off_b;

    while (n_nodes > 1u) {
        size_t next_nodes = 0;
        size_t dst_pos = 0;
        for (size_t i = 0; i < n_nodes; i += 2u) {
            dst_o[next_nodes] = dst_pos;
            const core::limb *a = src_w + src_o[i];
            const size_t an = src_o[i + 1u] - src_o[i];
            if (i + 1u >= n_nodes) {
                std::memcpy(dst_w + dst_pos, a, an * sizeof(core::limb));
                dst_pos += an;
            } else {
                const core::limb *b = src_w + src_o[i + 1u];
                const size_t bn = src_o[i + 2u] - src_o[i + 1u];
                const status st = plan::mul_call(e_work, dst_w + dst_pos, a, an, b, bn, tu);
                if (!st.ok()) return st;
                size_t rn = an + bn;
                while (rn > 1u && dst_w[dst_pos + rn - 1u] == 0) --rn;
                dst_pos += rn;
            }
            ++next_nodes;
        }
        dst_o[next_nodes] = dst_pos;
        algo::swap(src_w, dst_w);
        algo::swap(src_o, dst_o);
        n_nodes = next_nodes;
    }

    size_t pn = src_o[1u] - src_o[0u];
    while (pn > 0 && src_w[pn - 1u] == 0) --pn;
    out.P_limbs = persist.take<core::limb>(pn);
    std::memcpy(out.P_limbs, src_w, pn * sizeof(core::limb));
    out.P_n = pn;
    return ok_status();
}

size_t batch_smooth_extract_bytes(const batch_smooth_ctx &ctx, size_t count) noexcept {
    if (count == 0 || ctx.P_n == 0) return 4096u;
    size_t lvls = 1u;
    for (size_t t = count; t > 1u; t = (t + 1u) >> 1) ++lvls;
    const size_t tree_limbs = count * 2u * (lvls + 1u) + 128u;
    const size_t rem_limbs = algo::max<size_t>(count * 2u, ctx.P_n) + 128u;
    // Tree + 2 remainder buffers + offsets + fdiv_residue / mul_call work (~12 * max(P_n, 2*count))
    return (tree_limbs + rem_limbs * 2u) * sizeof(core::limb) + count * (lvls + 4u) * sizeof(size_t) +
           count * 3u * sizeof(u128) + algo::max<size_t>(ctx.P_n, count * 2u) * 14u * sizeof(core::limb) + (1u << 20);
}

status batch_smooth_extract(const exec &e, const batch_smooth_ctx &ctx, const u128 *vals, size_t count,
                            u128 *smooth_out, u128 *rough_out, frame &scratch, const plan::tuning &tu) noexcept {
    if (count == 0) return ok_status();
    if (ctx.P_n == 0) {
        for (size_t i = 0; i < count; ++i) {
            smooth_out[i] = vals[i] == 0 ? 0 : 1;
            rough_out[i] = vals[i];
        }
        return ok_status();
    }

    const size_t need = batch_smooth_extract_bytes(ctx, count);
    if (scratch.room() < need) return status{code::insufficient, subject::memory_bytes, 0, need, scratch.room()};

    frame_scope sc(scratch);

    // 1. Strip powers of 2 so all tree leaves are odd >= 1
    u128 *odd_v = scratch.take<u128>(count);
    u128 *pow2_s = scratch.take<u128>(count);
    u128 *pow2_r = scratch.take<u128>(count);
    const bool keep_2 = (ctx.p_lo <= 2u && ctx.p_hi >= 2u);

    for (size_t i = 0; i < count; ++i) {
        u128 v = vals[i];
        if (v == 0u) {
            odd_v[i] = 1u;
            pow2_s[i] = 0u;
            pow2_r[i] = 0u;
            continue;
        }
        const uint64_t lo = uint64_t(v);
        const unsigned tz = lo ? unsigned(__builtin_ctzll(lo)) : (64u + unsigned(__builtin_ctzll(uint64_t(v >> 64))));
        v >>= tz;
        odd_v[i] = v;
        const u128 p2 = u128(1) << tz;
        pow2_s[i] = keep_2 ? p2 : u128(1);
        pow2_r[i] = keep_2 ? u128(1) : p2;
    }

    // 2. Build balanced binary product tree of odd_v[0..count)
    constexpr size_t kMaxLvls = 26u;
    size_t lvl_cnt[kMaxLvls]{};
    core::limb *lvl_w[kMaxLvls]{};
    size_t *lvl_off[kMaxLvls]{};
    size_t num_lvls = 0;

    // Level 0: leaves (1 or 2 limbs each)
    lvl_cnt[0] = count;
    lvl_w[0] = scratch.take<core::limb>(count * 2u);
    lvl_off[0] = scratch.take<size_t>(count + 1u);
    {
        size_t pos = 0;
        for (size_t i = 0; i < count; ++i) {
            lvl_off[0][i] = pos;
            const uint64_t lo = uint64_t(odd_v[i]);
            const uint64_t hi = uint64_t(odd_v[i] >> 64);
            lvl_w[0][pos++] = lo;
            if (hi) lvl_w[0][pos++] = hi;
        }
        lvl_off[0][count] = pos;
    }
    num_lvls = 1u;

    // Allocate upper levels bottom-up; note total limbs at level L <= total limbs at level L - 1!
    while (lvl_cnt[num_lvls - 1u] > 1u && num_lvls < kMaxLvls) {
        const size_t prev_n = lvl_cnt[num_lvls - 1u];
        const size_t prev_limbs = lvl_off[num_lvls - 1u][prev_n];
        const size_t cur_n = (prev_n + 1u) >> 1;
        lvl_cnt[num_lvls] = cur_n;
        lvl_w[num_lvls] = scratch.take<core::limb>(prev_limbs + cur_n);
        lvl_off[num_lvls] = scratch.take<size_t>(cur_n + 1u);

        exec e_work{scratch, e.team};
        size_t pos = 0;
        for (size_t j = 0; j < cur_n; ++j) {
            lvl_off[num_lvls][j] = pos;
            const size_t li = 2u * j;
            const core::limb *lw = lvl_w[num_lvls - 1u] + lvl_off[num_lvls - 1u][li];
            const size_t ln = lvl_off[num_lvls - 1u][li + 1u] - lvl_off[num_lvls - 1u][li];
            if (li + 1u >= prev_n) {
                std::memcpy(lvl_w[num_lvls] + pos, lw, ln * sizeof(core::limb));
                pos += ln;
            } else {
                const core::limb *rw = lvl_w[num_lvls - 1u] + lvl_off[num_lvls - 1u][li + 1u];
                const size_t rn = lvl_off[num_lvls - 1u][li + 2u] - lvl_off[num_lvls - 1u][li + 1u];
                const status st = plan::mul_call(e_work, lvl_w[num_lvls] + pos, lw, ln, rw, rn, tu);
                if (!st.ok()) return st;
                size_t kn = ln + rn;
                while (kn > 1u && lvl_w[num_lvls][pos + kn - 1u] == 0) --kn;
                pos += kn;
            }
        }
        lvl_off[num_lvls][cur_n] = pos;
        ++num_lvls;
    }

    // 3. Top-down remainder tree: compute R[0][i] = P mod odd_v[i]
    const size_t top = num_lvls - 1u;
    const size_t root_limbs = lvl_off[top][1u];
    const size_t rem_buf_cap = algo::max<size_t>(count * 2u, algo::max<size_t>(root_limbs, ctx.P_n)) + count + 16u;
    core::limb *rem_a = scratch.take<core::limb>(rem_buf_cap);
    core::limb *rem_b = scratch.take<core::limb>(rem_buf_cap);
    size_t *roff_a = scratch.take<size_t>(count + 1u);
    size_t *roff_b = scratch.take<size_t>(count + 1u);

    exec e_work{scratch, e.team};

    // Root remainder: P mod T[top][0]
    size_t root_rn = 0;
    {
        const status st = limbs_mod(e_work, ctx.P_limbs, ctx.P_n, lvl_w[top], root_limbs, rem_a, root_rn, tu);
        if (!st.ok()) return st;
    }
    roff_a[0] = 0;
    roff_a[1] = root_rn;

    core::limb *cur_r = rem_a, *nxt_r = rem_b;
    size_t *cur_o = roff_a, *nxt_o = roff_b;

    for (size_t L = top; L > 0; --L) {
        const size_t p_cnt = lvl_cnt[L];
        const size_t c_cnt = lvl_cnt[L - 1u];
        size_t pos = 0;
        for (size_t j = 0; j < p_cnt; ++j) {
            const core::limb *pr = cur_r + cur_o[j];
            const size_t pr_n = cur_o[j + 1u] - cur_o[j];

            for (size_t side = 0; side < 2u; ++side) {
                const size_t ci = 2u * j + side;
                if (ci >= c_cnt) break;
                nxt_o[ci] = pos;
                const core::limb *cw = lvl_w[L - 1u] + lvl_off[L - 1u][ci];
                const size_t cn = lvl_off[L - 1u][ci + 1u] - lvl_off[L - 1u][ci];
                size_t cr_n = 0;
                const status st = limbs_mod(e_work, pr, pr_n, cw, cn, nxt_r + pos, cr_n, tu);
                if (!st.ok()) return st;
                pos += cr_n;
            }
        }
        nxt_o[c_cnt] = pos;
        algo::swap(cur_r, nxt_r);
        algo::swap(cur_o, nxt_o);
    }

    // 4. Repeated squaring mod odd_v[i] + gcd to recover EXACT maximal smooth part!
    // Choose minimal exact squaring depth e_sq such that 2^e_sq > max possible prime exponent in 128-bit integer:
    uint32_t e_sq = 7u;  // 2^7 = 128 > 127 (exact for p >= 2)
    if (ctx.p_lo >= 65536u)
        e_sq = 3u;  // max exponent for p >= 2^16 in 128b is 7 < 8 = 2^3
    else if (ctx.p_lo >= 1024u)
        e_sq = 4u;  // max exponent for p >= 2^10 in 128b is 12 < 16 = 2^4
    else if (ctx.p_lo >= 16u)
        e_sq = 5u;  // max exponent for p >= 16 in 128b is 31 < 32 = 2^5

    for (size_t i = 0; i < count; ++i) {
        if (vals[i] == 0u) {
            smooth_out[i] = 0u;
            rough_out[i] = 0u;
            continue;
        }
        const size_t rn = cur_o[i + 1u] - cur_o[i];
        u128 z = 0u;
        if (rn >= 1u) z = u128(cur_r[cur_o[i]]);
        if (rn >= 2u) z |= (u128(cur_r[cur_o[i] + 1u]) << 64);

        const u128 g = extract_smooth_from_rem(z, odd_v[i], e_sq);
        smooth_out[i] = g * pow2_s[i];
        rough_out[i] = (odd_v[i] / g) * pow2_r[i];
    }

    return ok_status();
}

}  // namespace sbn4::factor::gnfs
