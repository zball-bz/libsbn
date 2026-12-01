// SPDX-License-Identifier: LGPL-3.0-or-later
// Arbitrary-precision modular arithmetic and number theory (plan/mod.hpp).
#include "plan/mod.hpp"
#include "common/algo.hpp"
#include "core/bdiv.hpp"
#include "core/div_word.hpp"
#include "core/mont/mont.hpp"
#include "core/u52/u52.hpp"
#include "nt/word.hpp"
#include "plan/bdiv.hpp"
#include "plan/div.hpp"
#include "plan/fold.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include "plan/spectrum.hpp"
#include "plan/sqrt.hpp"
#include <cstring>

namespace sbn4::plan {
namespace {

using core::limb;
using u128_local = unsigned __int128;

inline constexpr size_t small_mont_max = core::mont::max_limbs;
inline constexpr size_t mulhigh_redc_min = 28;
inline constexpr size_t mulhigh_redc_max = 256;

constexpr unsigned pow_window_bits(size_t ebits) noexcept {
    return ebits < 8 ? 1 : ebits < 24 ? 2 : ebits < 64 ? 3 : ebits < 192 ? 4 : ebits < 576 ? 5 : ebits < 1792 ? 6 : 7;
}

// Fast modular reduction mod d = 2^32 - 1 (a divisor of B - 1 = 2^64 - 1, so B == 1 mod d).
// Uses plain uint64_t half-limb sums so Clang auto-vectorizes to AVX-512 vpaddq without carry chains;
// valid for all n <= 2^31 (here n <= mulhigh_redc_max = 256, max sum < 2^41 << 2^64).
inline uint32_t reduce_m32(uint64_t x) noexcept {
    x = (x & 0xFFFFFFFFull) + (x >> 32);
    x = (x & 0xFFFFFFFFull) + (x >> 32);
    return x == 0xFFFFFFFFull ? 0u : uint32_t(x);
}

inline uint32_t mod_m32(const limb *x, size_t n) noexcept {
    uint64_t lo = 0, hi = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t v = x[i];
        lo += v & 0xFFFFFFFFull;
        hi += v >> 32;
    }
    return reduce_m32(lo + hi);
}

// Single-pass fused congruence check for mulhigh REDC fixup:
// P = q*m = P_hi * B^n + (B^n - T_lo) => P_hi == q*m + T_lo - 1 (mod 2^32 - 1).
// Since 0 <= P_hi - H <= 1 and 2^32 - 1 > 1, H != P_hi iff (H mod d) != (P_hi mod d).
inline bool mulhigh_needs_carry_m32(const limb *q, const limb *T, const limb *H, size_t n, uint32_t m_mod) noexcept {
    uint64_t ql = 0, qh = 0, tl = 0, th = 0, hl = 0, hh = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t qi = q[i], ti = T[i], hi = H[i];
        ql += qi & 0xFFFFFFFFull;
        qh += qi >> 32;
        tl += ti & 0xFFFFFFFFull;
        th += ti >> 32;
        hl += hi & 0xFFFFFFFFull;
        hh += hi >> 32;
    }
    const uint32_t qm = reduce_m32(ql + qh);
    const uint32_t tm = reduce_m32(tl + th);
    const uint32_t hm = reduce_m32(hl + hh);
    // Max value: (2^32-2)^2 + (2^32-2) + (2^32-2) = 2^64 - 2*2^32 < 2^64 (zero overflow).
    const uint32_t p_hi_mod = reduce_m32(uint64_t(qm) * m_mod + tm + 0xFFFFFFFEull);
    return hm != p_hi_mod;
}

constexpr uint64_t take_limbs_bytes(uint64_t count) noexcept {
    return count ? take_bytes(count * sizeof(limb)) : 0;
}

constexpr status insufficient_mem(uint64_t needed, size_t room) noexcept {
    return status{code::insufficient, subject::memory_bytes, 0, needed, room};
}

inline status propagate_insuff(const status &st, size_t start_room, const exec &e) noexcept {
    if (st.c != code::insufficient) return st;
    const size_t used = start_room > e.stack.room() ? (start_room - e.stack.room()) : 0;
    const uint64_t need = uint64_t(used) + st.needed + 64;
    return insufficient_mem(need > start_room ? need : uint64_t(start_room) + st.needed + 64, start_room);
}

inline size_t strip(const limb *a, size_t n) noexcept {
    while (n && a[n - 1] == 0) --n;
    return n;
}

inline int cmp_n(const limb *a, const limb *b, size_t n) noexcept {
    for (size_t i = n; i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

inline int cmp_limbs(const limb *a, size_t na, const limb *b, size_t nb) noexcept {
    na = strip(a, na), nb = strip(b, nb);
    if (na != nb) return na < nb ? -1 : 1;
    return cmp_n(a, b, na);
}

inline bool is_zero_n(const limb *a, size_t n) noexcept {
    limb o = 0;
    for (size_t i = 0; i < n; ++i) o |= a[i];
    return o == 0;
}

inline size_t bitlen_n(const limb *a, size_t n) noexcept {
    n = strip(a, n);
    if (n == 0) return 0;
    return 64 * (n - 1) + size_t(64 - unsigned(__builtin_clzll(a[n - 1])));
}

inline size_t ctz_n(const limb *a, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i)
        if (a[i] != 0) return 64 * i + size_t(__builtin_ctzll(a[i]));
    return 64 * n;
}

inline size_t rshift_bits(limb *r, const limb *a, size_t n, size_t bits) noexcept {
    n = strip(a, n);
    if (n == 0 || bits == 0) {
        if (r != a && n) std::memmove(r, a, n * sizeof(limb));
        return n;
    }
    const size_t wl = bits / 64, bl = bits % 64;
    if (wl >= n) return 0;
    const size_t out_n = n - wl;
    if (bl == 0) {
        if (r != a + wl) std::memmove(r, a + wl, out_n * sizeof(limb));
    } else {
        for (size_t i = 0; i + 1 < out_n; ++i)
            r[i] = (a[wl + i] >> bl) | (a[wl + i + 1] << (64 - bl));
        r[out_n - 1] = a[n - 1] >> bl;
    }
    return strip(r, out_n);
}

inline size_t lshift_bits(limb *r, const limb *a, size_t n, size_t bits) noexcept {
    n = strip(a, n);
    if (n == 0) return 0;
    if (bits == 0) {
        if (r != a) std::memmove(r, a, n * sizeof(limb));
        return n;
    }
    const size_t wl = bits / 64, bl = bits % 64;
    if (bl == 0) {
        for (size_t i = n; i-- > 0;) r[i + wl] = a[i];
        std::memset(r, 0, wl * sizeof(limb));
        return n + wl;
    }
    const limb top = a[n - 1] >> (64 - bl);
    for (size_t i = n - 1; i > 0; --i) r[i + wl] = (a[i] << bl) | (a[i - 1] >> (64 - bl));
    r[wl] = a[0] << bl;
    std::memset(r, 0, wl * sizeof(limb));
    if (top) {
        r[n + wl] = top;
        return n + wl + 1;
    }
    return n + wl;
}

inline limb mod_1(const limb *a, size_t na, limb d) noexcept {
    na = strip(a, na);
    if (na == 0 || d == 1) return 0;
    if (na == 1) return a[0] % d;
    const unsigned lz = unsigned(__builtin_clzll(d));
    const limb dn = d << lz;
    const limb inv = core::divword::reciprocal_2by1(dn);
    limb r = lz ? (a[na - 1] >> (64 - lz)) : 0;
    for (size_t i = na; i-- > 0;) {
        const limb u0 = lz ? ((a[i] << lz) | (i ? (a[i - 1] >> (64 - lz)) : 0)) : a[i];
        limb r_new = 0;
        (void)core::divword::div_2by1(r_new, r, u0, dn, inv);
        r = r_new;
    }
    return r >> lz;
}

inline limb divrem_1(limb *q, const limb *a, size_t na, limb d) noexcept {
    if (na == 0) return 0;
    if (d == 1) {
        if (q != a) std::memmove(q, a, na * sizeof(limb));
        return 0;
    }
    if (na == 1) {
        const limb av = a[0];
        q[0] = av / d;
        return av % d;
    }
    const unsigned lz = unsigned(__builtin_clzll(d));
    const limb dn = d << lz;
    const limb inv = core::divword::reciprocal_2by1(dn);
    limb cur = a[na - 1];
    limb r = lz ? (cur >> (64 - lz)) : 0;
    for (size_t i = na; i-- > 0;) {
        const limb nxt = i ? a[i - 1] : 0;
        const limb u0 = lz ? ((cur << lz) | (nxt >> (64 - lz))) : cur;
        cur = nxt;
        limb r_new = 0;
        q[i] = core::divword::div_2by1(r_new, r, u0, dn, inv);
        r = r_new;
    }
    return r >> lz;
}

size_t reduce_mod_bytes(size_t na, size_t nm, unsigned threads, const tuning &tu) noexcept {
    if (na < nm || nm <= 1) return 0;
    const size_t qn = na - nm + 1;
    const div_method m = div_method_for(na, nm, residue_want::remainder);
    if ((m == div_method::word || m == div_method::school) && qn <= 256) return 0;
    div_plan dp{};
    if (!div_query(na, nm, residue_want::remainder, mul_limits{0, threads}, dp, tu).ok()) return 0;
    return take_limbs_bytes(qn) + size_t(dp.frame_bytes);
}

size_t jacobi_exact_bytes(size_t na, size_t nn, unsigned threads, const tuning &tu) noexcept {
    if (na == 0 || nn == 0 || sbn4::algo::max(na, nn) < gcd_hgcd_min || sbn4::algo::min(na, nn) <= 2) return 0;
    gcd_plan gp{};
    if (!jacobi_query(na, nn, mul_limits{0, threads}, gp, tu).ok()) return 0;
    return size_t(gp.frame_bytes);
}

status reduce_mod(const exec &e, limb *r, size_t &rn, const limb *a, size_t na, const limb *m, size_t nm,
                  const tuning &tu) noexcept {
    na = strip(a, na);
    if (cmp_limbs(a, na, m, nm) < 0) {
        if (na) std::memcpy(r, a, na * sizeof(limb));
        if (na < nm) std::memset(r + na, 0, (nm - na) * sizeof(limb));
        rn = na;
        return ok_status();
    }
    if (nm == 1) {
        const limb rem = mod_1(a, na, m[0]);
        r[0] = rem;
        rn = rem ? 1 : 0;
        return ok_status();
    }
    const size_t qn = na - nm + 1;
    const div_method dm = div_method_for(na, nm, residue_want::remainder);
    if ((dm == div_method::word || dm == div_method::school) && qn <= 256) {
        limb q_buf[256];
        const status st = fdiv_residue(e, q_buf, r, a, na, m, nm, residue_want::remainder, tu);
        if (!st.ok()) return st;
        rn = strip(r, nm);
        return ok_status();
    }
    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const uint64_t q_bytes = take_limbs_bytes(qn);
    div_plan dp{};
    const uint64_t rem_budget = start_room > q_bytes ? (start_room - q_bytes) : 1;
    status st = div_query(na, nm, residue_want::remainder, mul_limits{rem_budget, threads}, dp, tu);
    if (!st.ok()) {
        if (st.c == code::insufficient) {
            div_plan pref{};
            if (start_room == 0 && div_query(na, nm, residue_want::remainder, mul_limits{0, threads}, pref, tu).ok())
                return insufficient_mem(q_bytes + pref.frame_bytes, 0);
            return insufficient_mem(q_bytes + st.needed, start_room);
        }
        return st;
    }
    if (q_bytes + dp.frame_bytes > start_room) return insufficient_mem(q_bytes + dp.frame_bytes, start_room);
    frame_scope scope(e.stack);
    limb *q = e.stack.take<limb>(qn);
    div_execute(dp, e, q, r, a, m, tu);
    rn = strip(r, nm);
    return ok_status();
}

struct big_mont_budget {
    uint64_t need = 0;
    mul_plan mp_mul{};
    mul_plan mp_sqr{};
    div_plan dp_init{};
    mul_rule rule{};
    bool has_spec = false;
    spectrum_plan sp{};
};

status big_mont_quote(size_t nm, unsigned threads, const tuning &tu, bool need_r2, size_t caller_limbs,
                      uint64_t caller_nested_bytes, size_t start_room, big_mont_budget &out) noexcept {
    out = {};
    out.rule = mul_rule{&tu, threads, false};
    const size_t init_na = need_r2 ? (2 * nm + 1) : (nm + 1);
    status st = mul_query(nm, nm, false, mul_limits{0, threads}, out.mp_mul, tu);
    if (!st.ok()) return st;
    st = mul_query(nm, nm, true, mul_limits{0, threads}, out.mp_sqr, tu);
    if (!st.ok()) return st;
    st = div_query(init_na, nm, residue_want::remainder, mul_limits{0, threads}, out.dp_init, tu);
    if (!st.ok()) return st;

    if (nm >= 384) {
        const spectrum_use su{nm, nm, spectrum_mode::ring};
        const unsigned sw = threads >= 8 ? 8 : threads >= 4 ? 4 : threads >= 2 ? 2 : 1;
        if (spectrum_query(nm + 1, &su, 1, out.sp, tu, sw).ok() && out.sp.ring >= nm + 1) out.has_spec = true;
    }

    const uint64_t binv_b = binvert_bytes(nm, nm, out.rule);
    const uint64_t mullo_b = mullo_need(nm, nm, nm, false, out.rule).frame;
    const uint64_t q_init_n = need_r2 ? (nm + 2) : 2;
    const uint64_t div_init_b = take_limbs_bytes(init_na) + take_limbs_bytes(q_init_n) + out.dp_init.frame_bytes;

    auto calc = [&](bool use_spec, const mul_plan &mm, const mul_plan &ms,
                    uint64_t dib) noexcept -> uint64_t {
        const size_t r_limbs = use_spec && size_t(out.sp.ring) > 2 * nm ? size_t(out.sp.ring) : 2 * nm;
        const size_t lo_limbs = (use_spec && size_t(out.sp.ring) < 2 * nm) ? nm : 0;
        const size_t p_limbs = (need_r2 ? 3 : 2) * nm + 2 * nm + nm + r_limbs + lo_limbs;
        uint64_t persist = take_limbs_bytes(p_limbs);
        if (use_spec) persist += take_bytes(out.sp.table_bytes) + take_bytes(out.sp.spectrum_bytes);
        const uint64_t caller_b = caller_limbs * sizeof(limb) + 4096;
        const bool use_mh = (!use_spec && nm >= mulhigh_redc_min && nm <= mulhigh_redc_max);
        const uint64_t s_scr = sbn4::algo::max({binv_b, dib, use_spec ? out.sp.forward_bytes : uint64_t(0)});
        const uint64_t redc_scr =
            sbn4::algo::max(mullo_b, use_spec ? out.sp.apply_bytes : (use_mh ? uint64_t(0) : mm.frame_bytes));
        const uint64_t op_scr = sbn4::algo::max({mm.frame_bytes, ms.frame_bytes, redc_scr});
        return persist + caller_b + sbn4::algo::max(s_scr, op_scr + caller_nested_bytes);
    };

    out.need = calc(out.has_spec, out.mp_mul, out.mp_sqr, div_init_b);
    if (start_room == 0) return insufficient_mem(out.need, 0);

    if (out.need > start_room && out.has_spec) {
        out.has_spec = false;
        out.need = calc(false, out.mp_mul, out.mp_sqr, div_init_b);
    }
    if (out.need > start_room) {
        mul_plan mm_min{}, ms_min{};
        div_plan di_min{};
        const mul_limits tight{1, 1};
        status s1 = mul_query(nm, nm, false, tight, mm_min, tu);
        status s2 = mul_query(nm, nm, true, tight, ms_min, tu);
        status s3 = div_query(init_na, nm, residue_want::remainder, tight, di_min, tu);
        if (s1.c == code::insufficient) mm_min.frame_bytes = s1.needed;
        if (s2.c == code::insufficient) ms_min.frame_bytes = s2.needed;
        if (s3.c == code::insufficient) di_min.frame_bytes = s3.needed;
        if ((s1.ok() || s1.c == code::insufficient) && (s2.ok() || s2.c == code::insufficient) &&
            (s3.ok() || s3.c == code::insufficient)) {
            mul_query(nm, nm, false, mul_limits{mm_min.frame_bytes, 1}, mm_min, tu);
            mul_query(nm, nm, true, mul_limits{ms_min.frame_bytes, 1}, ms_min, tu);
            div_query(init_na, nm, residue_want::remainder, mul_limits{di_min.frame_bytes, 1}, di_min, tu);
            out.rule.threads = 1;
            out.rule.lean = false;
            const uint64_t mullo_s = mullo_need(nm, nm, nm, false, out.rule).frame;
            const uint64_t binv_s = binvert_bytes(nm, nm, out.rule);
            const size_t p_limbs = (need_r2 ? 3 : 2) * nm + 2 * nm + nm + 2 * nm;
            const uint64_t persist = take_limbs_bytes(p_limbs);
            const uint64_t caller_b = caller_limbs * sizeof(limb) + 4096;
            const uint64_t div_s = take_limbs_bytes(init_na) + take_limbs_bytes(q_init_n) + di_min.frame_bytes;
            const uint64_t s_scr = sbn4::algo::max(binv_s, div_s);
            const bool use_mh_min = (nm >= mulhigh_redc_min && nm <= mulhigh_redc_max);
            const uint64_t redc_scr = sbn4::algo::max(mullo_s, use_mh_min ? uint64_t(0) : mm_min.frame_bytes);
            const uint64_t op_scr = sbn4::algo::max({mm_min.frame_bytes, ms_min.frame_bytes, redc_scr});
            const uint64_t min_need = persist + caller_b + sbn4::algo::max(s_scr, op_scr + caller_nested_bytes);
            out.need = min_need;
            if (min_need > start_room) return insufficient_mem(min_need, start_room);
            out.mp_mul = mm_min;
            out.mp_sqr = ms_min;
            out.dp_init = di_min;
        } else {
            return insufficient_mem(out.need, start_room);
        }
    }
    return ok_status();
}

struct big_mont {
    size_t nm = 0;
    const limb *m = nullptr;
    limb *minv = nullptr;
    limb *one = nullptr;
    limb *r2 = nullptr;
    limb *tmp_T = nullptr;
    limb *tmp_q = nullptr;
    limb *tmp_R = nullptr;
    limb *tmp_lo = nullptr;
    mul_plan mp_mul{};
    mul_plan mp_sqr{};
    mul_rule rule{};
    bool has_spec = false;
    bool use_mulhigh = false;
    uint32_t m_mod_m32 = 0;
    spectrum_plan sp{};
    const void *tables = nullptr;
    void *m_spec = nullptr;

    status setup(const exec &e, const limb *m_in, size_t n_in, const tuning &tu, bool need_r2, size_t caller_limbs,
                 uint64_t caller_nested_bytes) noexcept {
        nm = n_in;
        m = m_in;
        const size_t start_room = e.stack.room(64);
        const unsigned threads = e.team.t ? e.team.width : 1u;
        big_mont_budget b{};
        const status qs = big_mont_quote(nm, threads, tu, need_r2, caller_limbs, caller_nested_bytes, start_room, b);
        if (!qs.ok()) return qs;

        mp_mul = b.mp_mul;
        mp_sqr = b.mp_sqr;
        rule = b.rule;
        has_spec = b.has_spec;
        use_mulhigh = !has_spec && nm >= mulhigh_redc_min && nm <= mulhigh_redc_max;
        m_mod_m32 = use_mulhigh ? mod_m32(m, nm) : 0u;
        sp = b.sp;

        const size_t r_limbs = has_spec && size_t(sp.ring) > 2 * nm ? size_t(sp.ring) : 2 * nm;
        const size_t lo_limbs = (has_spec && size_t(sp.ring) < 2 * nm) ? nm : 0;
        const size_t p_limbs = (need_r2 ? 3 : 2) * nm + 2 * nm + nm + r_limbs + lo_limbs;
        limb *pool = e.stack.take<limb>(p_limbs);
        minv = pool, pool += nm;
        one = pool, pool += nm;
        if (need_r2) r2 = pool, pool += nm;
        tmp_T = pool, pool += 2 * nm;
        tmp_q = pool, pool += nm;
        tmp_R = pool, pool += r_limbs;
        if (lo_limbs) tmp_lo = pool, pool += lo_limbs;

        if (has_spec) {
            tables = spectrum_tables(sp, e.stack, e.team);
            m_spec = sp.spectrum_bytes ? e.stack.take(size_t(sp.spectrum_bytes), 64) : nullptr;
            frame_scope fsc(e.stack);
            spectrum_forward(sp, tables, e, m_spec, m, nm);
        }

        {
            frame_scope bsc(e.stack);
            binvert(e, minv, m, nm, nm, rule);
            for (size_t i = 0; i < nm; ++i) minv[i] = ~minv[i];
            (void)core::add_1(minv, nm, 1);
        }

        {
            frame_scope dsc(e.stack);
            const size_t init_na = need_r2 ? (2 * nm + 1) : (nm + 1);
            const size_t q_init_n = need_r2 ? (nm + 2) : 2;
            limb *a_init = e.stack.take<limb>(init_na);
            limb *q_init = e.stack.take<limb>(q_init_n);
            std::memset(a_init, 0, (init_na - 1) * sizeof(limb));
            a_init[init_na - 1] = 1;
            if (need_r2) {
                div_execute(b.dp_init, e, q_init, r2, a_init, m, tu);
                std::memcpy(tmp_T, r2, nm * sizeof(limb));
                std::memset(tmp_T + nm, 0, nm * sizeof(limb));
                redc(e, one, tmp_T);
            } else {
                div_execute(b.dp_init, e, q_init, one, a_init, m, tu);
            }
        }
        return ok_status();
    }

    void redc(const exec &e, limb *r, limb *T) const noexcept {
        if (is_zero_n(T, nm)) {
            if (cmp_n(T + nm, m, nm) >= 0) core::sub_n(r, T + nm, m, nm);
            else if (r != T + nm) std::memcpy(r, T + nm, nm * sizeof(limb));
            return;
        }
        {
            frame_scope sc(e.stack);
            mullo(e, tmp_q, T, nm, minv, nm, nm, false, rule);
        }
        limb carry_inc = 1;
        if (has_spec) {
            {
                frame_scope sc(e.stack);
                spectrum_apply(sp, tables, e, tmp_R, tmp_q, nm, m_spec, m, nm, spectrum_mode::ring, *rule.tu);
            }
            const size_t c = size_t(sp.ring);
            if (c < 2 * nm) {
                const size_t k = 2 * nm - c;
                size_t idx = 0;
                while (idx < k && T[idx] == 0) tmp_lo[idx++] = 0;
                if (idx < k) {
                    tmp_lo[idx] = limb(0) - T[idx];
                    for (size_t j = idx + 1; j < k; ++j) tmp_lo[j] = ~T[j];
                }
                fold_bnm1(tmp_R, tmp_R, c, tmp_lo, k);
            }
        } else if (use_mulhigh) {
            // 0 <= floor(tmp_q*m / B^nm) - H <= 1; fold exact 1-bit fix directly into final add_1.
            core::mulhigh(tmp_R + nm, tmp_q, m, nm);
            carry_inc = 1 + limb(mulhigh_needs_carry_m32(tmp_q, T, tmp_R + nm, nm, m_mod_m32));
        } else {
            frame_scope sc(e.stack);
            mul_execute(mp_mul, e, tmp_R, tmp_q, m, *rule.tu);
        }
        limb cy = core::add_n(r, T + nm, tmp_R + nm, nm);
        cy += core::add_1(r, nm, carry_inc);
        if (cy || cmp_n(r, m, nm) >= 0) core::sub_n(r, r, m, nm);
    }

    void mul(const exec &e, limb *r, const limb *a, const limb *b) const noexcept {
        {
            frame_scope sc(e.stack);
            mul_execute(mp_mul, e, tmp_T, a, b, *rule.tu);
        }
        redc(e, r, tmp_T);
    }

    void sqr(const exec &e, limb *r, const limb *a) const noexcept {
        {
            frame_scope sc(e.stack);
            mul_execute(mp_sqr, e, tmp_T, a, a, *rule.tu);
        }
        redc(e, r, tmp_T);
    }

    void add(limb *r, const limb *a, const limb *b) const noexcept {
        const limb cy = core::add_n(r, a, b, nm);
        if (cy || cmp_n(r, m, nm) >= 0) core::sub_n(r, r, m, nm);
    }

    void sub(limb *r, const limb *a, const limb *b) const noexcept {
        const limb br = core::sub_n(r, a, b, nm);
        if (br) core::add_n(r, r, m, nm);
    }

    void neg(limb *r, const limb *a) const noexcept {
        if (is_zero_n(a, nm)) {
            std::memset(r, 0, nm * sizeof(limb));
            return;
        }
        core::sub_n(r, m, a, nm);
    }

    void to(const exec &e, limb *r, const limb *a) const noexcept { mul(e, r, a, r2); }

    void from(const exec &e, limb *r, const limb *a) const noexcept {
        std::memcpy(tmp_T, a, nm * sizeof(limb));
        std::memset(tmp_T + nm, 0, nm * sizeof(limb));
        redc(e, r, tmp_T);
    }

    void set_small(const exec &e, limb *r_m, uint64_t v) const noexcept {
        (void)e;
        if (v == 0) {
            std::memset(r_m, 0, nm * sizeof(limb));
            return;
        }
        std::memcpy(r_m, one, nm * sizeof(limb));
        const unsigned bits = 64u - unsigned(__builtin_clzll(v));
        for (unsigned b = bits - 1; b-- > 0;) {
            add(r_m, r_m, r_m);
            if ((v >> b) & 1ull) add(r_m, r_m, one);
        }
    }

    uint64_t op_scratch() const noexcept {
        const uint64_t redc_scr = sbn4::algo::max(
            mullo_need(nm, nm, nm, false, rule).frame,
            has_spec ? sp.apply_bytes : (use_mulhigh ? uint64_t(0) : mp_mul.frame_bytes));
        return sbn4::algo::max({mp_mul.frame_bytes, mp_sqr.frame_bytes, redc_scr});
    }

    void pow(const exec &e, limb *r, const limb *a_m, const limb *exp, size_t en) const noexcept {
        en = strip(exp, en);
        if (en == 0) {
            std::memcpy(r, one, nm * sizeof(limb));
            return;
        }
        const size_t ebits = bitlen_n(exp, en);
        unsigned w = pow_window_bits(ebits);
        const size_t avail = e.stack.room(64);
        const uint64_t op_b = op_scratch();
        while (w > 1) {
            const uint64_t need_w = take_limbs_bytes(((size_t(1) << (w - 1)) + 2) * nm) + op_b;
            if (avail >= need_w) break;
            --w;
        }

        frame_scope sc(e.stack);
        const size_t n_tbl = size_t(1) << (w - 1);
        limb *tbl = e.stack.take<limb>((n_tbl + 2) * nm);
        limb *acc = tbl + n_tbl * nm;
        limb *a2 = acc + nm;
        std::memcpy(tbl, a_m, nm * sizeof(limb));
        if (w > 1) {
            sqr(e, a2, tbl);
            for (size_t k = 1; k < n_tbl; ++k) mul(e, tbl + k * nm, tbl + (k - 1) * nm, a2);
        }

        auto bit = [&](size_t idx) noexcept -> unsigned { return unsigned((exp[idx >> 6] >> (idx & 63)) & 1ull); };
        ptrdiff_t i = ptrdiff_t(ebits) - 1;
        bool init_acc = false;
        while (i >= 0) {
            if (bit(size_t(i)) == 0) {
                sqr(e, acc, acc);
                --i;
                continue;
            }
            ptrdiff_t lo = i - ptrdiff_t(w) + 1;
            if (lo < 0) lo = 0;
            while (bit(size_t(lo)) == 0) ++lo;
            unsigned val = 0;
            for (ptrdiff_t k = i; k >= lo; --k) val = (val << 1) | bit(size_t(k));
            const ptrdiff_t win_len = i - lo + 1;
            if (!init_acc) {
                std::memcpy(acc, tbl + size_t(val >> 1) * nm, nm * sizeof(limb));
                init_acc = true;
            } else {
                for (ptrdiff_t s = 0; s < win_len; ++s) sqr(e, acc, acc);
                mul(e, acc, acc, tbl + size_t(val >> 1) * nm);
            }
            i = lo - 1;
        }
        std::memcpy(r, acc, nm * sizeof(limb));
    }
};

struct small_mont_ring {
    const core::mont::ctx *C;
    frame *rf;
    frame &work_frame(frame &) const noexcept { return *rf; }
    size_t limbs() const noexcept { return C->n; }
    size_t elem_words() const noexcept { return C->n; }
    const limb *mod() const noexcept { return C->m; }
    const limb *one_ptr() const noexcept { return C->one; }
    void to(const exec &, limb *r, const limb *a) const noexcept { core::mont::to(*C, r, a); }
    void from(const exec &, limb *r, const limb *a) const noexcept { core::mont::from(*C, r, a); }
    void from_plain(const exec &, limb *r_m, const limb *a_plain) const noexcept { core::mont::to(*C, r_m, a_plain); }
    void to_plain(const exec &, limb *r_plain, const limb *a_m) const noexcept { core::mont::from(*C, r_plain, a_m); }
    void add(limb *r, const limb *a, const limb *b) const noexcept { core::mont::add(*C, r, a, b); }
    void sub(limb *r, const limb *a, const limb *b) const noexcept { core::mont::sub(*C, r, a, b); }
    void neg(limb *r, const limb *a) const noexcept { core::mont::neg(*C, r, a); }
    void mul(const exec &, limb *r, const limb *a, const limb *b) const noexcept { core::mont::mul(*C, r, a, b); }
    void sqr(const exec &, limb *r, const limb *a) const noexcept { core::mont::sqr(*C, r, a); }
    void pow(const exec &, limb *r, const limb *a_m, const limb *ev, size_t en) const noexcept {
        core::mont::pow(*C, r, a_m, ev, en);
    }
    void pow_u64(const exec &, limb *r, const limb *a_m, uint64_t ev) const noexcept {
        core::mont::pow(*C, r, a_m, &ev, ev ? 1 : 0);
    }
    void set_small(const exec &, limb *r_m, uint64_t v) const noexcept {
        if (C->n == 1) v %= C->m[0];
        if (v == 0) {
            std::memset(r_m, 0, C->n * sizeof(limb));
            return;
        }
        std::memcpy(r_m, C->one, C->n * sizeof(limb));
        const unsigned bits = 64u - unsigned(__builtin_clzll(v));
        for (unsigned b = bits - 1; b-- > 0;) {
            core::mont::add(*C, r_m, r_m, r_m);
            if ((v >> b) & 1ull) core::mont::add(*C, r_m, r_m, C->one);
        }
    }
};

struct big_mont_ring {
    const big_mont *B;
    frame &work_frame(frame &f) const noexcept { return f; }
    size_t limbs() const noexcept { return B->nm; }
    size_t elem_words() const noexcept { return B->nm; }
    const limb *mod() const noexcept { return B->m; }
    const limb *one_ptr() const noexcept { return B->one; }
    void to(const exec &e, limb *r, const limb *a) const noexcept { B->to(e, r, a); }
    void from(const exec &e, limb *r, const limb *a) const noexcept { B->from(e, r, a); }
    void from_plain(const exec &e, limb *r_m, const limb *a_plain) const noexcept { B->to(e, r_m, a_plain); }
    void to_plain(const exec &e, limb *r_plain, const limb *a_m) const noexcept { B->from(e, r_plain, a_m); }
    void add(limb *r, const limb *a, const limb *b) const noexcept { B->add(r, a, b); }
    void sub(limb *r, const limb *a, const limb *b) const noexcept { B->sub(r, a, b); }
    void neg(limb *r, const limb *a) const noexcept { B->neg(r, a); }
    void mul(const exec &e, limb *r, const limb *a, const limb *b) const noexcept { B->mul(e, r, a, b); }
    void sqr(const exec &e, limb *r, const limb *a) const noexcept { B->sqr(e, r, a); }
    void pow(const exec &e, limb *r, const limb *a_m, const limb *ev, size_t en) const noexcept {
        B->pow(e, r, a_m, ev, en);
    }
    void pow_u64(const exec &e, limb *r, const limb *a_m, uint64_t ev) const noexcept {
        B->pow(e, r, a_m, &ev, ev ? 1 : 0);
    }
    void set_small(const exec &e, limb *r_m, uint64_t v) const noexcept { B->set_small(e, r_m, v); }
};

status powmod_odd_big(const exec &e, limb *r, size_t &rn, const limb *a0, size_t a0n, const limb *exp, size_t ne,
                      const limb *m, size_t nm, const tuning &tu) noexcept {
    frame_scope sc(e.stack);
    big_mont bm{};
    const size_t ebits = bitlen_n(exp, ne);
    const unsigned w = pow_window_bits(ebits);
    const size_t pow_tbl_limbs = ((size_t(1) << (w - 1)) + 3) * nm;
    const status bs = bm.setup(e, m, nm, tu, /*need_r2=*/true, pow_tbl_limbs + 3 * nm, 0);
    if (!bs.ok()) return bs;
    limb *a_full = e.stack.take<limb>(nm);
    limb *am = e.stack.take<limb>(nm);
    limb *rm = e.stack.take<limb>(nm);
    std::memcpy(a_full, a0, a0n * sizeof(limb));
    if (a0n < nm) std::memset(a_full + a0n, 0, (nm - a0n) * sizeof(limb));
    bm.to(e, am, a_full);
    bm.pow(e, rm, am, exp, ne);
    bm.from(e, a_full, rm);
    rn = strip(a_full, nm);
    if (rn) std::memcpy(r, a_full, rn * sizeof(limb));
    return ok_status();
}

status powmod_odd_core(const exec &e, limb *r, size_t &rn, const limb *a0, size_t a0n, const limb *exp, size_t ne,
                       const limb *m, size_t nm, const tuning &tu) noexcept {
    if (a0n == 0) {
        rn = 0;
        return ok_status();
    }
    if (nm == 1) {
        const nt::mont64 M(m[0]);
        uint64_t x = M.to(a0[0]);
        uint64_t acc = M.one;
        const size_t ebits = bitlen_n(exp, ne);
        for (size_t b = 0; b < ebits; ++b) {
            if ((exp[b >> 6] >> (b & 63)) & 1ull) acc = M.mul(acc, x);
            if (b + 1 < ebits) x = M.sqr(x);
        }
        const uint64_t out = M.from(acc);
        r[0] = out;
        rn = out ? 1 : 0;
        return ok_status();
    }
    if (nm == 2) {
        core::mont::powmod_2(r, rn, a0, a0n, exp, ne, m);
        return ok_status();
    }
    if (nm <= small_mont_max) {
        core::mont::ctx C{};
        core::mont::init(C, m, nm);
        limb a_full[small_mont_max]{}, am[small_mont_max]{}, rm[small_mont_max]{};
        std::memcpy(a_full, a0, a0n * sizeof(limb));
        core::mont::to(C, am, a_full);
        core::mont::pow(C, rm, am, exp, ne);
        core::mont::from(C, a_full, rm);
        rn = strip(a_full, nm);
        if (rn) std::memcpy(r, a_full, rn * sizeof(limb));
        return ok_status();
    }
    return powmod_odd_big(e, r, rn, a0, a0n, exp, ne, m, nm, tu);
}

status powmod_pow2(const exec &e, limb *out, const limb *a, size_t na, const limb *exp, size_t ne, size_t t,
                   const tuning &tu) noexcept {
    const size_t k = (t + 63) / 64;
    std::memset(out, 0, k * sizeof(limb));
    na = strip(a, na);
    if (na == 0) return ok_status();
    const size_t va = ctz_n(a, na);
    if (va > 0) {
        if (ne > 1 || exp[0] >= t) return ok_status();
        if (u128_local(va) * exp[0] >= t) return ok_status();
    }
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const mul_rule rule{&tu, threads, false};
    const size_t start_room = e.stack.room();
    const uint64_t need = 3 * take_limbs_bytes(k) + mullo_need(k, k, k, false, rule).frame;
    if (k > 1 && start_room < need) return insufficient_mem(need, start_room);

    limb s_base[1]{}, s_prod[1]{};
    frame_scope sc(e.stack);
    limb *base = (k == 1) ? s_base : e.stack.take<limb>(k);
    limb *prod = (k == 1) ? s_prod : e.stack.take<limb>(k);
    const size_t cp = sbn4::algo::min(na, k);
    std::memcpy(base, a, cp * sizeof(limb));
    if (cp < k) std::memset(base + cp, 0, (k - cp) * sizeof(limb));
    out[0] = 1;

    const size_t ebits = bitlen_n(exp, ne);
    for (size_t b = 0; b < ebits; ++b) {
        if ((exp[b >> 6] >> (b & 63)) & 1ull) {
            if (k == 1) prod[0] = out[0] * base[0];
            else plan::mullo(e, prod, out, k, base, k, k, false, rule);
            std::memcpy(out, prod, k * sizeof(limb));
        }
        if (b + 1 < ebits) {
            if (k == 1) prod[0] = base[0] * base[0];
            else plan::mullo(e, prod, base, k, base, k, k, true, rule);
            std::memcpy(base, prod, k * sizeof(limb));
        }
    }
    const size_t rem_bits = t % 64;
    if (rem_bits) out[k - 1] &= (limb(1) << rem_bits) - 1;
    return ok_status();
}

}  // namespace

status powmod_one(const exec &e, core::limb *r, size_t &rn, const core::limb *a, size_t na, const core::limb *exp,
                  size_t ne, const core::limb *m, size_t nm, const tuning &tu) noexcept {
    na = strip(a, na);
    ne = strip(exp, ne);
    nm = strip(m, nm);
    if (nm == 0) return status{code::unsupported, subject::domain, 0, 0, 0};
    if (nm == 1 && m[0] == 1) {
        rn = 0;
        return ok_status();
    }
    if (ne == 0) {
        r[0] = 1;
        rn = 1;
        return ok_status();
    }
    if (na == 0) {
        rn = 0;
        return ok_status();
    }

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;

    if (m[0] & 1) {
        if (cmp_limbs(a, na, m, nm) < 0) {
            return powmod_odd_core(e, r, rn, a, na, exp, ne, m, nm, tu);
        }
        if (nm == 1) {
            const limb a0 = mod_1(a, na, m[0]);
            return powmod_odd_core(e, r, rn, &a0, a0 ? 1 : 0, exp, ne, m, 1, tu);
        }
        if (nm <= 16) {
            const size_t red_need = reduce_mod_bytes(na, nm, threads, tu);
            if (start_room < red_need) return insufficient_mem(red_need, start_room);
            frame_scope sc(e.stack);
            limb a0[16]{};
            size_t a0n = 0;
            const status rs = reduce_mod(e, a0, a0n, a, na, m, nm, tu);
            if (!rs.ok()) return propagate_insuff(rs, start_room, e);
            return powmod_odd_core(e, r, rn, a0, a0n, exp, ne, m, nm, tu);
        }
        const size_t red_need = reduce_mod_bytes(na, nm, threads, tu);
        big_mont_budget b{};
        const size_t ebits = bitlen_n(exp, ne);
        const unsigned w = pow_window_bits(ebits);
        const size_t pow_tbl_limbs = ((size_t(1) << (w - 1)) + 4) * nm;
        const status bs = big_mont_quote(nm, threads, tu, true, pow_tbl_limbs, red_need, start_room, b);
        if (!bs.ok()) return bs;
        frame_scope sc(e.stack);
        limb *a0 = e.stack.take<limb>(nm);
        size_t a0n = 0;
        const status rs = reduce_mod(e, a0, a0n, a, na, m, nm, tu);
        if (!rs.ok()) return propagate_insuff(rs, start_room, e);
        return powmod_odd_core(e, r, rn, a0, a0n, exp, ne, m, nm, tu);
    }

    // Even modulus m = 2^t * m_odd
    const size_t t = ctz_n(m, nm);
    const size_t k = (t + 63) / 64;
    const size_t mn_exact = (bitlen_n(m, nm) - t + 63) / 64;

    if (mn_exact == 1 && (m[t / 64] >> (t % 64)) == 1) {
        const size_t pow2_need =
            (k <= 1) ? 0 : (4 * take_limbs_bytes(k) + mullo_need(k, k, k, false, {&tu, threads, false}).frame);
        if (k > 1 && start_room < pow2_need) return insufficient_mem(pow2_need, start_room);
        limb out_tmp_small[1]{};
        frame_scope sc(e.stack);
        limb *out_tmp = (k == 1) ? out_tmp_small : e.stack.take<limb>(nm);
        const status p2 = powmod_pow2(e, out_tmp, a, na, exp, ne, t, tu);
        if (!p2.ok()) return propagate_insuff(p2, start_room, e);
        rn = strip(out_tmp, k);
        if (rn) std::memcpy(r, out_tmp, rn * sizeof(limb));
        return ok_status();
    }

    if (nm == 1) {
        const limb m_odd = m[0] >> t;
        const limb a0 = mod_1(a, na, m_odd);
        limb ro = 0;
        size_t ron = 0;
        (void)powmod_odd_core(e, &ro, ron, &a0, a0 ? 1 : 0, exp, ne, &m_odd, 1, tu);
        limb re = 0;
        (void)powmod_pow2(e, &re, a, na, exp, ne, t, tu);
        const limb inv_odd = core::binvert_limb(m_odd);
        const limb mask = (limb(1) << t) - 1;
        const limb y = ((re - ro) * inv_odd) & mask;
        const limb out = ro + m_odd * y;
        r[0] = out;
        rn = out ? 1 : 0;
        return ok_status();
    }

    const mul_rule rule{&tu, threads, false};
    mul_plan mp_fin{};
    status st = plan::mul_query(mn_exact, k, false, mul_limits{0, threads}, mp_fin, tu);
    if (!st.ok()) return st;
    const uint64_t crt_b = take_limbs_bytes(4 * nm + 4 * k) +
                           sbn4::algo::max(plan::binvert_bytes(k, mn_exact, rule), mp_fin.frame_bytes);
    const uint64_t red_b = reduce_mod_bytes(na, mn_exact, threads, tu);
    uint64_t odd_b = 0;
    if (mn_exact > 16) {
        const size_t ebits = bitlen_n(exp, ne);
        const unsigned w = pow_window_bits(ebits);
        const size_t pow_tbl_limbs = ((size_t(1) << (w - 1)) + 3) * mn_exact;
        big_mont_budget b{};
        st = big_mont_quote(mn_exact, threads, tu, true, pow_tbl_limbs + 3 * mn_exact, 0, start_room, b);
        if (st.c != code::insufficient && !st.ok()) return st;
        odd_b = b.need;
    }
    const uint64_t total_need = take_limbs_bytes(3 * mn_exact + 4 * nm + 4 * k) + sbn4::algo::max({crt_b, red_b, odd_b});
    if (start_room < total_need) return insufficient_mem(total_need, start_room);

    frame_scope sc(e.stack);
    limb *m_odd = e.stack.take<limb>(mn_exact);
    const size_t mn = rshift_bits(m_odd, m, nm, t);
    limb *a_odd = e.stack.take<limb>(mn);
    size_t aon = 0;
    st = reduce_mod(e, a_odd, aon, a, na, m_odd, mn, tu);
    if (!st.ok()) return propagate_insuff(st, start_room, e);

    limb *r_odd = e.stack.take<limb>(sbn4::algo::max(mn, k));
    size_t ron = 0;
    st = powmod_odd_core(e, r_odd, ron, a_odd, aon, exp, ne, m_odd, mn, tu);
    if (!st.ok()) return propagate_insuff(st, start_room, e);
    if (ron < k) std::memset(r_odd + ron, 0, (k - ron) * sizeof(limb));

    limb *r_even = e.stack.take<limb>(k);
    st = powmod_pow2(e, r_even, a, na, exp, ne, t, tu);
    if (!st.ok()) return propagate_insuff(st, start_room, e);

    limb *diff = e.stack.take<limb>(k);
    limb *inv_mo = e.stack.take<limb>(k);
    limb *y = e.stack.take<limb>(k);
    limb *prod = e.stack.take<limb>(mn + k);
    limb *out_buf = e.stack.take<limb>(nm + 1);

    core::sub_n(diff, r_even, r_odd, k);
    if (k == 1) {
        inv_mo[0] = core::binvert_limb(m_odd[0]);
        y[0] = diff[0] * inv_mo[0];
    } else {
        plan::binvert(e, inv_mo, m_odd, mn, k, rule);
        plan::mullo(e, y, diff, k, inv_mo, k, k, false, rule);
    }
    const size_t rem_bits = t % 64;
    if (rem_bits) y[k - 1] &= (limb(1) << rem_bits) - 1;

    const size_t yn = strip(y, k);
    std::memset(out_buf, 0, nm * sizeof(limb));
    if (ron) std::memcpy(out_buf, r_odd, ron * sizeof(limb));
    if (yn) {
        st = plan::mul_call(e, prod, m_odd, mn, y, yn, tu);
        if (!st.ok()) return propagate_insuff(st, start_room, e);
        const size_t pn = strip(prod, mn + yn);
        const size_t add_len = sbn4::algo::max(ron, pn);
        if (pn > ron) std::memset(out_buf + ron, 0, (pn - ron) * sizeof(limb));
        (void)(add_len ? core::add_n(out_buf, out_buf, prod, add_len) : 0);
    }
    rn = strip(out_buf, nm);
    if (rn) std::memcpy(r, out_buf, rn * sizeof(limb));
    return ok_status();
}

[[gnu::always_inline]] inline void addmul_u128(u128_local &lo, uint64_t &hi, u128_local x, uint64_t c) noexcept {
    const u128_local p0 = u128_local(uint64_t(x)) * c;
    const u128_local p1 = u128_local(uint64_t(x >> 64)) * c;
    const u128_local low_sum = u128_local(uint64_t(lo)) + uint64_t(p0);
    const u128_local mid = u128_local(uint64_t(lo >> 64)) + uint64_t(p0 >> 64) + p1 + (low_sum >> 64);
    lo = (mid << 64) | uint64_t(low_sum);
    hi += uint64_t(mid >> 64);
}

[[gnu::always_inline]] inline void lincomb_mag192(u128_local &s_lo, uint64_t &s_hi, bool &raw_neg, int64_t f,
                                                u128_local x, int64_t g, u128_local y) noexcept {
    u128_local pos_lo = 0, neg_lo = 0;
    uint64_t pos_hi = 0, neg_hi = 0;
    if (f > 0) addmul_u128(pos_lo, pos_hi, x, uint64_t(f));
    else if (f < 0) addmul_u128(neg_lo, neg_hi, x, uint64_t(-f));
    if (g > 0) addmul_u128(pos_lo, pos_hi, y, uint64_t(g));
    else if (g < 0) addmul_u128(neg_lo, neg_hi, y, uint64_t(-g));
    raw_neg = (pos_hi < neg_hi) || (pos_hi == neg_hi && pos_lo < neg_lo);
    if (raw_neg) {
        const uint64_t bw = (neg_lo < pos_lo) ? 1ull : 0ull;
        s_lo = neg_lo - pos_lo;
        s_hi = neg_hi - pos_hi - bw;
    } else {
        const uint64_t bw = (pos_lo < neg_lo) ? 1ull : 0ull;
        s_lo = pos_lo - neg_lo;
        s_hi = pos_hi - neg_hi - bw;
    }
}

[[gnu::always_inline]] inline u128_local lincomb_ab_u128(bool &was_neg, int64_t f, u128_local a, int64_t g,
                                                          u128_local b) noexcept {
    u128_local s_lo = 0;
    uint64_t s_hi = 0;
    lincomb_mag192(s_lo, s_hi, was_neg, f, a, g, b);
    return (s_lo >> 30) | (u128_local(s_hi) << 98);
}

[[gnu::always_inline]] inline u128_local lincomb_u_u128(int64_t f, u128_local u, int64_t g, u128_local v, unsigned k,
                                                         bool flip_sign, u128_local M, uint64_t neg_m0_inv) noexcept {
    u128_local s_lo = 0;
    uint64_t s_hi = 0;
    bool raw_neg = false;
    lincomb_mag192(s_lo, s_hi, raw_neg, f, u, g, v);
    const bool is_neg = raw_neg ^ flip_sign;
    const uint64_t mask = (uint64_t(1) << k) - 1;
    const uint64_t q = (uint64_t(s_lo) * neg_m0_inv) & mask;
    addmul_u128(s_lo, s_hi, M, q);
    const uint64_t top = s_hi >> k;
    u128_local out = (s_lo >> k) | (u128_local(s_hi) << (128u - k));
    if (top || out >= M) out -= M;
    if (is_neg && out != 0) out = M - out;
    return out;
}

template <bool StopOnZero>
inline unsigned pornin_inner_steps(uint64_t &xa, uint64_t &xb, int64_t &f0, int64_t &g0, int64_t &f1,
                                   int64_t &g1) noexcept {
    if (xa == 0) {
        if constexpr (!StopOnZero) {
            f1 = int64_t(uint64_t(f1) << 30);
            g1 = int64_t(uint64_t(g1) << 30);
            return 30u;
        } else {
            return 0u;
        }
    }
    uint64_t uf0 = uint64_t(f0), ug0 = uint64_t(g0), uf1 = uint64_t(f1), ug1 = uint64_t(g1);
    const unsigned tz0 = unsigned(__builtin_ctzll(xa));
    const unsigned s0 = tz0 < 30u ? tz0 : 30u;
    xa >>= s0;
    uf1 <<= s0;
    ug1 <<= s0;
    unsigned rem = 30u - s0;
    while (rem > 0u) {
        // Both xa and xb are strictly positive and odd here.
        const uint64_t diff_ab = xa - xb;
        if (__builtin_expect(diff_ab == 0, 0)) {
            uf0 -= uf1;
            ug0 -= ug1;
            const unsigned s = StopOnZero ? 1u : rem;
            uf1 <<= s;
            ug1 <<= s;
            xa = 0;
            rem -= s;
            break;
        }
        const uint64_t diff_ba = xb - xa;
        const bool lt = xa < xb;
        const uint64_t diff = lt ? diff_ba : diff_ab;
        // ctz(xa - xb) == ctz(xb - xa) >= 1 (both odd, nonzero diff)
        const unsigned tz = unsigned(__builtin_ctzll(diff_ab));
        const unsigned s = tz < rem ? tz : rem;

        const uint64_t next_xb = lt ? xa : xb;
        const uint64_t next_xa = diff >> s;
        const uint64_t df01 = uf0 - uf1, df10 = uf1 - uf0;
        const uint64_t dg01 = ug0 - ug1, dg10 = ug1 - ug0;
        const uint64_t next_f0 = lt ? df10 : df01;
        const uint64_t next_g0 = lt ? dg10 : dg01;
        const uint64_t next_f1 = (lt ? uf0 : uf1) << s;
        const uint64_t next_g1 = (lt ? ug0 : ug1) << s;

        xa = next_xa, xb = next_xb;
        uf0 = next_f0, ug0 = next_g0, uf1 = next_f1, ug1 = next_g1;
        rem -= s;
    }
    f0 = int64_t(uf0), g0 = int64_t(ug0), f1 = int64_t(uf1), g1 = int64_t(ug1);
    return 30u - rem;
}

void invmod_pornin_u128(limb *r, size_t &rn, bool &invertible, const limb *a0, size_t a0n, const limb *m) noexcept {
    const u128_local M = (u128_local(m[1]) << 64) | m[0];
    u128_local A = ((a0n == 2 ? u128_local(a0[1]) : u128_local(0)) << 64) | a0[0];
    u128_local B = M;
    u128_local U = 1, V = 0;
    const uint64_t neg_m0_inv = limb(0) - core::binvert_limb(m[0]);

    while (A != 0) {
        const uint64_t hi_ab = uint64_t((A | B) >> 64);
        int64_t f0 = 1, g0 = 0, f1 = 0, g1 = 1;
        if (hi_ab != 0) {
            const unsigned bl = 128u - unsigned(__builtin_clzll(hi_ab));
            const unsigned shift = bl - 34;
            uint64_t xa = (uint64_t(A >> shift) << 30) | (uint64_t(A) & ((1ULL << 30) - 1));
            uint64_t xb = (uint64_t(B >> shift) << 30) | (uint64_t(B) & ((1ULL << 30) - 1));
            (void)pornin_inner_steps<false>(xa, xb, f0, g0, f1, g1);
            bool neg_a = false, neg_b = false;
            const u128_local A_new = lincomb_ab_u128(neg_a, f0, A, g0, B);
            const u128_local B_new = lincomb_ab_u128(neg_b, f1, A, g1, B);
            const u128_local U_new = lincomb_u_u128(f0, U, g0, V, 30, neg_a, M, neg_m0_inv);
            const u128_local V_new = lincomb_u_u128(f1, U, g1, V, 30, neg_b, M, neg_m0_inv);
            A = A_new, B = B_new, U = U_new, V = V_new;
        } else {
            uint64_t xa = uint64_t(A), xb = uint64_t(B);
            const unsigned k = pornin_inner_steps<true>(xa, xb, f0, g0, f1, g1);
            A = xa, B = xb;
            if (xa != 0) {
                const u128_local U_new = lincomb_u_u128(f0, U, g0, V, k, false, M, neg_m0_inv);
                const u128_local V_new = lincomb_u_u128(f1, U, g1, V, k, false, M, neg_m0_inv);
                U = U_new, V = V_new;
            } else {
                V = lincomb_u_u128(f1, U, g1, V, k, false, M, neg_m0_inv);
                break;
            }
        }
    }

    if (B == 1) {
        invertible = true;
        const uint64_t lo = uint64_t(V), hi = uint64_t(V >> 64);
        if (hi) {
            r[0] = lo, r[1] = hi, rn = 2;
        } else {
            r[0] = lo, rn = lo ? 1 : 0;
        }
    } else {
        invertible = false;
        rn = 0;
    }
}

status invmod_one(const exec &e, core::limb *r, size_t &rn, bool &invertible, const core::limb *a, size_t na,
                  const core::limb *m, size_t nm, const tuning &tu) noexcept {
    na = strip(a, na);
    nm = strip(m, nm);
    if (nm == 0) return status{code::unsupported, subject::domain, 0, 0, 0};
    if (nm == 1 && m[0] == 1) {
        invertible = true, rn = 0;
        return ok_status();
    }
    if (na == 0) {
        invertible = false, rn = 0;
        return ok_status();
    }
    if (nm == 1) {
        const limb a0 = na == 1 ? (a[0] % m[0]) : mod_1(a, na, m[0]);
        const limb inv = nt::invmod_u64(a0, m[0]);
        if (inv == 0) {
            invertible = false, rn = 0;
        } else {
            invertible = true, r[0] = inv, rn = 1;
        }
        return ok_status();
    }

    const size_t t = ctz_n(m, nm);
    if (t == bitlen_n(m, nm) - 1) {
        if (!(a[0] & 1)) {
            invertible = false, rn = 0;
            return ok_status();
        }
        const size_t k = nm;
        const unsigned threads = e.team.t ? e.team.width : 1u;
        const mul_rule rule{&tu, threads, false};
        const uint64_t need = take_limbs_bytes(k) + plan::binvert_bytes(k, sbn4::algo::min(na, k), rule);
        const size_t start_room = e.stack.room();
        if (k > 2 && start_room < need) return insufficient_mem(need, start_room);
        limb small_out[2]{};
        frame_scope sc(e.stack);
        limb *out_buf = (k <= 2) ? small_out : e.stack.take<limb>(k);
        if (k == 1) out_buf[0] = core::binvert_limb(a[0]);
        else plan::binvert(e, out_buf, a, na, k, rule);
        const size_t rem_bits = t % 64;
        if (rem_bits) out_buf[nm - 1] &= (limb(1) << rem_bits) - 1;
        rn = strip(out_buf, nm);
        if (rn) std::memcpy(r, out_buf, rn * sizeof(limb));
        invertible = true;
        return ok_status();
    }

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    if ((m[0] & 1) && nm == 2) {
        const bool need_red = cmp_limbs(a, na, m, 2) >= 0;
        const size_t red_need = need_red ? reduce_mod_bytes(na, 2, threads, tu) : 0;
        if (start_room < red_need) return insufficient_mem(red_need, start_room);
        limb a0[2]{};
        size_t a0n = 0;
        if (need_red) {
            const status rs = reduce_mod(e, a0, a0n, a, na, m, 2, tu);
            if (!rs.ok()) return propagate_insuff(rs, start_room, e);
        } else {
            a0n = na;
            std::memcpy(a0, a, na * sizeof(limb));
        }
        if (a0n == 0) {
            invertible = false, rn = 0;
            return ok_status();
        }
        if (a0n == 1 && a0[0] == 1) {
            invertible = true, r[0] = 1, rn = 1;
            return ok_status();
        }
        invmod_pornin_u128(r, rn, invertible, a0, a0n, m);
        return ok_status();
    }
    if (nm <= gcdext_small_max && na <= gcdext_small_max) {
        limb g[gcdext_small_max], x[gcdext_small_max];
        size_t gn = 0;
        signed_limbs sx{x, 0, false};
        const status st = gcdext_one(e, g, gn, &sx, nullptr, a, na, m, nm, tu);
        if (!st.ok()) return st;
        if (gn != 1 || g[0] != 1) {
            invertible = false, rn = 0;
            return ok_status();
        }
        if (sx.negative) {
            if (sx.n == 0) {
                std::memcpy(r, m, nm * sizeof(limb));
            } else if (sx.n < nm) {
                limb br = core::sub_n(r, m, x, sx.n);
                for (size_t i = sx.n; i < nm; ++i) {
                    const limb mi = m[i];
                    r[i] = mi - br;
                    br = mi < br ? 1 : 0;
                }
            } else {
                core::sub_n(r, m, x, nm);
            }
            rn = strip(r, nm);
        } else {
            const size_t xn = strip(x, sx.n);
            if (cmp_limbs(x, xn, m, nm) >= 0) return reduce_mod(e, r, rn, x, xn, m, nm, tu);
            rn = xn;
            if (rn) std::memcpy(r, x, rn * sizeof(limb));
        }
        invertible = true;
        return ok_status();
    }

    const size_t red_need = (cmp_limbs(a, na, m, nm) >= 0) ? reduce_mod_bytes(na, nm, threads, tu) : 0;
    gcd_plan gp{};
    status st = gcdext_query(nm, nm, gcdext_x, mul_limits{0, threads}, gp, tu);
    if (!st.ok()) return st;
    const uint64_t need = 4 * take_limbs_bytes(nm + 2) + sbn4::algo::max(uint64_t(red_need), gp.frame_bytes);
    if (start_room < need) return insufficient_mem(need, start_room);

    frame_scope sc(e.stack);
    limb *a0 = e.stack.take<limb>(nm);
    limb *g = e.stack.take<limb>(nm);
    limb *x = e.stack.take<limb>(nm + 1);
    limb *r_tmp = e.stack.take<limb>(nm);
    size_t a0n = 0;
    st = reduce_mod(e, a0, a0n, a, na, m, nm, tu);
    if (!st.ok()) return propagate_insuff(st, start_room, e);
    if (a0n == 0) {
        invertible = false, rn = 0;
        return ok_status();
    }
    signed_limbs sx{x, 0, false};
    size_t gn = 0;
    if (a0n == nm) {
        gn = gcdext_execute(gp, e, g, &sx, nullptr, a0, m, tu);
    } else {
        st = gcdext_one(e, g, gn, &sx, nullptr, a0, a0n, m, nm, tu);
        if (!st.ok()) return propagate_insuff(st, start_room, e);
    }
    if (gn != 1 || g[0] != 1) {
        invertible = false, rn = 0;
        return ok_status();
    }
    if (sx.negative) {
        if (sx.n < nm) std::memset(x + sx.n, 0, (nm - sx.n) * sizeof(limb));
        core::sub_n(r_tmp, m, x, nm);
        rn = strip(r_tmp, nm);
    } else {
        rn = strip(x, sx.n);
        if (rn) std::memcpy(r_tmp, x, rn * sizeof(limb));
    }
    if (rn) std::memcpy(r, r_tmp, rn * sizeof(limb));
    invertible = true;
    return ok_status();
}

status batch_inv_one(const exec &e, core::limb *out, const core::limb *in, size_t count, const core::limb *m, size_t nm,
                     bool &all_invertible, size_t &bad_index, core::limb *factor_out, size_t *factor_n,
                     const tuning &tu) noexcept {
    const size_t ms = strip(m, nm);
    if (ms == 0) return status{code::unsupported, subject::domain, 0, 0, 0};
    if (ms == 1 && m[0] == 1) {
        all_invertible = true;
        bad_index = count;
        if (count) std::memset(out, 0, count * nm * sizeof(limb));
        return ok_status();
    }
    if (count == 0) {
        all_invertible = true;
        bad_index = 0;
        return ok_status();
    }

    auto find_bad = [&](size_t &bad_out) noexcept -> status {
        const size_t sr = e.stack.room();
        for (size_t i = 0; i < count; ++i) {
            const limb *cur = in + i * nm;
            const size_t cn = strip(cur, ms);
            if (cn == 0) {
                bad_out = i;
                if (factor_out && factor_n) {
                    std::memcpy(factor_out, m, ms * sizeof(limb));
                    *factor_n = ms;
                }
                return ok_status();
            }
            limb tmp_g_small[16];
            limb *gptr = factor_out ? factor_out : (ms <= 16 ? tmp_g_small : e.stack.take<limb>(ms));
            size_t gn = 0;
            const status gst = gcd_one(e, gptr, gn, cur, cn, m, ms, tu);
            if (!gst.ok()) return propagate_insuff(gst, sr, e);
            if (gn > 1 || gptr[0] > 1) {
                bad_out = i;
                if (factor_n) *factor_n = gn;
                return ok_status();
            }
        }
        return ok_status();
    };

    if (count == 1) {
        bool inv = false;
        size_t rn = 0;
        limb tmp_small[16]{};
        const size_t start_room = e.stack.room();
        frame_scope sc(e.stack);
        limb *res = (ms <= 16) ? tmp_small : nullptr;
        if (!res) {
            if (start_room < take_limbs_bytes(ms)) {
                size_t dummy = 0;
                bool di = false;
                const status probe = invmod_one(e, out, dummy, di, in, strip(in, ms), m, ms, tu);
                if (probe.c == code::insufficient) return insufficient_mem(take_limbs_bytes(ms) + probe.needed, start_room);
                return insufficient_mem(take_limbs_bytes(ms) + 256, start_room);
            }
            res = e.stack.take<limb>(ms);
        }
        const status st = invmod_one(e, res, rn, inv, in, strip(in, ms), m, ms, tu);
        if (!st.ok()) return propagate_insuff(st, start_room, e);
        if (!inv) {
            all_invertible = false;
            return find_bad(bad_index);
        }
        std::memset(out, 0, nm * sizeof(limb));
        if (rn) std::memcpy(out, res, rn * sizeof(limb));
        all_invertible = true;
        bad_index = 1;
        return ok_status();
    }

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;

    if (m[0] & 1) {
        if (ms <= small_mont_max) {
            const limb inv_neg = limb(0) - core::binvert_limb(m[0]);
            const bool use_stack_p = count * ms <= 128;
            const uint64_t p_bytes = use_stack_p ? 0 : take_limbs_bytes(count * ms);
            if (!use_stack_p && start_room < p_bytes) return insufficient_mem(p_bytes, start_room);
            limb stack_p[128]{};
            frame_scope sc(e.stack);
            limb *P = use_stack_p ? stack_p : e.stack.take<limb>(count * ms);
            limb I_buf[small_mont_max]{}, next_I[small_mont_max]{}, cur_saved[small_mont_max]{};
            std::memcpy(P, in, ms * sizeof(limb));
            for (size_t i = 1; i < count; ++i) {
                core::mont::kernel::mul_cios(P + i * ms, P + (i - 1) * ms, in + i * nm, m, inv_neg, ms);
            }
            bool inv = false;
            size_t In = 0;
            const status ist =
                invmod_one(e, I_buf, In, inv, P + (count - 1) * ms, strip(P + (count - 1) * ms, ms), m, ms, tu);
            if (!ist.ok()) return propagate_insuff(ist, start_room, e);
            if (!inv) {
                all_invertible = false;
                return find_bad(bad_index);
            }
            for (size_t i = count - 1; i > 0; --i) {
                std::memcpy(cur_saved, in + i * nm, ms * sizeof(limb));
                core::mont::kernel::mul_cios(out + i * nm, I_buf, P + (i - 1) * ms, m, inv_neg, ms);
                if (nm > ms) std::memset(out + i * nm + ms, 0, (nm - ms) * sizeof(limb));
                core::mont::kernel::mul_cios(next_I, I_buf, cur_saved, m, inv_neg, ms);
                std::memcpy(I_buf, next_I, ms * sizeof(limb));
            }
            std::memcpy(out, I_buf, ms * sizeof(limb));
            if (nm > ms) std::memset(out + ms, 0, (nm - ms) * sizeof(limb));
            all_invertible = true;
            bad_index = count;
            return ok_status();
        }
        auto run_batch_big = [&](const exec &be, size_t err_room) noexcept -> status {
            gcd_plan gp{};
            status gst = gcdext_query(ms, ms, gcdext_x, mul_limits{0, threads}, gp, tu);
            if (!gst.ok()) return gst;
            const uint64_t need_sub = gp.frame_bytes + take_limbs_bytes(ms);
            frame_scope sc(be.stack);
            big_mont bm{};
            const status bs = bm.setup(be, m, ms, tu, /*need_r2=*/false, (count + 4) * ms, need_sub);
            if (!bs.ok()) return bs;
            limb *P = be.stack.take<limb>(count * ms);
            limb *I_buf = be.stack.take<limb>(ms);
            limb *next_I = be.stack.take<limb>(ms);
            limb *cur_saved = be.stack.take<limb>(ms);
            std::memcpy(P, in, ms * sizeof(limb));
            for (size_t i = 1; i < count; ++i) bm.mul(be, P + i * ms, P + (i - 1) * ms, in + i * nm);
            bool inv = false;
            size_t In = 0;
            const status ist =
                invmod_one(be, I_buf, In, inv, P + (count - 1) * ms, strip(P + (count - 1) * ms, ms), m, ms, tu);
            if (!ist.ok()) return propagate_insuff(ist, err_room, be);
            if (!inv) {
                all_invertible = false;
                return find_bad(bad_index);
            }
            if (In < ms) std::memset(I_buf + In, 0, (ms - In) * sizeof(limb));
            for (size_t i = count - 1; i > 0; --i) {
                std::memcpy(cur_saved, in + i * nm, ms * sizeof(limb));
                bm.mul(be, out + i * nm, I_buf, P + (i - 1) * ms);
                if (nm > ms) std::memset(out + i * nm + ms, 0, (nm - ms) * sizeof(limb));
                bm.mul(be, next_I, I_buf, cur_saved);
                std::memcpy(I_buf, next_I, ms * sizeof(limb));
            }
            std::memcpy(out, I_buf, ms * sizeof(limb));
            if (nm > ms) std::memset(out + ms, 0, (nm - ms) * sizeof(limb));
            all_invertible = true;
            bad_index = count;
            return ok_status();
        };
        return run_batch_big(e, start_room);
    }

    // Even modulus fallback
    mul_plan mp_e{};
    status mst = plan::mul_query(ms, ms, false, mul_limits{0, threads}, mp_e, tu);
    if (!mst.ok()) return mst;
    const size_t red_e = reduce_mod_bytes(2 * ms, ms, threads, tu);
    gcd_plan gp_e{};
    mst = gcdext_query(ms, ms, gcdext_x, mul_limits{0, threads}, gp_e, tu);
    if (!mst.ok() && ms > gcdext_small_max) return mst;
    const uint64_t even_need = take_limbs_bytes((count + 6) * ms) +
                               sbn4::algo::max({mp_e.frame_bytes, uint64_t(red_e), gp_e.frame_bytes});
    if (start_room < even_need) return insufficient_mem(even_need, start_room);

    frame_scope sc(e.stack);
    limb *P = e.stack.take<limb>(count * ms);
    limb *I_buf = e.stack.take<limb>(ms);
    limb *next_I = e.stack.take<limb>(ms);
    limb *cur_saved = e.stack.take<limb>(ms);
    limb *prod = e.stack.take<limb>(2 * ms);

    auto mul_mod_even = [&](limb *dst, const limb *x, const limb *y) noexcept -> status {
        const size_t xn = strip(x, ms), yn = strip(y, ms);
        if (xn == 0 || yn == 0) {
            std::memset(dst, 0, ms * sizeof(limb));
            return ok_status();
        }
        status st = plan::mul_call(e, prod, x, xn, y, yn, tu);
        if (!st.ok()) return st;
        size_t rn = 0;
        return reduce_mod(e, dst, rn, prod, xn + yn, m, ms, tu);
    };

    std::memcpy(P, in, ms * sizeof(limb));
    for (size_t i = 1; i < count; ++i) {
        const status st = mul_mod_even(P + i * ms, P + (i - 1) * ms, in + i * nm);
        if (!st.ok()) return propagate_insuff(st, start_room, e);
    }
    bool inv = false;
    size_t In = 0;
    const status ist =
        invmod_one(e, I_buf, In, inv, P + (count - 1) * ms, strip(P + (count - 1) * ms, ms), m, ms, tu);
    if (!ist.ok()) return propagate_insuff(ist, start_room, e);
    if (!inv) {
        all_invertible = false;
        return find_bad(bad_index);
    }
    if (In < ms) std::memset(I_buf + In, 0, (ms - In) * sizeof(limb));
    for (size_t i = count - 1; i > 0; --i) {
        std::memcpy(cur_saved, in + i * nm, ms * sizeof(limb));
        status st = mul_mod_even(out + i * nm, I_buf, P + (i - 1) * ms);
        if (!st.ok()) return propagate_insuff(st, start_room, e);
        if (nm > ms) std::memset(out + i * nm + ms, 0, (nm - ms) * sizeof(limb));
        st = mul_mod_even(next_I, I_buf, cur_saved);
        if (!st.ok()) return propagate_insuff(st, start_room, e);
        std::memcpy(I_buf, next_I, ms * sizeof(limb));
    }
    std::memcpy(out, I_buf, ms * sizeof(limb));
    if (nm > ms) std::memset(out + ms, 0, (nm - ms) * sizeof(limb));
    all_invertible = true;
    bad_index = count;
    return ok_status();
}

status crt_one(const exec &e, core::limb *r, size_t &rn, core::limb *M_out, size_t *Mn, bool &solvable,
               const core::limb *a, size_t na, bool a_neg, const core::limb *m, size_t nm, const core::limb *b,
               size_t nb, bool b_neg, const core::limb *n, size_t nn, const tuning &tu) noexcept {
    na = strip(a, na);
    nm = strip(m, nm);
    nb = strip(b, nb);
    nn = strip(n, nn);
    if (nm == 0 || nn == 0) return status{code::unsupported, subject::domain, 0, 0, 0};

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const size_t max_mn = sbn4::algo::max(nm, nn);

    if (na > gcdext_small_max || nb > gcdext_small_max || nm > gcdext_small_max || nn > gcdext_small_max) {
        gcd_plan gp{};
        status gst = gcdext_query(nm, nn, gcdext_x, mul_limits{0, threads}, gp, tu);
        if (!gst.ok()) return gst;
        div_plan dp{};
        status dst = div_query(nn + nm, max_mn, residue_want::remainder, mul_limits{0, threads}, dp, tu);
        if (!dst.ok()) return dst;
        mul_plan mp{};
        status mst = plan::mul_query(nm, nn, false, mul_limits{0, threads}, mp, tu);
        if (!mst.ok()) return mst;
        const size_t red_a = reduce_mod_bytes(na, nm, threads, tu);
        const size_t red_b = reduce_mod_bytes(nb, nn, threads, tu);
        const uint64_t work_b =
            sbn4::algo::max({gp.frame_bytes, dp.frame_bytes, mp.frame_bytes, uint64_t(red_a), uint64_t(red_b)});
        const uint64_t tot = take_limbs_bytes(10 * max_mn + 4 * (nm + nn) + 8) + work_b;
        if (start_room < tot) return insufficient_mem(tot, start_room);
    } else if (nm > 16 || nn > 16) {
        const size_t red_a = reduce_mod_bytes(na, nm, threads, tu);
        const size_t red_b = reduce_mod_bytes(nb, nn, threads, tu);
        mul_plan mp{};
        status mst = plan::mul_query(nm, nn, false, mul_limits{0, threads}, mp, tu);
        if (!mst.ok()) return mst;
        const uint64_t tot = take_limbs_bytes(10 * max_mn + 4 * (nm + nn) + 8) +
                             sbn4::algo::max({mp.frame_bytes, uint64_t(red_a), uint64_t(red_b)});
        if (start_room < tot) return insufficient_mem(tot, start_room);
    } else if (na > nm || nb > nn) {
        const size_t red_a = reduce_mod_bytes(na, nm, threads, tu);
        const size_t red_b = reduce_mod_bytes(nb, nn, threads, tu);
        const uint64_t need = take_limbs_bytes(128) + sbn4::algo::max(red_a, red_b);
        if ((red_a || red_b) && start_room < need) return insufficient_mem(need, start_room);
    }

    frame_scope sc(e.stack);
    limb small_buf[128]{};
    const bool use_small = (max_mn <= 8 && nm + nn <= 16);
    limb *buf = use_small ? small_buf : e.stack.take<limb>(8 * max_mn + 4 * (nm + nn) + 8);
    limb *a0 = buf;
    limb *b0 = a0 + nm;
    limb *g = b0 + nn;
    limb *u_raw = g + max_mn;
    limb *diff = u_raw + nn + 1;
    limb *n1 = diff + max_mn;
    limb *qdiff = n1 + nn;
    limb *rem = qdiff + max_mn + 1;
    limb *u1 = rem + max_mn;
    limb *prod = u1 + nn;
    limb *t_val = prod + nm + nn;
    limb *r_tmp = t_val + nn;
    limb *M_tmp = r_tmp + nm + nn;

    auto signed_mod = [&](limb *out, size_t &out_n, const limb *x, size_t nx, bool x_neg, const limb *mod,
                          size_t n_mod) noexcept -> status {
        const status rs = reduce_mod(e, out, out_n, x, nx, mod, n_mod, tu);
        if (!rs.ok()) return rs;
        if (x_neg && out_n > 0) {
            if (out_n < n_mod) std::memset(out + out_n, 0, (n_mod - out_n) * sizeof(limb));
            core::sub_n(out, mod, out, n_mod);
            out_n = strip(out, n_mod);
        }
        return ok_status();
    };

    size_t a0n = 0, b0n = 0;
    status st = signed_mod(a0, a0n, a, na, a_neg, m, nm);
    if (!st.ok()) return propagate_insuff(st, start_room, e);
    st = signed_mod(b0, b0n, b, nb, b_neg, n, nn);
    if (!st.ok()) return propagate_insuff(st, start_room, e);

    if (nm == 1 && m[0] == 1) {
        solvable = true;
        rn = b0n;
        if (rn) std::memcpy(r, b0, rn * sizeof(limb));
        if (M_out && Mn) std::memcpy(M_out, n, nn * sizeof(limb)), *Mn = nn;
        return ok_status();
    }
    if (nn == 1 && n[0] == 1) {
        solvable = true;
        rn = a0n;
        if (rn) std::memcpy(r, a0, rn * sizeof(limb));
        if (M_out && Mn) std::memcpy(M_out, m, nm * sizeof(limb)), *Mn = nm;
        return ok_status();
    }

    size_t gn = 0;
    signed_limbs sx{u_raw, 0, false};
    st = gcdext_one(e, g, gn, &sx, nullptr, m, nm, n, nn, tu);
    if (!st.ok()) return propagate_insuff(st, start_room, e);

    size_t un = strip(u_raw, sx.n);
    if (sx.negative && un > 0) {
        if (un < nn) std::memset(u_raw + un, 0, (nn - un) * sizeof(limb));
        core::sub_n(u_raw, n, u_raw, nn);
        un = strip(u_raw, nn);
    }

    const int cmp_ab = cmp_limbs(b0, b0n, a0, a0n);
    bool diff_neg = false;
    size_t diff_n = 0;
    if (cmp_ab > 0) {
        if (a0n < b0n) std::memset(a0 + a0n, 0, (b0n - a0n) * sizeof(limb));
        core::sub_n(diff, b0, a0, b0n);
        diff_n = strip(diff, b0n);
    } else if (cmp_ab < 0) {
        diff_neg = true;
        if (b0n < a0n) std::memset(b0 + b0n, 0, (a0n - b0n) * sizeof(limb));
        core::sub_n(diff, a0, b0, a0n);
        diff_n = strip(diff, a0n);
    }

    size_t n1n = 0;
    size_t tn = 0;
    if (gn == 1 && g[0] == 1) {
        std::memcpy(n1, n, nn * sizeof(limb));
        n1n = nn;
        if (diff_n > 0 && un > 0) {
            st = plan::mul_call(e, prod, diff, diff_n, u_raw, un, tu);
            if (!st.ok()) return propagate_insuff(st, start_room, e);
            st = reduce_mod(e, t_val, tn, prod, diff_n + un, n1, n1n, tu);
            if (!st.ok()) return propagate_insuff(st, start_room, e);
        }
    } else {
        size_t qdn = 0;
        if (diff_n > 0) {
            if (cmp_limbs(diff, diff_n, g, gn) < 0) {
                solvable = false, rn = 0;
                return ok_status();
            }
            if (gn == 1) {
                const limb r1 = divrem_1(qdiff, diff, diff_n, g[0]);
                if (r1 != 0) {
                    solvable = false, rn = 0;
                    return ok_status();
                }
                qdn = strip(qdiff, diff_n);
            } else {
                st = plan::fdiv_residue(e, qdiff, rem, diff, diff_n, g, gn, plan::residue_want::remainder, tu);
                if (!st.ok()) return propagate_insuff(st, start_room, e);
                if (!is_zero_n(rem, gn)) {
                    solvable = false, rn = 0;
                    return ok_status();
                }
                qdn = strip(qdiff, diff_n - gn + 1);
            }
        }
        if (gn == 1) {
            (void)divrem_1(n1, n, nn, g[0]);
            n1n = strip(n1, nn);
        } else {
            st = plan::fdiv_residue(e, n1, nullptr, n, nn, g, gn, plan::residue_want::exact, tu);
            if (!st.ok()) return propagate_insuff(st, start_room, e);
            n1n = strip(n1, nn - gn + 1);
        }
        if (!(n1n == 1 && n1[0] == 1) && qdn > 0 && un > 0) {
            size_t u1n = 0, q1n = 0;
            st = reduce_mod(e, u1, u1n, u_raw, un, n1, n1n, tu);
            if (!st.ok()) return propagate_insuff(st, start_room, e);
            st = reduce_mod(e, rem, q1n, qdiff, qdn, n1, n1n, tu);
            if (!st.ok()) return propagate_insuff(st, start_room, e);
            if (u1n > 0 && q1n > 0) {
                st = plan::mul_call(e, prod, rem, q1n, u1, u1n, tu);
                if (!st.ok()) return propagate_insuff(st, start_room, e);
                st = reduce_mod(e, t_val, tn, prod, q1n + u1n, n1, n1n, tu);
                if (!st.ok()) return propagate_insuff(st, start_room, e);
            }
        }
    }

    if (diff_neg && tn > 0) {
        if (tn < n1n) std::memset(t_val + tn, 0, (n1n - tn) * sizeof(limb));
        core::sub_n(t_val, n1, t_val, n1n);
        tn = strip(t_val, n1n);
    }

    size_t r_len = a0n;
    if (a0n) std::memcpy(r_tmp, a0, a0n * sizeof(limb));
    if (tn > 0) {
        st = plan::mul_call(e, prod, m, nm, t_val, tn, tu);
        if (!st.ok()) return propagate_insuff(st, start_room, e);
        const size_t pn = strip(prod, nm + tn);
        const size_t al = sbn4::algo::max(a0n, pn);
        if (a0n < al) std::memset(r_tmp + a0n, 0, (al - a0n) * sizeof(limb));
        if (pn < al) std::memset(prod + pn, 0, (al - pn) * sizeof(limb));
        const limb cy = al ? core::add_n(r_tmp, r_tmp, prod, al) : 0;
        r_len = al;
        if (cy) r_tmp[r_len++] = cy;
        r_len = strip(r_tmp, r_len);
    }

    if (M_out && Mn) {
        st = plan::mul_call(e, M_tmp, m, nm, n1, n1n, tu);
        if (!st.ok()) return propagate_insuff(st, start_room, e);
        const size_t M_len = strip(M_tmp, nm + n1n);
        std::memcpy(M_out, M_tmp, M_len * sizeof(limb));
        *Mn = M_len;
    }

    rn = r_len;
    if (rn) std::memcpy(r, r_tmp, rn * sizeof(limb));
    solvable = true;
    return ok_status();
}

#include "plan/mod_prime.inc"

#include "plan/mod_roots.inc"

}  // namespace sbn4::plan
