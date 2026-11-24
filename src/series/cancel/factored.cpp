// SPDX-License-Identifier: LGPL-3.0-or-later
// Upper-tree prime-factor cancellation (SieveDivExact, series/cancel/factored.hpp).
#include "series/cancel/factored.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "core/bdiv.hpp"
#include "nt/prime_sieve.hpp"
#include "nt/word.hpp"
#include "plan/div.hpp"
#include <cstring>

namespace sbn4::series {
namespace {

using core::limb;
using plan::take_bytes;
using u128 = unsigned __int128;

constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }

uint64_t mul_raw(const exec &e, limb *dst, const limb *a, uint64_t an,
                 const limb *b, uint64_t bn, const plan::mul_rule &rule) noexcept {
    if (!an || !bn) return 0;
    if (an == 1 && bn == 1) {
        const u128 prod = u128(a[0]) * b[0];
        dst[0] = limb(prod), dst[1] = limb(prod >> 64);
        return dst[1] ? 2 : (dst[0] ? 1 : 0);
    }
    const bool sq = (a == b && an == bn);
    const uint64_t hi = an >= bn ? an : bn, lo = an >= bn ? bn : an;
    if (e.stack.room(64) < plan::mul_need_of(hi, lo, sq, rule).frame) return 0;
    if (sq) plan::mul_by_rule(e, dst, a, an, a, an, true, rule);
    else if (an >= bn) plan::mul_by_rule(e, dst, a, an, b, bn, false, rule);
    else plan::mul_by_rule(e, dst, b, bn, a, an, false, rule);
    uint64_t rn = an + bn;
    while (rn > 1 && !dst[rn - 1]) --rn;
    return rn;
}

// Binary-counter product tree of 64-bit words -> integer in dst (returns limbs, or 0 if stack room is short).
uint64_t words_product(const exec &e, limb *dst, const uint64_t *words, uint64_t nw,
                       const plan::mul_rule &rule) noexcept {
    if (nw == 0) {
        dst[0] = 1;
        return 1;
    }
    if (nw == 1) {
        dst[0] = words[0];
        return 1;
    }
    frame_scope scope(e.stack);
    if (e.stack.room(64) < 2 * take_bytes((nw + 4) * sizeof(limb))) return 0;
    limb *buf = e.stack.take<limb>(nw + 4);
    limb *tmp = e.stack.take<limb>(nw + 4);
    struct run_t {
        uint64_t off, n;
        unsigned level;
    } st[64];
    unsigned sp = 0;
    uint64_t end = 0;

    auto merge_top = [&]() -> bool {
        const run_t x = st[sp - 2], y = st[sp - 1];
        const uint64_t rn = mul_raw(e, tmp, buf + x.off, x.n, buf + y.off, y.n, rule);
        if (!rn) return false;
        std::memcpy(buf + x.off, tmp, rn * 8);
        st[sp - 2] = {x.off, rn, x.level + 1};
        --sp;
        end = x.off + rn;
        return true;
    };

    for (uint64_t i = 0; i < nw; ++i) {
        buf[end] = words[i];
        st[sp++] = {end, 1, 0};
        ++end;
        while (sp >= 2 && st[sp - 1].level == st[sp - 2].level)
            if (!merge_top()) return 0;
    }
    while (sp >= 2)
        if (!merge_top()) return 0;
    const uint64_t rn = st[0].n;
    std::memcpy(dst, buf, rn * 8);
    return rn;
}

// Ping-pong bit-plane prime-swing expansion (returns 0 if stack room is short).
uint64_t expand_planes(const exec &e, limb *dst, uint64_t dst_room, const fac_pe *items, uint32_t n,
                       const plan::mul_rule &rule) noexcept {
    if (n == 0) {
        dst[0] = 1;
        return 1;
    }
    uint32_t max_e = 0;
    for (uint32_t i = 0; i < n; ++i)
        if (items[i].e > max_e) max_e = items[i].e;
    if (max_e == 0) {
        dst[0] = 1;
        return 1;
    }
    const int max_bit = 31 - __builtin_clz(max_e);
    frame_scope scope(e.stack);
    const uint64_t base_need = 2 * take_bytes((uint64_t(n) + 4) * sizeof(limb)) + take_bytes((dst_room + 4) * sizeof(limb));
    if (e.stack.room(64) < base_need) return 0;
    uint64_t *wbuf = e.stack.take<uint64_t>(n + 4);
    limb *plane = e.stack.take<limb>(n + 4);
    limb *alt = e.stack.take<limb>(dst_room + 4);
    limb *buf[2] = {dst, alt};
    unsigned cur = 0;
    uint64_t acc_n = 0;

    for (int b = max_bit; b >= 0; --b) {
        if (acc_n > 0) {
            acc_n = mul_raw(e, buf[cur ^ 1], buf[cur], acc_n, buf[cur], acc_n, rule);
            if (!acc_n) return 0;
            cur ^= 1;
        }
        uint64_t nw = 0;
        uint64_t w = 1;
        for (uint32_t i = 0; i < n; ++i) {
            if ((items[i].e >> b) & 1u) {
                uint64_t next;
                if (__builtin_mul_overflow(w, uint64_t(items[i].p), &next)) {
                    wbuf[nw++] = w;
                    w = items[i].p;
                } else {
                    w = next;
                }
            }
        }
        if (w != 1) wbuf[nw++] = w;
        if (nw > 0) {
            const uint64_t pn = words_product(e, plane, wbuf, nw, rule);
            if (!pn) return 0;
            if (acc_n == 0) {
                std::memcpy(buf[cur], plane, pn * 8);
                acc_n = pn;
            } else {
                acc_n = mul_raw(e, buf[cur ^ 1], buf[cur], acc_n, plane, pn, rule);
                if (!acc_n) return 0;
                cur ^= 1;
            }
        }
    }
    if (acc_n == 0) {
        dst[0] = 1;
        return 1;
    }
    if (cur != 0) std::memcpy(dst, buf[cur], acc_n * 8);
    return acc_n;
}

uint32_t prog_sb_cap_for(uint32_t nf) noexcept {
    uint32_t cap = 16384;
    // Keep slot_hits <= ~12 MiB per worker (gives 16384 on <=12 forms, 8192 on 22-form zeta3)
    while (cap > 2048 &&
           uint64_t(cap >> fac_prog_cursor::slot_shift) * (6u * 512u * nf + 64u) * sizeof(fac_med_hit) > (12u << 20))
        cap >>= 1;
    return cap;
}

void prog_reset_hits(const uint32_t *m_arr, const uint32_t *roots, uint32_t nprogs, uint32_t nf,
                     uint64_t from, uint32_t *nh) noexcept {
    for (uint32_t k = 0; k < nprogs; ++k) {
        const uint32_t m = m_arr[k];
        const uint64_t fm = from % m;
        const uint32_t *rt = roots + uint64_t(k) * nf;
        uint32_t *out = nh + uint64_t(k) * nf;
        for (uint32_t f = 0; f < nf; ++f) {
            const uint32_t r = rt[f];
            out[f] = r == UINT32_MAX ? UINT32_MAX : uint32_t(r >= fm ? r - fm : uint64_t(m) - fm + r);
        }
    }
}

void prog_refill_superblock(const fac_forms &ff, const fac_prog_table &pt, fac_prog_cursor &cur,
                            uint64_t a, uint64_t b) noexcept {
    const uint32_t len = uint32_t(b - a);
    const uint32_t nf = pt.nforms;
    cur.sb_a = a, cur.sb_b = b;

    if (cur.med_pos != a) {
        prog_reset_hits(pt.med_m, pt.med_roots, pt.nmed_progs, nf, a, cur.med_next);
        cur.med_pos = a;
    }

    const uint32_t active_slots = (len + (1u << fac_prog_cursor::slot_shift) - 1) >> fac_prog_cursor::slot_shift;
    for (uint32_t s = 0; s < active_slots; ++s) cur.slot_count[s] = 0;

    // Cofactor-free progression scatter: zero cofactor array, zero divides.
    const uint32_t nmp = pt.nmed_progs;
    for (uint32_t k = 0; k < nmp; ++k) {
        const uint32_t p = pt.med_p[k], m = pt.med_m[k];
        uint32_t *nh = cur.med_next + uint64_t(k) * nf;
        for (uint32_t f = 0; f < nf; ++f) {
            uint32_t j = nh[f];
            if (j >= len) {
                if (j != UINT32_MAX) nh[f] = j - len;
                continue;
            }
            const uint8_t pq = ff.pq[f], pr = ff.pr[f];
            do {
                const uint32_t s = j >> fac_prog_cursor::slot_shift;
                const uint32_t pos = cur.slot_count[s]++;
                SBN4_INVARIANT(pos < cur.slot_hit_cap, "factored prog: superblock slot_hit_cap");
                cur.slot_hits[uint64_t(s) * cur.slot_hit_cap + pos] = {p, uint16_t(j), pq, pr};
                j += m;
            } while (j < len);
            nh[f] = j - len;
        }
    }
    cur.med_pos = b;
}

}  // namespace

bool fac_forms_query(const series_facts &F, uint64_t k0, uint64_t k1, uint64_t &max_val,
                     uint64_t &max_cancel_p, fac_forms &ff) noexcept {
    std::memset(&ff, 0, sizeof ff);
    const series_term &t = F.term;
    if (!series_cancels(F) || k1 <= k0) return false;

    max_val = 2;
    auto add_form = [&](const linear_factor &f, bool is_q) -> bool {
        const uint64_t ab = f.beta < 0 ? uint64_t(-(f.beta + 1)) + 1 : uint64_t(f.beta);
        if (sbn4::algo::gcd(f.alpha, ab) != 1) return false;
        if (f.alpha > (uint64_t(1) << 62) / sbn4::algo::max<uint64_t>(k1, 1)) return false;
        const u128 v = u128(f.alpha) * (k1 - 1) + (f.beta > 0 ? uint64_t(f.beta) : 0);
        if (v >= (u128(1) << 62)) return false;
        if (uint64_t(v) > max_val) max_val = uint64_t(v);

        uint32_t i = 0;
        while (i < ff.nforms && !(ff.alpha[i] == f.alpha && ff.beta[i] == f.beta)) ++i;
        if (i == ff.nforms) {
            if (ff.nforms >= fac_forms::max_f) return false;
            ff.alpha[i] = f.alpha, ff.beta[i] = f.beta, ++ff.nforms;
        }
        const uint32_t sum = uint32_t(is_q ? ff.pq[i] : ff.pr[i]) + f.power;
        if (sum > 255) return false;
        if (is_q) ff.pq[i] = uint8_t(sum);
        else ff.pr[i] = uint8_t(sum);
        return true;
    };

    for (unsigned i = 0; i < t.Q.nf; ++i)
        if (!add_form(t.Q.f[i], true)) return false;
    for (unsigned i = 0; i < t.R.nf; ++i)
        if (!add_form(t.R.f[i], false)) return false;

    for (uint32_t i = 0; i < ff.nforms; ++i) {
        if (ff.pq[i]) ff.q_idx[ff.nq++] = uint8_t(i);
        if (ff.pr[i]) ff.r_idx[ff.nr++] = uint8_t(i);
    }

    max_cancel_p = fac_block_cancel_bound(F, ff, k0, k1);

    auto parse_const = [&](const struct product &X, fac_pe *cp, uint32_t &ncp) {
        for (unsigned i = 0; i < X.nc; ++i)
            if (X.c[i].p > 2 && !X.c[i].unfactored && X.c[i].p <= UINT32_MAX)
                cp[ncp++] = {uint32_t(X.c[i].p), X.c[i].e};
        sbn4::algo::sort(cp, cp + ncp, [](fac_pe a, fac_pe b) { return a.p < b.p; });
    };
    parse_const(t.Q, ff.qconst, ff.nqc);
    parse_const(t.R, ff.rconst, ff.nrc);
    return true;
}

uint64_t fac_block_cancel_bound(const series_facts &F, const fac_forms &ff, uint64_t block_A, uint64_t block_B) noexcept {
    if (block_B <= block_A + 1) return 2;
    const series_term &t = F.term;
    uint64_t max_q = 2, max_r = 2;
    for (uint32_t ii = 0; ii < ff.nq; ++ii) {
        const uint32_t i = ff.q_idx[ii];
        const uint64_t v = uint64_t(u128(ff.alpha[i]) * (block_B - 1) + (ff.beta[i] > 0 ? uint64_t(ff.beta[i]) : 0));
        if (v > max_q) max_q = v;
    }
    for (uint32_t ii = 0; ii < ff.nr; ++ii) {
        const uint32_t i = ff.r_idx[ii];
        const uint64_t v = uint64_t(u128(ff.alpha[i]) * (block_B - 1) + (ff.beta[i] > 0 ? uint64_t(ff.beta[i]) : 0));
        if (v > max_r) max_r = v;
    }
    for (unsigned i = 0; i < t.Q.nc; ++i)
        if (t.Q.c[i].p > 2 && !t.Q.c[i].unfactored && t.Q.c[i].p > max_q) max_q = t.Q.c[i].p;
    for (unsigned i = 0; i < t.R.nc; ++i)
        if (t.R.c[i].p > 2 && !t.R.c[i].unfactored && t.R.c[i].p > max_r) max_r = t.R.c[i].p;
    const uint64_t side_min = sbn4::algo::min(max_q, max_r);

    __int128 res_b = 2;
    bool open = false;
    const __int128 dmax = __int128(block_B - block_A - 1);
    for (uint32_t ii = 0; ii < ff.nq; ++ii) {
        const uint32_t i = ff.q_idx[ii];
        for (uint32_t jj = 0; jj < ff.nr; ++jj) {
            const uint32_t j = ff.r_idx[jj];
            const __int128 a = ff.alpha[i], b = ff.beta[i], c = ff.alpha[j], e = ff.beta[j];
            const __int128 s = a * c, r = b * c - a * e, x1 = s + r, x2 = s * dmax + r;
            if (((x1 <= 0 && x2 >= 0) || (x1 >= 0 && x2 <= 0)) && r % s == 0 && -r / s >= 1 && -r / s <= dmax) open = true;
            const __int128 ax1 = x1 < 0 ? -x1 : x1, ax2 = x2 < 0 ? -x2 : x2;
            if (ax1 > res_b) res_b = ax1;
            if (ax2 > res_b) res_b = ax2;
        }
    }
    for (unsigned i = 0; i < t.Q.nc; ++i)
        if (t.Q.c[i].p > 2 && !t.Q.c[i].unfactored && __int128(t.Q.c[i].p) > res_b) res_b = t.Q.c[i].p;
    for (unsigned i = 0; i < t.R.nc; ++i)
        if (t.R.c[i].p > 2 && !t.R.c[i].unfactored && __int128(t.R.c[i].p) > res_b) res_b = t.R.c[i].p;

    uint64_t out = side_min;
    if (!open && res_b < __int128(out)) out = uint64_t(res_b);
    if (out > UINT32_MAX) out = UINT32_MAX;
    return out;
}

uint32_t fac_prog_list_cap(const fac_forms &ff, uint32_t nprimes, uint64_t max_cancel_p, bool is_q) noexcept {
    const uint32_t side_nc = is_q ? ff.nqc : ff.nrc;
    const uint64_t lim = sbn4::algo::min<uint64_t>(max_cancel_p, fac_prog_pmax);
    const uint64_t by_p = nt::prime_count_upper(lim) + side_nc + 16;
    return uint32_t(sbn4::algo::min<uint64_t>(uint64_t(nprimes) + side_nc + 16, by_p));
}

uint64_t fac_prog_table_bytes(const fac_forms &ff, uint64_t max_val, uint64_t max_cancel_p, uint32_t p_cap,
                              fac_prog_counts &out) noexcept {
    std::memset(&out, 0, sizeof out);
    const uint32_t lim_cap = sbn4::algo::min(p_cap, fac_prog_pmax);
    const uint32_t p_lim = uint32_t(sbn4::algo::min<uint64_t>(max_cancel_p, lim_cap));
    if (p_lim < 3) return 64;
    const uint64_t m_cap = sbn4::algo::min<uint64_t>(max_val, (uint64_t(1) << 31) - 1);
    const uint32_t half = p_lim / 2 + 1;
    uint8_t comp[(fac_prog_pmax / 2 + 8) / 8];
    std::memset(comp, 0, (half + 7) / 8);
    auto is_comp = [&](uint32_t i) -> bool { return (comp[i >> 3] >> (i & 7)) & 1u; };
    auto set_comp = [&](uint32_t i) { comp[i >> 3] |= uint8_t(1u << (i & 7)); };

    uint32_t np = 0, nsp = 0, nsprog = 0, nmprog = 0;
    for (uint32_t i = 1; i < half; ++i) {
        if (is_comp(i)) continue;
        const uint32_t p = 2 * i + 1;
        ++np;
        if (uint64_t(p) * p <= p_lim)
            for (uint32_t j = (p * p) / 2; j < half; j += p) set_comp(j);
        if (p <= fac_small_prime_max) ++nsp;
        for (uint64_t m = p; m <= m_cap; m *= p) {
            if (m <= fac_small_prime_max) ++nsprog;
            else ++nmprog;
        }
    }
    out = {p_lim, np, nsp, nsprog, nmprog};
    const uint32_t nf = ff.nforms;
    const uint32_t shalf = fac_small_prime_max / 2 + 1;
    return align64(uint64_t(nsp) * 4) +
           align64(uint64_t(nsprog) * 2) +
           align64(uint64_t(nsprog) * 4) +
           align64(uint64_t(nsprog) * 4) +
           align64(uint64_t(nsprog) * nf * 4) +
           align64(uint64_t(nmprog) * 4) +
           align64(uint64_t(nmprog) * 4) +
           align64(uint64_t(nmprog) * nf * 4) +
           align64(uint64_t(shalf) * 2) + 256;
}

void fac_prog_table_build(const fac_forms &ff, uint64_t max_val, uint64_t max_cancel_p, uint32_t p_cap,
                          frame &fr, fac_prog_table &pt) noexcept {
    std::memset(&pt, 0, sizeof pt);
    fac_prog_counts pc{};
    (void)fac_prog_table_bytes(ff, max_val, max_cancel_p, p_cap, pc);
    if (pc.p_lim < 3) return;
    const uint64_t m_cap = sbn4::algo::min<uint64_t>(max_val, (uint64_t(1) << 31) - 1);
    const uint32_t nf = ff.nforms;
    pt.p_lim = pc.p_lim, pt.nforms = nf, pt.nprimes = pc.nprimes;
    pt.nsmall_primes = pc.nsmall_primes, pt.nsmall_progs = pc.nsmall_progs, pt.nmed_progs = pc.nmed_progs;

    const uint32_t shalf = fac_small_prime_max / 2 + 1;
    pt.small_prime = pc.nsmall_primes ? fr.take<uint32_t>(pc.nsmall_primes) : nullptr;
    pt.sp_pidx = pc.nsmall_progs ? fr.take<uint16_t>(pc.nsmall_progs) : nullptr;
    pt.sp_m = pc.nsmall_progs ? fr.take<uint32_t>(pc.nsmall_progs) : nullptr;
    pt.sp_recip = pc.nsmall_progs ? fr.take<uint32_t>(pc.nsmall_progs) : nullptr;
    pt.sp_roots = pc.nsmall_progs ? fr.take<uint32_t>(uint64_t(pc.nsmall_progs) * nf) : nullptr;
    pt.med_p = pc.nmed_progs ? fr.take<uint32_t>(pc.nmed_progs) : nullptr;
    pt.med_m = pc.nmed_progs ? fr.take<uint32_t>(pc.nmed_progs) : nullptr;
    pt.med_roots = pc.nmed_progs ? fr.take<uint32_t>(uint64_t(pc.nmed_progs) * nf) : nullptr;
    pt.p2small = fr.take<uint16_t>(shalf);
    std::memset(pt.p2small, 0xff, size_t(shalf) * 2);

    // Deduplicate alpha values across forms & precompute O(1) modular-inverse tables for alpha <= 64.
    uint64_t uniq_al[fac_forms::max_f];
    uint8_t al_small[fac_forms::max_f];
    uint8_t al_inv_c[fac_forms::max_f][64];
    uint64_t al_div_mul[fac_forms::max_f];
    uint8_t form_al_idx[fac_forms::max_f];
    uint32_t nal = 0;
    for (uint32_t f = 0; f < nf; ++f) {
        uint32_t aidx = 0;
        while (aidx < nal && uniq_al[aidx] != ff.alpha[f]) ++aidx;
        if (aidx == nal) {
            const uint64_t al = ff.alpha[f];
            uniq_al[nal] = al;
            al_small[nal] = (al >= 2 && al <= 64) ? 1 : 0;
            if (al_small[nal]) {
                for (uint64_t r = 1; r < al; ++r) {
                    if (sbn4::algo::gcd(r, al) == 1) {
                        const uint64_t c = ((al - 1) * nt::invmod(r, al)) % al;
                        al_inv_c[nal][r] = uint8_t(c);
                    } else {
                        al_inv_c[nal][r] = 0;
                    }
                }
                al_div_mul[nal] = (~uint64_t(0)) / al + 1;
            }
            ++nal;
        }
        form_al_idx[f] = uint8_t(aidx);
    }

    const uint32_t half = pc.p_lim / 2 + 1;
    uint8_t comp[(fac_prog_pmax / 2 + 8) / 8];
    std::memset(comp, 0, (half + 7) / 8);
    auto is_comp = [&](uint32_t i) -> bool { return (comp[i >> 3] >> (i & 7)) & 1u; };
    auto set_comp = [&](uint32_t i) { comp[i >> 3] |= uint8_t(1u << (i & 7)); };

    auto mul_small_mod = [](uint64_t ia, uint64_t k, uint32_t m) noexcept -> uint32_t {
        uint64_t r = 0, a = ia;
        for (; k; k >>= 1) {
            if (k & 1u) {
                r += a;
                if (r >= m) r -= m;
            }
            a += a;
            if (a >= m) a -= m;
        }
        return uint32_t(r);
    };

    auto fill_roots = [&](uint32_t p, uint32_t m, uint32_t *rt) {
        uint64_t inv_al[fac_forms::max_f];
        for (uint32_t a = 0; a < nal; ++a) {
            const uint64_t al = uniq_al[a];
            if (al % p == 0) {
                inv_al[a] = UINT64_MAX;
            } else if (al == 1) {
                inv_al[a] = 1;
            } else if (al_small[a]) {
                const uint32_t r = m % uint32_t(al);
                const uint64_t c = al_inv_c[a][r];
                const uint64_t num = c * uint64_t(m) + 1;
                inv_al[a] = uint64_t((u128(num) * al_div_mul[a]) >> 64);
            } else {
                inv_al[a] = nt::invmod(al % m, m);
            }
        }
        for (uint32_t f = 0; f < nf; ++f) {
            const uint64_t ia = inv_al[form_al_idx[f]];
            if (ia == UINT64_MAX) {
                rt[f] = UINT32_MAX;
            } else {
                const int64_t be = ff.beta[f];
                if (be == 0) {
                    rt[f] = 0;
                } else if (be < 0 && -be <= 64) {
                    rt[f] = mul_small_mod(ia, uint64_t(-be), m);
                } else if (be > 0 && be <= 64) {
                    const uint32_t pos = mul_small_mod(ia, uint64_t(be), m);
                    rt[f] = pos ? m - pos : 0;
                } else {
                    const uint64_t bm = nt::smod(be, m);
                    const uint64_t neg_b = bm ? uint64_t(m) - bm : 0;
                    rt[f] = uint32_t((neg_b * ia) % m);
                }
            }
        }
    };

    uint32_t spi = 0, sk = 0, mk = 0;
    for (uint32_t i = 1; i < half; ++i) {
        if (is_comp(i)) continue;
        const uint32_t p = 2 * i + 1;
        if (uint64_t(p) * p <= pc.p_lim)
            for (uint32_t j = (p * p) / 2; j < half; j += p) set_comp(j);
        uint16_t pidx = 0xffffu;
        if (p <= fac_small_prime_max) {
            pidx = uint16_t(spi++);
            pt.small_prime[pidx] = p;
            pt.p2small[i] = pidx;
        }
        for (uint64_t m = p; m <= m_cap; m *= p) {
            if (m <= fac_small_prime_max) {
                pt.sp_pidx[sk] = pidx;
                pt.sp_m[sk] = uint32_t(m);
                // ceil(2^32 / m): exact floor(x / m) for all m <= 1500 and x <= 2,865,221
                pt.sp_recip[sk] = uint32_t(((uint64_t(1) << 32) + m - 1) / m);
                fill_roots(p, uint32_t(m), pt.sp_roots + uint64_t(sk) * nf);
                ++sk;
            } else {
                pt.med_p[mk] = p;
                pt.med_m[mk] = uint32_t(m);
                fill_roots(p, uint32_t(m), pt.med_roots + uint64_t(mk) * nf);
                ++mk;
            }
        }
    }
}

uint32_t fac_prog_sb_cap(uint32_t nforms) noexcept { return prog_sb_cap_for(nforms); }

uint64_t fac_prog_cursor_bytes(const fac_forms &ff, const fac_prog_counts &pc) noexcept {
    const uint32_t nf = ff.nforms;
    const uint32_t cap = prog_sb_cap_for(nf);
    const uint32_t nslots = cap >> fac_prog_cursor::slot_shift;
    const uint32_t slot_cap = 6u * (1u << fac_prog_cursor::slot_shift) * nf + 64;
    return align64(uint64_t(pc.nsmall_progs) * nf * 4) +
           align64(uint64_t(pc.nmed_progs) * nf * 4) +
           align64(uint64_t(nslots) * slot_cap * sizeof(fac_med_hit)) + 256;
}

void fac_prog_cursor_init(const fac_prog_table &pt, uint64_t from, frame &fr, fac_prog_cursor &cur) noexcept {
    std::memset(&cur, 0, sizeof cur);
    const uint32_t nf = pt.nforms;
    cur.sb_cap = prog_sb_cap_for(nf);
    cur.nslots = cur.sb_cap >> fac_prog_cursor::slot_shift;
    cur.slot_hit_cap = 6u * (1u << fac_prog_cursor::slot_shift) * nf + 64;
    cur.sb_a = cur.sb_b = from;
    cur.small_pos = cur.med_pos = from;
    cur.small_next = pt.nsmall_progs ? fr.take<uint32_t>(uint64_t(pt.nsmall_progs) * nf) : nullptr;
    cur.med_next = pt.nmed_progs ? fr.take<uint32_t>(uint64_t(pt.nmed_progs) * nf) : nullptr;
    cur.slot_hits = fr.take<fac_med_hit>(uint64_t(cur.nslots) * cur.slot_hit_cap);
    if (pt.nsmall_progs) prog_reset_hits(pt.sp_m, pt.sp_roots, pt.nsmall_progs, nf, from, cur.small_next);
    if (pt.nmed_progs) prog_reset_hits(pt.med_m, pt.med_roots, pt.nmed_progs, nf, from, cur.med_next);
}

uint64_t fac_prog_leaf_scratch_bytes(const fac_forms &ff, uint32_t nsmall_primes, uint64_t leaf_len) noexcept {
    const uint32_t med_cap = 6u * (uint32_t(leaf_len) + 1) * ff.nforms + 64;
    return align64(uint64_t(nsmall_primes + 1) * 12) +
           align64(uint64_t(med_cap) * 2 * sizeof(fac_med_hit)) + 512;
}

void fac_sieve_leaf_prog(const series_facts &F, const fac_forms &ff, const fac_prog_table &pt, fac_prog_cursor &cur,
                         uint64_t block_B, uint64_t max_cancel_p,
                         uint64_t l0, uint64_t l1, bool want_u, bool want_d,
                         const cancel_plan *cp, const uint32_t *g_lane, const exec &e,
                         fac_pe *fu_buf, uint32_t fu_cap, fac_list &out_fu,
                         fac_pe *fd_buf, uint32_t fd_cap, fac_list &out_fd) noexcept {
    frame_scope scope(e.stack);
    const uint64_t f0 = sbn4::algo::min(sbn4::algo::max(l0, F.factored), l1);
    const uint32_t nterms = uint32_t(l1 - f0);
    const uint32_t nf = pt.nforms;
    const uint32_t nsp = pt.nsmall_primes;
    const uint64_t p_cap = sbn4::algo::min<uint64_t>(max_cancel_p, pt.p_lim);

    if (nterms > 0 && pt.nmed_progs && (f0 < cur.sb_a || l1 > cur.sb_b)) {
        const uint64_t sb_end = sbn4::algo::min(f0 + cur.sb_cap, block_B);
        prog_refill_superblock(ff, pt, cur, f0, sb_end);
    }

    uint32_t *eq_s = e.stack.take<uint32_t>(nsp + 1);
    uint32_t *er_s = e.stack.take<uint32_t>(nsp + 1);
    std::memset(eq_s, 0, size_t(nsp) * 4);
    std::memset(er_s, 0, size_t(nsp) * 4);

    // 1. O(1) progression counting for small moduli (m <= 1500)
    if (nterms > 0 && pt.nsmall_progs) {
        if (cur.small_pos != f0) {
            prog_reset_hits(pt.sp_m, pt.sp_roots, pt.nsmall_progs, nf, f0, cur.small_next);
            cur.small_pos = f0;
        }
        const uint32_t nsk = pt.nsmall_progs;
        for (uint32_t k = 0; k < nsk; ++k) {
            const uint32_t m = pt.sp_m[k];
            const uint32_t recip = pt.sp_recip[k];
            const uint32_t pidx = pt.sp_pidx[k];
            uint32_t *nh = cur.small_next + uint64_t(k) * nf;
            uint32_t eq = 0, er = 0;
            for (uint32_t f = 0; f < nf; ++f) {
                const uint32_t j = nh[f];
                if (j >= nterms) {
                    if (j != UINT32_MAX) nh[f] = j - nterms;
                    continue;
                }
                uint32_t cnt;
                if (m >= nterms) {
                    cnt = 1;
                    nh[f] = j + m - nterms;
                } else {
                    cnt = 1u + uint32_t((uint64_t(nterms - 1u - j) * recip) >> 32);
                    nh[f] = j + cnt * m - nterms;
                }
                eq += cnt * ff.pq[f];
                er += cnt * ff.pr[f];
            }
            eq_s[pidx] += eq;
            er_s[pidx] += er;
        }
        cur.small_pos = l1;
    }

    // 2. Gather medium-modulus hits (m > 1500) from superblock slots
    const uint32_t med_cap = 6u * (nterms + 1) * nf + 64;
    fac_pe *med_u = (nterms > 0 && pt.nmed_progs && want_u) ? e.stack.take<fac_pe>(med_cap) : nullptr;
    fac_pe *med_d = (nterms > 0 && pt.nmed_progs && want_d) ? e.stack.take<fac_pe>(med_cap) : nullptr;
    uint32_t nmu = 0, nmd = 0;

    if (nterms > 0 && pt.nmed_progs) {
        const uint32_t sb_off = uint32_t(f0 - cur.sb_a);
        const uint32_t j_lo = sb_off, j_hi = sb_off + nterms;
        const uint32_t s_lo = j_lo >> fac_prog_cursor::slot_shift;
        const uint32_t s_hi = (j_hi - 1) >> fac_prog_cursor::slot_shift;

        auto emit = [&](const fac_med_hit &h) {
            if (h.j < j_lo || h.j >= j_hi || h.p > p_cap) return;
            if (h.p <= fac_small_prime_max) {
                const uint16_t pidx = pt.p2small[h.p >> 1];
                eq_s[pidx] += h.eq;
                er_s[pidx] += h.er;
                return;
            }
            if (h.er && want_u) {
                if (nmu && med_u[nmu - 1].p == h.p) med_u[nmu - 1].e += h.er;
                else med_u[nmu++] = {h.p, h.er};
            }
            if (h.eq && want_d) {
                if (nmd && med_d[nmd - 1].p == h.p) med_d[nmd - 1].e += h.eq;
                else med_d[nmd++] = {h.p, h.eq};
            }
        };
        if (s_lo == s_hi) {
            const fac_med_hit *hits = cur.slot_hits + uint64_t(s_lo) * cur.slot_hit_cap;
            const uint32_t cnt = cur.slot_count[s_lo];
            for (uint32_t i = 0; i < cnt; ++i) emit(hits[i]);
        } else if (s_hi == s_lo + 1) {
            const fac_med_hit *h0 = cur.slot_hits + uint64_t(s_lo) * cur.slot_hit_cap;
            const fac_med_hit *h1 = cur.slot_hits + uint64_t(s_hi) * cur.slot_hit_cap;
            const uint32_t c0 = cur.slot_count[s_lo], c1 = cur.slot_count[s_hi];
            uint32_t i0 = 0, i1 = 0;
            while (i0 < c0 && i1 < c1) emit(h0[i0].p <= h1[i1].p ? h0[i0++] : h1[i1++]);
            while (i0 < c0) emit(h0[i0++]);
            while (i1 < c1) emit(h1[i1++]);
        } else {
            const uint32_t ns_ = s_hi - s_lo + 1;
            uint32_t idx[fac_prog_cursor::max_slots] = {};
            const fac_med_hit *ptr[fac_prog_cursor::max_slots];
            uint32_t cnt[fac_prog_cursor::max_slots];
            for (uint32_t k = 0; k < ns_; ++k) {
                ptr[k] = cur.slot_hits + uint64_t(s_lo + k) * cur.slot_hit_cap;
                cnt[k] = cur.slot_count[s_lo + k];
            }
            for (;;) {
                uint32_t best_k = ns_, best_p = UINT32_MAX;
                for (uint32_t k = 0; k < ns_; ++k) {
                    if (idx[k] < cnt[k] && ptr[k][idx[k]].p < best_p) {
                        best_p = ptr[k][idx[k]].p;
                        best_k = k;
                    }
                }
                if (best_k == ns_) break;
                emit(ptr[best_k][idx[best_k]++]);
            }
        }
    }

    // Add constant primes <= 1500
    uint32_t qci = 0, rci = 0;
    while (qci < ff.nqc && ff.qconst[qci].p <= fac_small_prime_max) {
        const uint32_t p = ff.qconst[qci].p, e_ = ff.qconst[qci].e * nterms;
        ++qci;
        const uint16_t pidx = pt.p2small[p >> 1];
        if (pidx != 0xffffu) eq_s[pidx] += e_;
    }
    while (rci < ff.nrc && ff.rconst[rci].p <= fac_small_prime_max) {
        const uint32_t p = ff.rconst[rci].p, e_ = ff.rconst[rci].e * nterms;
        ++rci;
        const uint16_t pidx = pt.p2small[p >> 1];
        if (pidx != 0xffffu) er_s[pidx] += e_;
    }

    // Subtract intra-leaf cancelled g_lane: <= fac_small_prime_max directly in eq_s/er_s,
    // and any constant primes > fac_small_prime_max (e.g. 1500 < p <= 4096) collected for post-merge subtraction.
    fac_pe big_g[cancel_lanes];
    uint32_t nbig = 0;
    if (cp && g_lane) {
        for (uint32_t i = 0; i < cp->primes; ++i) {
            const uint32_t gl = g_lane[i];
            if (!gl) continue;
            const uint32_t pr = cp->prime[i];
            if (pr <= fac_small_prime_max) {
                const uint16_t pidx = pt.p2small[pr >> 1];
                if (pidx != 0xffffu) {
                    SBN4_INVARIANT(eq_s[pidx] >= gl && er_s[pidx] >= gl, "factored prog: g_local divides leaf U and D");
                    eq_s[pidx] -= gl, er_s[pidx] -= gl;
                }
            } else {
                uint32_t pos = nbig++;
                while (pos > 0 && big_g[pos - 1].p > pr) {
                    big_g[pos] = big_g[pos - 1];
                    --pos;
                }
                big_g[pos] = {pr, gl};
            }
        }
    }

    uint32_t n_ul = 0, n_dl = 0;
    for (uint32_t pi = 0; pi < nsp; ++pi) {
        const uint32_t p = pt.small_prime[pi];
        if (p > p_cap) break;
        if (er_s[pi] && want_u) {
            SBN4_INVARIANT(n_ul < fu_cap, "factored prog: fu_cap small");
            fu_buf[n_ul++] = {p, er_s[pi]};
        }
        if (eq_s[pi] && want_d) {
            SBN4_INVARIANT(n_dl < fd_cap, "factored prog: fd_cap small");
            fd_buf[n_dl++] = {p, eq_s[pi]};
        }
    }

    for (uint32_t i = 0; i < nmu; ++i) {
        const uint32_t p = med_u[i].p;
        while (rci < ff.nrc && ff.rconst[rci].p < p) {
            const uint32_t cp_ = ff.rconst[rci].p, ce_ = ff.rconst[rci].e * nterms;
            ++rci;
            if (ce_ && cp_ <= p_cap) fu_buf[n_ul++] = {cp_, ce_};
        }
        uint32_t e_ = med_u[i].e;
        if (rci < ff.nrc && ff.rconst[rci].p == p) e_ += ff.rconst[rci++].e * nterms;
        SBN4_INVARIANT(n_ul < fu_cap, "factored prog: fu_cap med");
        fu_buf[n_ul++] = {p, e_};
    }
    for (uint32_t i = 0; i < nmd; ++i) {
        const uint32_t p = med_d[i].p;
        while (qci < ff.nqc && ff.qconst[qci].p < p) {
            const uint32_t cp_ = ff.qconst[qci].p, ce_ = ff.qconst[qci].e * nterms;
            ++qci;
            if (ce_ && cp_ <= p_cap) fd_buf[n_dl++] = {cp_, ce_};
        }
        uint32_t e_ = med_d[i].e;
        if (qci < ff.nqc && ff.qconst[qci].p == p) e_ += ff.qconst[qci++].e * nterms;
        SBN4_INVARIANT(n_dl < fd_cap, "factored prog: fd_cap med");
        fd_buf[n_dl++] = {p, e_};
    }

    while (qci < ff.nqc && ff.qconst[qci].p <= p_cap) {
        const uint32_t p = ff.qconst[qci].p, e_ = ff.qconst[qci].e * nterms;
        ++qci;
        if (e_ && want_d) fd_buf[n_dl++] = {p, e_};
    }
    while (rci < ff.nrc && ff.rconst[rci].p <= p_cap) {
        const uint32_t p = ff.rconst[rci].p, e_ = ff.rconst[rci].e * nterms;
        ++rci;
        if (e_ && want_u) fu_buf[n_ul++] = {p, e_};
    }

    if (nbig) {
        auto sub_big = [&](fac_pe *buf, uint32_t &len) {
            uint32_t i = 0, j = 0, w = 0;
            while (i < len && j < nbig) {
                if (buf[i].p < big_g[j].p) {
                    buf[w++] = buf[i++];
                } else if (big_g[j].p < buf[i].p) {
                    ++j;
                } else {
                    SBN4_INVARIANT(buf[i].e >= big_g[j].e, "factored prog: big g_local divides leaf U and D");
                    const uint32_t rem = buf[i].e - big_g[j].e;
                    if (rem) buf[w++] = {buf[i].p, rem};
                    ++i, ++j;
                }
            }
            while (i < len) buf[w++] = buf[i++];
            len = w;
        };
        if (want_u) sub_big(fu_buf, n_ul);
        if (want_d) sub_big(fd_buf, n_dl);
    }

    out_fu = want_u ? fac_list{fu_buf, n_ul} : fac_list{nullptr, 0};
    out_fd = want_d ? fac_list{fd_buf, n_dl} : fac_list{nullptr, 0};
}

uint64_t fac_cancel_extract(const fac_list &u, const fac_list &d, fac_pe *g_out, uint32_t &ng_out) noexcept {
    uint32_t i = 0, j = 0, ng = 0;
    uint64_t bits = 0;
    while (i < u.n && j < d.n) {
        const fac_pe a = u.data[i], b = d.data[j];
        if (a.p < b.p) ++i;
        else if (b.p < a.p) ++j;
        else {
            const uint32_t m = a.e < b.e ? a.e : b.e;
            g_out[ng++] = {a.p, m};
            bits += uint64_t(m) * uint64_t(32 - __builtin_clz(a.p));
            ++i, ++j;
        }
    }
    ng_out = ng;
    return bits;
}

void fac_subtract(fac_list &a, const fac_list &g) noexcept {
    if (!g.n) return;
    uint32_t i = 0, j = 0, w = 0;
    while (i < a.n && j < g.n) {
        if (a.data[i].p < g.data[j].p) {
            a.data[w++] = a.data[i++];
        } else {
            SBN4_INVARIANT(a.data[i].p == g.data[j].p && a.data[i].e >= g.data[j].e, "factored: subtract g <= a");
            const uint32_t rem = a.data[i].e - g.data[j].e;
            if (rem) a.data[w++] = {a.data[i].p, rem};
            ++i, ++j;
        }
    }
    while (i < a.n) a.data[w++] = a.data[i++];
    a.n = w;
}

fac_list fac_merge_add(fac_pe *dst, const fac_list &a, const fac_list &b) noexcept {
    uint32_t i = 0, j = 0, w = 0;
    while (i < a.n && j < b.n) {
        if (a.data[i].p < b.data[j].p) dst[w++] = a.data[i++];
        else if (b.data[j].p < a.data[i].p) dst[w++] = b.data[j++];
        else dst[w++] = {a.data[i].p, a.data[i].e + b.data[j].e}, ++i, ++j;
    }
    while (i < a.n) dst[w++] = a.data[i++];
    while (j < b.n) dst[w++] = b.data[j++];
    return {dst, w};
}

uint64_t fac_expand_scratch_bytes(uint32_t list_cap, uint64_t dst_room, const plan::mul_rule &rule) noexcept {
    const uint64_t room = dst_room + 16;
    uint64_t mul_f = plan::mul_need_of(room, room, false, rule).frame;
    mul_f = sbn4::algo::max(mul_f, plan::mul_need_of(room, room, true, rule).frame);
    for (uint64_t k = 64; k < room; k <<= 2) {
        mul_f = sbn4::algo::max(mul_f, plan::mul_need_of(k, k, false, rule).frame);
        mul_f = sbn4::algo::max(mul_f, plan::mul_need_of(room, k, false, rule).frame);
    }
    return align64(uint64_t(list_cap) * 3 * sizeof(fac_pe)) +
           align64(uint64_t(list_cap) * 4 * 8) +
           align64(room * 6 * 8) + mul_f + 2048;
}

uint64_t fac_expand(const exec &e, limb *dst, uint64_t dst_room, const fac_list &fl,
                    const plan::mul_rule &rule) noexcept {
    if (fl.n == 0) {
        dst[0] = 1;
        return 1;
    }
    uint32_t n_ge3 = 0;
    for (uint32_t i = 0; i < fl.n; ++i)
        if (fl.data[i].e >= 3) ++n_ge3;
    if (fl.n >= 16 && n_ge3 * 4 >= fl.n) {
        frame_scope scope(e.stack);
        const uint64_t rroom = dst_room / 3 + 16;
        const uint64_t need_top = 2 * take_bytes(uint64_t(fl.n) * sizeof(fac_pe)) + take_bytes(rroom * sizeof(limb));
        if (e.stack.room(64) < need_top) return 0;
        fac_pe *roots = e.stack.take<fac_pe>(fl.n);
        fac_pe *rems = e.stack.take<fac_pe>(fl.n);
        uint32_t nroot = 0, nrem = 0;
        for (uint32_t i = 0; i < fl.n; ++i) {
            if (fl.data[i].e >= 3) roots[nroot++] = {fl.data[i].p, fl.data[i].e / 3};
            if (fl.data[i].e % 3) rems[nrem++] = {fl.data[i].p, fl.data[i].e % 3};
        }
        limb *rbuf = e.stack.take<limb>(rroom);
        const uint64_t root_n = expand_planes(e, rbuf, rroom, roots, nroot, rule);
        if (!root_n || e.stack.room(64) < take_bytes((2 * root_n + 4) * sizeof(limb))) return 0;
        limb *r2 = e.stack.take<limb>(2 * root_n + 4);
        const uint64_t r2n = mul_raw(e, r2, rbuf, root_n, rbuf, root_n, rule);
        if (!r2n) return 0;
        if (nrem == 0) return mul_raw(e, dst, r2, r2n, rbuf, root_n, rule);
        if (e.stack.room(64) < take_bytes((dst_room + 4) * sizeof(limb))) return 0;
        limb *remb = e.stack.take<limb>(dst_room + 4);
        const uint64_t remn = expand_planes(e, remb, dst_room + 4, rems, nrem, rule);
        if (!remn || e.stack.room(64) < take_bytes((root_n + remn + 4) * sizeof(limb))) return 0;
        limb *third = e.stack.take<limb>(root_n + remn + 4);
        const uint64_t tn = mul_raw(e, third, rbuf, root_n, remb, remn, rule);
        if (!tn) return 0;
        return mul_raw(e, dst, r2, r2n, third, tn, rule);
    }
    return expand_planes(e, dst, dst_room, fl.data, fl.n, rule);
}

uint64_t fac_divexact_bytes(uint64_t max_n, uint64_t max_g, const plan::mul_rule &rule) noexcept {
    if (max_n <= 1 || max_g <= core::bdiv_u52_bn) return 256;
    const uint64_t g_cap = sbn4::algo::min(max_n, max_g);
    uint64_t best = 0;
    auto probe = [&](uint64_t nb) {
        if (nb < 3 || nb > max_n) return;
        plan::div_plan dp{};
        if (plan::div_query(size_t(max_n), size_t(nb), plan::residue_want::exact,
                            plan::mul_limits{0, rule.threads}, dp, *rule.tu).ok())
            best = sbn4::algo::max(best, dp.frame_bytes);
    };
    probe(33);
    probe(g_cap);
    if (max_n / 8 <= g_cap) probe(max_n / 8);
    if (max_n / 4 <= g_cap) probe(max_n / 4);
    if (max_n / 3 <= g_cap) probe(max_n / 3);
    if ((max_n * 9) / 20 <= g_cap) probe((max_n * 9) / 20);
    if ((max_n * 19) / 40 <= g_cap) probe((max_n * 19) / 40);
    if (max_n / 2 <= g_cap) probe(max_n / 2);
    if ((2 * max_n) / 3 <= g_cap) probe((2 * max_n) / 3);
    return align64(2 * (max_n + 4) * 8) + best + 4096;
}

bool fac_divexact_pair(const exec &e, value &u, value &d, const core::limb *g, uint64_t gn,
                       const plan::mul_rule &rule) noexcept {
    while (gn && !g[gn - 1]) --gn;
    if (gn == 0 || (gn == 1 && g[0] == 1)) return true;
    SBN4_INVARIANT((g[0] & 1) != 0, "factored divexact: odd g");

    if (gn <= core::bdiv_u52_bn) {
        limb *ptrs[2] = {u.p, d.p};
        uint64_t lens[2] = {u.n, d.n};
        cancel_div_many(ptrs, lens, 2, g, gn);
        u.n = lens[0], d.n = lens[1];
        return true;
    }

    frame_scope scope(e.stack);
    if (u.n && d.n) {
        SBN4_INVARIANT(u.n >= gn && d.n >= gn, "factored divexact: u, d >= g");
        plan::div_pair_plan dp{};
        const status st = plan::div_pair_query(size_t(u.n), size_t(d.n), size_t(gn),
                                               plan::mul_limits{0, rule.threads}, dp, *rule.tu);
        if (!st.ok()) return false;
        const uint64_t qn0 = u.n - gn + 1, qn1 = d.n - gn + 1;
        const uint64_t need = take_bytes((qn0 + 1) * sizeof(limb)) + take_bytes((qn1 + 1) * sizeof(limb)) + dp.frame_bytes + 64;
        if (e.stack.room(64) < need) return false;
        limb *q0 = e.stack.take<limb>(qn0 + 1);
        limb *q1 = e.stack.take<limb>(qn1 + 1);
        plan::divexact_pair_execute(dp, e, q0, u.p, size_t(u.n), q1, d.p, size_t(d.n), g, *rule.tu);
        uint64_t r0 = qn0;
        while (r0 > 1 && !q0[r0 - 1]) --r0;
        std::memcpy(u.p, q0, r0 * 8);
        u.n = r0;
        uint64_t r1 = qn1;
        while (r1 > 1 && !q1[r1 - 1]) --r1;
        std::memcpy(d.p, q1, r1 * 8);
        d.n = r1;
        return true;
    }
    auto div_one = [&](value &v) -> bool {
        if (!v.n) return true;
        SBN4_INVARIANT(v.n >= gn, "factored divexact: v >= g");
        plan::div_plan dp{};
        const status st = plan::div_query(size_t(v.n), size_t(gn), plan::residue_want::exact,
                                          plan::mul_limits{0, rule.threads}, dp, *rule.tu);
        if (!st.ok()) return false;
        const uint64_t qn = v.n - gn + 1;
        const uint64_t need = take_bytes((qn + 1) * sizeof(limb)) + dp.frame_bytes + 64;
        if (e.stack.room(64) < need) return false;
        limb *qbuf = e.stack.take<limb>(qn + 1);
        plan::div_execute(dp, e, qbuf, nullptr, v.p, g, *rule.tu);
        uint64_t r = qn;
        while (r > 1 && !qbuf[r - 1]) --r;
        std::memcpy(v.p, qbuf, r * 8);
        v.n = r;
        return true;
    };
    return u.n ? div_one(u) : div_one(d);
}

}  // namespace sbn4::series
