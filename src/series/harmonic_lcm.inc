// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of series/harmonic.cpp's translation unit (Brent-McMillan's A and B by the harmonic binary splitting;
// series/harmonic.hpp, docs/design/gamma.md 2-4), included there at its place inside the file's anonymous namespace
// (not a header of its own: it uses what the file and the parts before it define). The lcm's exact divisions (gamma.md
// 13.4 item 5). Before it: series/harmonic_pair.inc; after it: series/harmonic_leaf.inc.

// ---- the lcm's exact divisions (gamma.md 13.4 item 5) ----

// q = a / g exactly (g odd, gn limbs, dividing a): q's room qr >= a's limbs; a unchanged. Hensel from the bottom: g of at
// most core::bdiv_u52_bn limbs by the u52 digit-serial kernel (linear in a), else by blocks of gn limbs, each the low
// limbs times g^-1 mod B^gn (a short product) and the block's product with g taken off the rest (linear in a too, against
// Newton's O(M(a)) of plan::bdiv_q whatever gn).
void div_exact(hctx &c, value &q, uint64_t qr, const value &a, uint64_t ar, const limb *g, uint64_t gn) noexcept {
    const auto k = c.save();
    const bool small = gn <= core::bdiv_u52_bn;
    limb *r = c.take(small ? 0 : ar);   // the running remainder (small: in q itself)
    if (!c.e) {
        if (!small) {
            c.take(gn);   // g^-1 mod B^gn
            const auto kb = c.save();
            const plan::mul_need bi{plan::binvert_bytes(gn, gn, c.rule), 1, 0};
            c.peak = sbn4::algo::max(c.peak, c.at + bi.frame);
            limb *pr = c.take(2 * gn);   // a block's product
            (void)pr;
            const plan::mul_need lo = plan::mullo_need(gn, gn, gn, false, c.rule), mu = plan::mul_need_of(gn, gn, false, c.rule);
            c.peak = sbn4::algo::max(c.peak, c.at + sbn4::algo::max(lo.frame, mu.frame));
            c.stack = sbn4::algo::max({c.stack, lo.stack, mu.stack});
            c.restore(kb);
        }
        c.restore(k);
        return;
    }
    SBN4_INVARIANT(a.n <= ar && a.n <= qr && gn >= 1 && (g[0] & 1), "harmonic: an exact division within its rooms");
    q.e2 = a.e2, q.neg = 0;
    if (!a.n) {
        q.n = 0, q.e2 = 0;
        c.restore(k);
        return;
    }
    const uint64_t an = a.n;
    if (small) {
        std::memcpy(q.p, a.p, an * 8);
        core::bdiv_q_u52(q.p, an, g, gn);
        q.n = an;
        trim(q);
        c.restore(k);
        return;
    }
    SBN4_INVARIANT(an >= gn, "harmonic: a dividend at least its divisor");
    const uint64_t qn = an - gn + 1;
    std::memcpy(r, a.p, an * 8);
    limb *ginv = c.take(gn);
    plan::binvert(*c.e, ginv, g, gn, gn, c.rule);
    limb *pr = c.take(2 * gn);
    for (uint64_t i = 0; i < qn; i += gn) {
        const uint64_t kk = sbn4::algo::min(gn, qn - i);
        plan::mullo(*c.e, q.p + i, r + i, kk, ginv, kk, kk, false, c.rule);   // the block: r's low limbs g^-1
        if (i + kk >= qn) break;
        // r -= q_i g B^i: the limbs from i + kk below qn (the rest only checks: exact)
        plan::mul_by_rule(*c.e, pr, g, gn, q.p + i, kk, false, c.rule);
        const uint64_t top = sbn4::algo::min(qn, i + kk + gn), m = top - (i + kk);
        const limb bw = core::sub_n(r + i + kk, r + i + kk, pr + kk, m);
        if (bw && top < qn) core::sub_1(r + top, qn - top, bw);
    }
    q.n = qn;
    trim(q);
    c.restore(k);
}

// g = prod over the odd primes p <= min(P0, b - a) of p^min(e_L, e_R) for the halves' lcm exponents (M_L's and M_R's:
// both exact) into gp (room gr limbs, a bound by gbits_hi); its limbs. First a pass over the primes counting each half's
// multiples by floor(x / p) = floor(x (1 / p) + 2^-17) (x < 2^32, p < 2^16: the product's error below 2^-20, a quotient's
// fraction 0 or at least 2^-16; no branches: vectorized), then the flagged ones' higher powers (an interval of q terms
// holds a multiple of q: only powers above the shorter half's length are counted). The prime powers (each below 2^32)
// packed into words, the words multiplied as a binary counter: the top two runs of one level merged, so the runs stay
// a compact stack of O(log) entries whose limbs never exceed the words'.
// g of a merge of at most 64 terms: the odd primes to 61, constant divisors (g below 2^81: at most the odd part of
// lcm(1 .. 32), 4.6e12, times each prime of (32, 64) once, 2.4e11)
template <uint64_t... P> u128 lcm_g_short(uint64_t lim, uint64_t a, uint64_t mid, uint64_t b) noexcept {
    const uint64_t shorter = sbn4::algo::min(mid - a, b - mid);
    u128 g = 1;
    auto one = [&](auto pc) {
        constexpr uint64_t p = decltype(pc)::value;
        if (p > lim) return;
        if (!((mid - 1) / p > (a - 1) / p && (b - 1) / p > (mid - 1) / p)) return;
        uint64_t pm = p;
        for (uint64_t q = p * p; q < b; q *= p) {
            if (q > shorter && !((mid - 1) / q > (a - 1) / q && (b - 1) / q > (mid - 1) / q)) break;
            pm = q;
            if (q > (b - 1) / p) break;
        }
        g *= pm;
    };
    (one(std::integral_constant<uint64_t, P>{}), ...);
    return g;
}
uint64_t lcm_g(hctx &c, limb *gp, uint64_t gr, uint64_t a, uint64_t mid, uint64_t b) noexcept {
    const uint64_t lim = sbn4::algo::min<uint64_t>(c.lcm, b - a), np = odd_primes_upto(lim), wn = np + 2;
    if (b - a <= 64 && gr >= 2) {
        if (!c.e) return 0;
        const u128 g = lcm_g_short<3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61>(lim, a, mid, b);
        gp[0] = limb(g), gp[1] = limb(g >> 64);
        return gp[1] ? 2 : 1;
    }
    const auto k = c.save();
    limb *buf = c.take(wn), *tmp = c.take(wn);
    uint8_t *flag = reinterpret_cast<uint8_t *>(c.take((np + 7) / 8 + 1));
    if (!c.e) {   // the account: the runs, a product's frame at most
        c.peak = sbn4::algo::max(c.peak, c.at + plan::mul_need_of(wn, wn, false, c.rule).frame);
        c.restore(k);
        return 0;
    }
    const double xa = double(a - 1), xm = double(mid - 1), xb = double(b - 1);
    for (uint64_t i = 0; i < np; ++i) {
        const double r = 1.0 / double(odd_primes.p[i]), d = 0x1p-17;
        const double fa = std::floor(xa * r + d), fm = std::floor(xm * r + d), fb = std::floor(xb * r + d);
        flag[i] = (fm > fa) & (fb > fm);
    }
    struct run_t {
        uint64_t off, n;
        unsigned level;
    } st[64];
    unsigned sp = 0;
    uint64_t end = 0;
    auto merge_top = [&] {
        const run_t x = st[sp - 2], y = st[sp - 1];
        const limb *xp = buf + x.off, *yp = buf + y.off;
        if (x.n >= y.n) plan::mul_by_rule(*c.e, tmp, xp, x.n, yp, y.n, false, c.rule);
        else plan::mul_by_rule(*c.e, tmp, yp, y.n, xp, x.n, false, c.rule);
        uint64_t rn = x.n + y.n;
        while (rn > 1 && !tmp[rn - 1]) --rn;
        std::memcpy(buf + x.off, tmp, rn * 8);
        st[sp - 2] = {x.off, rn, x.level + 1};
        --sp;
        end = x.off + rn;
    };
    auto push = [&](limb w) {
        buf[end] = w;
        st[sp++] = {end, 1, 0};
        ++end;
        while (sp >= 2 && st[sp - 1].level == st[sp - 2].level) merge_top();
    };
    const uint64_t shorter = sbn4::algo::min(mid - a, b - mid);
    limb acc = 1;
    for (uint64_t i = 0; i < np; ++i) {
        if (!flag[i]) continue;
        const uint64_t p = odd_primes.p[i];
        uint64_t pm = p;   // p^m, m = min(e_L, e_R) >= 1
        for (uint64_t q = p * p; q < b; q *= p) {
            if (q > shorter) {   // counted: both halves need a multiple of q (q < 2^16: as the first pass)
                bool l, r;
                if (q < (1u << 16)) {
                    const double rq = 1.0 / double(q), d = 0x1p-17;
                    const double fa = std::floor(xa * rq + d), fm = std::floor(xm * rq + d), fb = std::floor(xb * rq + d);
                    l = fm > fa, r = fb > fm;
                } else {
                    l = (mid - 1) / q > (a - 1) / q, r = (b - 1) / q > (mid - 1) / q;
                }
                if (!(l && r)) break;
            }
            pm = q;
            if (q > (b - 1) / p) break;
        }
        const u128 x = u128(acc) * pm;
        if (x >> 64) push(acc), acc = pm;
        else acc = limb(x);
    }
    push(acc);
    while (sp >= 2) merge_top();
    const uint64_t gn = st[0].n;
    SBN4_INVARIANT(gn <= gr && end <= wn, "harmonic: g within its room");
    std::memcpy(gp, buf, gn * 8);
    c.restore(k);
    return gn;
}
