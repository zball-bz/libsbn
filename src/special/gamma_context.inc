// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of special/gamma.cpp's translation unit, included there at its place inside the file's anonymous namespace (not
// a header of its own: it uses what the file and the parts before it define). The context's shape and sizes, and the
// product tree (ptree, tree_run) the factorial, the context's build and the integer points use. After it:
// special/gamma_factorial.inc.

// ---------------------------------------------------------------------------------------------------------------
// The context

struct ctx_shape {
    int64_t p;
    uint64_t zmin, N, K0;
    double lz;
    int64_t Q;           // the float stream's relative bits
    size_t Lq;           // limbs of a Q-bit value (with headroom)
    size_t Lp;           // limbs of a (p + 128)-bit value
    uint64_t coef_limbs; // the storage's limbs (coefficients, log sqrt(2 pi), pi and Euler's constant)
    bool once;           // a context for one call (no Euler's constant)
    uint64_t bern_table, bern_frame;   // the exact part's table and frame
    double jmax;         // the float stream's largest power base
};
// relative bits c_k needs: log2 |c_k| over its grid lk - 2
double qbits(const ctx_shape &s, uint64_t k) noexcept { return sbn4::algo::max(64.0, lc(k) - (lk_of(k, s.p, s.lz, s.N) - 2)); }
// the exact value's bits (numerator and denominator, about log2 |B_2k| + 64)
double ebits(uint64_t k) noexcept { return lc(k) + std::log2(2.0 * double(k) * (2.0 * double(k) - 1)) + 64; }
// a coefficient's limbs on its grid (|c_k| < 2^lc(k))
size_t coef_limbs(const ctx_shape &s, uint64_t k) noexcept { return limbs_of(lc(k), lk_of(k, s.p, s.lz, s.N) - 2); }

ctx_shape ctx_shape_of(int64_t p, unsigned threads, bool once) noexcept {
    ctx_shape s{};
    s.p = p;
    s.zmin = zmin_of(p, once);
    s.lz = std::log2(double(s.zmin));
    s.N = n_for(p, s.lz);
    s.K0 = 1;
    while (s.K0 < s.N && ebits(s.K0) < qbits(s, s.K0)) ++s.K0;
    s.K0 = sbn4::algo::max<uint64_t>(s.K0, 2);
    s.Q = s.K0 < s.N ? int64_t(qbits(s, s.K0)) + 64 : 64;
    s.Lq = size_t(s.Q / 64) + 4;
    s.Lp = size_t((p + 128) / 64) + 4;
    s.coef_limbs = 0;
    for (uint64_t k = 1; k < s.N; ++k) s.coef_limbs += coef_limbs(s, k);
    s.coef_limbs += (once ? 2 : 3) * s.Lp;   // log sqrt(2 pi), pi (and Euler's constant)
    s.once = once;
    s.jmax = 1;
    for (uint64_t k = s.K0; k < s.N; ++k) s.jmax = sbn4::algo::max(s.jmax, std::exp2((qbits(s, k) + 32) / (2.0 * double(k))));
    if (s.K0 > 2) {
        special::bernoulli_limits bl;
        bl.threads = threads;
        special::bernoulli_plan bp;
        if (special::bernoulli_query(2, 2 * (s.K0 - 1), bl, bp).ok()) s.bern_table = bp.table_bytes, s.bern_frame = bp.frame_bytes;
    }
    return s;
}

// The float stream's power j^-2k: a mantissa of Rl limbs (value m 2^e)
struct zpow {
    uint64_t j;
    limb *m;
    size_t n, Rl;
    int64_t e;
};

// log2 m! in double: a table below 16, above Stirling's series to 1 / (1260 m^5) (its error below 1 / (1680 m^7), with
// the double's rounding far below the bit the bounds spare)
double lf2(uint64_t m) noexcept {
    static constexpr double T[16] = {0, 0.0, 1.0, 2.584962500721156, 4.584962500721156, 6.906890595608518,
                                     9.491853096329674, 12.29920801838728, 15.29920801838728, 18.46913301982959,
                                     21.791061114716953, 25.25049273335425, 28.835455234075408, 32.535894952216495,
                                     36.3432498742741, 40.25014046988262};
    if (m < 16) return T[m];
    const double x = double(m), r = 1 / x, r2 = r * r;
    const double l = std::log(x);
    return (x * l - x + 0.5 * (l + 1.8378770664093453) + r * (1.0 / 12 - r2 * (1.0 / 360 - r2 / 1260))) / ln2;
}

// The harmonic tree over the integers (lo, hi] (docs/proofs/gamma-fn.md 15.1): Q = prod k and P with P / Q = sum 1 / k.
// A node splits at its middle down to leaves of at most `leaf` terms, at most 768 bits: there runs of terms go into a
// word first, one single-limb product a word. A node of more than K limbs keeps its top K (ex counts the limbs dropped, P
// on Q's exponent; K from the relative bits the caller needs). The nodes of a depth have lengths within one of each
// other and the rightmost holds the most bits, so its bounds are the level's: the level's rooms, and its products run at
// the level's slots (plan/slot.hpp: the quote is exact; a product past its slot's need runs padded in its operands'
// rooms).
inline constexpr unsigned tree_depths = 44;   // (hi - lo < 2^42: depth at most 38)
struct ptree {
    uint64_t leaf = 16;                                // a leaf's terms at most
    unsigned D = 0;                                    // the depths 0 .. D (D: leaves only)
    size_t K = SIZE_MAX;                               // the limbs a node keeps
    size_t LQ[tree_depths], LP[tree_depths];           // a node's Q and P at most (limbs, after the cut)
    size_t RQ[tree_depths], RP[tree_depths];           // their rooms (a product before the cut)
    union slots {   // (left uninitialized: set for the depths 0 .. D - 1 only)
        plan::slot s[tree_depths];
        slots() noexcept {}
    } sQ, sP;                                          // depth d's products: Q_l Q_r; P_l Q_r and P_r Q_l
    uint64_t frame = 0;                                // the run's value-stack bytes beyond the root's rooms
};
inline plan::mul_rule tree_rule() noexcept { return plan::mul_rule{&plan::default_tuning(), 1, false}; }
constexpr uint64_t take_b(size_t n) noexcept { return uint64_t(n + slack) * 8 + 63; }   // (mem's take)
// pw: the relative bits the root's Q (and P / Q) holds, 0: exact
void tree_shape(ptree &t, uint64_t lo, uint64_t hi, int64_t pw) noexcept {
    const double N = double(hi - lo);
    t.K = pw > 0 ? sbn4::algo::max<size_t>(size_t((double(pw) + 8 + std::log2(N + 1)) / 64) + 3, 12) : SIZE_MAX;
    t.leaf = sbn4::algo::clamp<uint64_t>(768 / uint64_t(std::bit_width(hi | 1)), 16, 64);   // (a leaf below 2^768: 12 limbs)
    const double lh = hi - lo > 64 ? lf2(hi) : 0, l2h = std::log2(double(hi) + 1);
    uint64_t len = hi - lo;
    unsigned d = 0;
    for (;; ++d) {   // the rightmost node (hi - len, hi]: B bits
        const double B = len <= 64 ? double(len) * l2h : sbn4::algo::max(0.0, lh - lf2(hi - len));
        t.LQ[d] = sbn4::algo::min(size_t((B + 1) / 64) + 2, t.K);
        t.LP[d] = sbn4::algo::min(size_t((B + 6) / 64) + 2, t.K + 1);   // (P / Q <= 1 + ln hi < 2^5)
        if (len <= t.leaf) break;
        len -= len / 2;
    }
    t.D = d;
    const plan::mul_rule r = tree_rule();
    uint64_t f = 0;
    for (unsigned i = d + 1; i-- > 0;) {
        t.RQ[i] = t.LQ[i], t.RP[i] = t.LP[i];
        if (i == d) continue;
        t.RQ[i] = sbn4::algo::max(t.RQ[i], 2 * t.LQ[i + 1]);
        t.sQ.s[i] = plan::slot_of(t.LQ[i + 1], t.LQ[i + 1], r);
        t.RP[i] = sbn4::algo::max(t.RP[i], t.LP[i + 1] + t.LQ[i + 1] + 1);
        t.sP.s[i] = plan::slot_of(t.LP[i + 1], t.LQ[i + 1], r);
        const uint64_t S = sbn4::algo::max(plan::slot_room_bytes(t.sQ.s[i]), plan::slot_room_bytes(t.sP.s[i]));
        f = 2 * take_b(t.RQ[i + 1]) + 2 * take_b(t.RP[i + 1]) + take_b(t.RP[i]) + sbn4::algo::max(f, S);
    }
    t.frame = f;
}
size_t trim(const limb *x, size_t n) noexcept {
    while (n > 1 && !x[n - 1]) --n;
    return n;
}
// the node (lo, hi] at depth d into Q (room RQ[d]) and P (room RP[d]): Q 2^(64 ex), P 2^(64 ex)
void tree_run(const ptree &t, frame &st, unsigned d, uint64_t lo, uint64_t hi, limb *Q, size_t &qn, limb *P, size_t &pn,
              int64_t &ex) noexcept {
    if (hi - lo <= t.leaf) {
        size_t n = 1, m = 1;
        Q[0] = 1;
        // words W = k_1 ... k_j < 2^60 (j <= 16) with S = sum W / k_i < 2^64: P W + Q S over Q W
        P[0] = 0;
        for (uint64_t k = lo + 1; k <= hi;) {
            limb W = k++, S = 1, W2;
            for (unsigned j = 1; k <= hi && j < 16 && !__builtin_mul_overflow(W, k, &W2) && W2 < (limb(1) << 60); ++j, ++k)
                S = S * k + W, W = W2;
            limb c = core::mul_1(P, P, m, W);
            if (c) P[m++] = c;
            while (m < n) P[m++] = 0;
            c = core::addmul_1(P, Q, n, S);
            if (c) c = core::add_1(P + n, m - n, c);
            if (c) P[m++] = c;
            c = core::mul_1(Q, Q, n, W);
            if (c) Q[n++] = c;
        }
        qn = n, pn = trim(P, m), ex = 0;
        return;
    }
    const uint64_t mid = lo + (hi - lo) / 2;
    const plan::mul_rule r = tree_rule();
    const exec e{st};
    frame_scope sc(st);
    mem<false> m{st};
    limb *Ql = m.take(t.RQ[d + 1]), *Qr = m.take(t.RQ[d + 1]);
    limb *Pl = m.take(t.RP[d + 1]), *Pr = m.take(t.RP[d + 1]), *T = m.take(t.RP[d]);
    size_t ql = 0, qr = 0, pl = 0, pr = 0;
    int64_t el = 0, er = 0;
    tree_run(t, st, d + 1, lo, mid, Ql, ql, Pl, pl, el);
    tree_run(t, st, d + 1, mid, hi, Qr, qr, Pr, pr, er);
    {   // P = P_l Q_r + P_r Q_l (before Q's product pads Q_l, Q_r: the same values)
        plan::slot_product_in_rooms(e, P, Pl, pl, Qr, qr, t.sP.s[d], r);
        plan::slot_product_in_rooms(e, T, Pr, pr, Ql, ql, t.sP.s[d], r);
        size_t a = pl + qr;
        const size_t b = pr + ql;
        if (b > a) std::memset(P + a, 0, (b - a) * 8), a = b;
        limb c = core::add_n(P, P, T, b);
        if (c) c = core::add_1(P + b, a - b, c);
        if (c) P[a++] = c;
        pn = trim(P, a);
    }
    plan::slot_product_in_rooms(e, Q, Ql, ql, Qr, qr, t.sQ.s[d], r);
    qn = trim(Q, ql + qr);
    ex = el + er;
    if (qn > t.K) {   // the cut: the top K limbs of Q, P by as many
        const size_t c = qn - t.K;
        std::memmove(Q, Q + c, t.K * 8);
        qn = t.K, ex += int64_t(c);
        std::memmove(P, P + c, (pn - c) * 8);
        pn -= c;
    }
}
