// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer parsing (plan/radix_parse.hpp, docs/design/radix.md section 4).
#include "plan/radix_parse.hpp"
#include "core/word.hpp"
#include "plan/div.hpp"
#include "plan/radix_powers.hpp"
#include "plan/spectrum.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
namespace cr = core::radix;
using u128 = unsigned __int128;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }
constexpr uint64_t leaf_digits = 128;   // one parse_integer_blocks block

// The tree's sizes, all from the logarithm bounds (deterministic, so the quote is exact).
struct geometry {
    cr::base_info b;
    size_t value(uint64_t digits) const noexcept { return cr::limbs_for_bits(cr::power_bits(b.base_bound, digits)); }
    size_t power(unsigned k) const noexcept { return cr::power_limbs(b, uint64_t(1) << k); }   // P(2^k)
};
// The split of a node of `digits` digits (> leaf_digits): its low 2^k fragments.
unsigned split_of(uint64_t digits) noexcept {
    const uint64_t f = (digits + cr::fragment_digits - 1) / cr::fragment_digits;
    return 63 - unsigned(__builtin_clzll(f - 1));
}

// The ladder's stored spectra (docs/design/radix.md section 4: every node of a level multiplies by the same P(2^k)):
// P(2^k)'s spectrum where at least four products use it, or two of at least 1024 limbs, and the product's route is
// PQ16 (spectrum_query_on with the route's shape, the fresh operands' lengths: the perfect subtrees' and the spine's).
constexpr size_t stored_min_limbs = 192;   // below it the route is never PQ16 (no query)
struct stored_ladder {
    bool on[64];
    spectrum_plan sp[64];
};
constexpr stored_ladder no_spectra{};   // trees whose powers stay below stored_min_limbs: no pass, no stack
struct ladder_uses {
    uint64_t count[64];
    size_t hn[64][2];   // the perfect subtrees' high halves, the spine's high part
    unsigned nh[64];
};
void add_use(ladder_uses &u, unsigned k, size_t hn, uint64_t times) noexcept {
    u.count[k] += times;
    for (unsigned i = 0; i < u.nh[k]; ++i)
        if (u.hn[k][i] == hn) return;
    u.hn[k][u.nh[k]++] = hn;
}
void count_uses(const geometry &g, uint64_t digits, ladder_uses &u) noexcept {
    if (digits <= leaf_digits) return;
    const unsigned k = split_of(digits);
    const uint64_t low = uint64_t(cr::fragment_digits) << k;
    add_use(u, k, g.value(digits - low), 1);
    // the perfect low subtree of 2^k fragments: 2^(k - 1 - j) products by P(2^j), j = 1 .. k - 1 (2 fragments: a leaf)
    for (unsigned j = 1; j < k; ++j) add_use(u, j, g.value(uint64_t(cr::fragment_digits) << j), uint64_t(1) << (k - 1 - j));
    count_uses(g, digits - low, u);
}
void plan_ladder(const geometry &g, uint64_t digits, const mul_rule &rule, stored_ladder &st) noexcept {
    const unsigned top = split_of(digits);
    bool any = false;
    for (unsigned k = 0; k <= top; ++k) {
        st.on[k] = false;
        any = any || g.power(k) >= stored_min_limbs;
    }
    if (!any) return;
    ladder_uses u;
    for (unsigned k = 0; k <= top; ++k) u.count[k] = 0, u.nh[k] = 0;
    count_uses(g, digits, u);
    for (unsigned k = 0; k <= top; ++k) {
        const size_t pn = g.power(k);
        if (u.count[k] < 2 || (u.count[k] < 4 && pn < 1024) || pn < stored_min_limbs) continue;
        spectrum_use uses[2];
        size_t hmax = 0;
        for (unsigned i = 0; i < u.nh[k]; ++i)
            uses[i] = {uint64_t(u.hn[k][i]), uint64_t(pn), spectrum_mode::linear}, hmax = sbn4::algo::max(hmax, u.hn[k][i]);
        mul_plan mp;
        if (!mul_query(sbn4::algo::max(hmax, pn), sbn4::algo::min(hmax, pn), false, mul_limits{0, 1}, mp, *rule.tu).ok() ||
            (mp.tier != uint8_t(mul_tier::pq16) && mp.tier != uint8_t(mul_tier::pq16_fold)))
            continue;
        st.on[k] = spectrum_query_on(plan_shape(mp), uses, u.nh[k], st.sp[k], *rule.tu, 1).ok();   // the parts of one rank
    }
}
// A product H (hn limbs) x P(2^k) on w ranks: its result and frame (a part of one rank applies a stored spectrum).
uint64_t product_bytes(const geometry &g, size_t hn, unsigned k, const stored_ladder &st, const mul_rule &rule,
                       unsigned w) noexcept {
    const size_t pn = g.power(k);
    mul_rule rw = rule;   // (beyond kept: a query's)
    rw.threads = w;
    return limbs_bytes(hn + pn) +
           (w == 1 && st.on[k] ? st.sp[k].apply_bytes : mul_need_of(sbn4::algo::max(hn, pn), sbn4::algo::min(hn, pn), false, rw).frame);
}

// A team (section 8): a node whose high part has at least fork_min_limbs forks its two subtrees into two parts
// (exec_fork, half the ranks each, the low one into out, the high one into H), then multiplies on all its ranks.
constexpr size_t fork_min_limbs = 512;
bool forks(size_t hn, unsigned w) noexcept { return w >= 2 && hn >= fork_min_limbs; }
unsigned width_of(const exec &e) noexcept { return e.team.t ? e.team.width : 1u; }

// The widths a part can have (the rule's, halved at each fork) and the perfect subtrees' frames on each: perfect[i][k]
// for 2^k fragments on widths[i]. The small trees (no fork) need one width; the large ones up to 14.
constexpr unsigned max_widths = 14;
struct tree_frames {
    unsigned widths[max_widths], nw;
    uint64_t (*perfect)[64];
};
unsigned width_index(const tree_frames &f, unsigned w) noexcept {
    for (unsigned i = 0; i < f.nw; ++i)
        if (f.widths[i] == w) return i;
    SBN4_INVARIANT(false, "radix parse: a part's width among the tree's");
    return 0;
}
// Frame bytes of a node of `digits` on w ranks (execution order: low -> H -> high -> z = H P -> add; or H, the two
// subtrees at once, z = H P, add).
uint64_t node_bytes(const geometry &g, uint64_t digits, unsigned w, const mul_rule &rule, const tree_frames &f,
                    const stored_ladder &st) noexcept {
    if (digits <= leaf_digits) return 0;
    const unsigned k = split_of(digits);
    const uint64_t low = uint64_t(cr::fragment_digits) << k, high = digits - low;
    const size_t hn = g.value(high);
    const uint64_t prod = product_bytes(g, hn, k, st, rule, w);
    if (forks(hn, w)) {
        const unsigned w0 = w / 2, w1 = w - w0;
        const uint64_t b0 = f.perfect[width_index(f, w0)][k];
        const uint64_t b1 = high == low ? f.perfect[width_index(f, w1)][k] : node_bytes(g, high, w1, rule, f, st);
        return limbs_bytes(hn) + sbn4::algo::max(take_bytes(b0) + take_bytes(b1), prod);
    }
    const unsigned wi = width_index(f, w);
    const uint64_t high_bytes = high == low ? f.perfect[wi][k] : node_bytes(g, high, w, rule, f, st);
    return sbn4::algo::max(f.perfect[wi][k], limbs_bytes(hn) + sbn4::algo::max(high_bytes, prod));
}
// The widths reachable from W and the perfect subtrees' frames, narrow widths first.
void frames_of(const geometry &g, unsigned top, unsigned W, bool one_width, const mul_rule &rule, const stored_ladder &st,
               tree_frames &f) noexcept {
    f.nw = 0;
    unsigned todo[max_widths], n = 0;
    todo[n++] = W;
    while (n) {
        const unsigned w = todo[--n];
        bool seen = false;
        for (unsigned i = 0; i < f.nw; ++i) seen = seen || f.widths[i] == w;
        if (seen) continue;
        SBN4_INVARIANT(f.nw < max_widths, "radix parse: the parts' widths");
        f.widths[f.nw++] = w;
        if (w >= 2 && !one_width) todo[n++] = w / 2, todo[n++] = w - w / 2;
    }
    sbn4::algo::sort(f.widths, f.widths + f.nw);
    for (unsigned wi = 0; wi < f.nw; ++wi) {
        const unsigned w = f.widths[wi];
        for (unsigned k = 0; k <= top; ++k) {
            const uint64_t digits = uint64_t(cr::fragment_digits) << k;
            if (digits <= leaf_digits) {
                f.perfect[wi][k] = 0;
                continue;
            }
            const size_t hn = g.value(digits / 2);
            const uint64_t prod = product_bytes(g, hn, k - 1, st, rule, w);
            if (forks(hn, w)) {
                const unsigned w0 = w / 2, w1 = w - w0;
                f.perfect[wi][k] = limbs_bytes(hn) + sbn4::algo::max(take_bytes(f.perfect[width_index(f, w0)][k - 1]) +
                                                                  take_bytes(f.perfect[width_index(f, w1)][k - 1]),
                                                              prod);
            } else {
                f.perfect[wi][k] = sbn4::algo::max(f.perfect[wi][k - 1], limbs_bytes(hn) + sbn4::algo::max(f.perfect[wi][k - 1], prod));
            }
        }
    }
}

// The ladder P(2^j), j = 0..top: capacities g.power(j) (top limbs may be zero), squares from j = 2 on.
uint64_t ladder_bytes(const geometry &g, unsigned top, const mul_rule &rule, uint64_t &build) noexcept {
    uint64_t storage = 0;
    build = 0;
    for (unsigned j = 0; j <= top; ++j) storage += limbs_bytes(j < 2 ? g.power(j) : 2 * g.power(j - 1));
    for (unsigned j = 2; j <= top; ++j) build = sbn4::algo::max(build, mul_need_of(g.power(j - 1), g.power(j - 1), true, rule).frame);
    return storage;
}

struct run {
    const geometry &g;
    const uint8_t *digits;
    const cr::DigitPlan &dp;
    const mul_rule &rule;   // the call's (its threads: the root's width)
    const stored_ladder &st;
    const tree_frames &f;
    const limb *power[64];
    const void *tables[64];   // the stored spectra's tables and spectra
    void *spec[64];

    // The arrays stay uninitialized (radix_parse_int fills the entries the tree reads).
    run(const geometry &g_, const uint8_t *digits_, const cr::DigitPlan &dp_, const mul_rule &rule_, const stored_ladder &st_,
        const tree_frames &f_) noexcept
        : g(g_), digits(digits_), dp(dp_), rule(rule_), st(st_), f(f_) {}
};

template <bool Stored> bool node(const run &r, const exec &e, limb *out, uint64_t at, uint64_t count) noexcept;
template <bool Stored> struct parse_fork {
    const run *r;
    limb *out[2];
    uint64_t at[2], count[2];
    bool ok[2];
    static void part(void *ctx, unsigned which, const exec &pe) {
        auto &j = *static_cast<parse_fork *>(ctx);
        j.ok[which] = node<Stored>(*j.r, pe, j.out[which], j.at[which], j.count[which]);
    }
};

// out[0 .. g.value(count)) = the integer of digits [at, at + count), on e's ranks.
template <bool Stored> bool node(const run &r, const exec &e, limb *out, uint64_t at, uint64_t count) noexcept {
    if (count <= leaf_digits) return cr::parse_integer_blocks(out, r.g.value(count), r.digits + at, count, leaf_digits, r.dp);
    const unsigned k = split_of(count);
    const uint64_t low = uint64_t(cr::fragment_digits) << k, high = count - low;
    const size_t n = r.g.value(count), ln = r.g.value(low), hn = r.g.value(high), pn = r.g.power(k);
    const unsigned w = width_of(e);
    const mul_rule rule{r.rule.tu, w, r.rule.lean};
    frame_scope scope(e.stack);
    limb *H;
    if (forks(hn, w)) {
        H = e.stack.take<limb>(hn);
        const unsigned w0 = w / 2, w1 = w - w0;
        const uint64_t b0 = r.f.perfect[width_index(r.f, w0)][k];
        const uint64_t b1 = high == low ? r.f.perfect[width_index(r.f, w1)][k] : node_bytes(r.g, high, w1, r.rule, r.f, r.st);
        parse_fork<Stored> j{&r, {out, H}, {at + high, at}, {low, high}, {false, false}};
        exec_fork(e, w0, size_t(b0), size_t(b1), parse_fork<Stored>::part, &j);
        if (!j.ok[0] || !j.ok[1]) return false;
        std::memset(out + ln, 0, (n - ln) * sizeof(limb));
    } else {
        if (!node<Stored>(r, e, out, at + high, low)) return false;
        std::memset(out + ln, 0, (n - ln) * sizeof(limb));
        H = e.stack.take<limb>(hn);
        if (!node<Stored>(r, e, H, at, high)) return false;
    }
    limb *z = e.stack.take<limb>(hn + pn);
    if (Stored && w == 1 && r.st.on[k])
        spectrum_apply(r.st.sp[k], r.tables[k], e, z, H, hn, r.spec[k], r.power[k], pn, spectrum_mode::linear, *rule.tu);
    else if (hn >= pn)
        mul_by_rule(e, z, H, hn, r.power[k], pn, false, rule);
    else
        mul_by_rule(e, z, r.power[k], pn, H, hn, false, rule);
    // X = L + z << (64 t 2^k): z's limbs above n - s are zero (X < b^count)
    const size_t s = size_t(r.g.b.twos) << k, zn = sbn4::algo::min(hn + pn, n - s);
    for (size_t j = zn; j < hn + pn; ++j) SBN4_INVARIANT(!z[j], "radix parse: the merge within the value's limbs");
    const limb carry = core::add_n(out + s, out + s, z, zn);
    if (carry) SBN4_INVARIANT(s + zn < n && !core::add_1(out + s + zn, n - s - zn, carry), "radix parse: the merge's carry");
    return true;
}

// The fraction part of radix_parse_fraction: f digits at `bits` bits. X = F + b^f (f + 1 digits, xl limbs) sits at limb
// `at` of the dividend buffer (nbuf limbs); the dividend A = X 2^s has between a_lo and a_hi bits (X in [b^f, 2 b^f)),
// the divisor o^f between q_lo and q_hi; the quote covers every pair of their limb counts.
struct fraction_shape {
    cr::base_info b;
    uint64_t f, bits;
    int64_t s;
    size_t xl, at, nbuf, qc, na_lo, na_hi, nb_lo, nb_hi, qn;
    uint64_t power_bytes, parse_bytes, div_frame;
};
void fraction_shape_of(fraction_shape &fs, unsigned base, uint64_t f, uint64_t bits, const mul_rule &rule) noexcept {
    (void)cr::base_info_of(base, fs.b);
    fs.f = f, fs.bits = bits;
    fs.s = int64_t(bits) - int64_t(fs.b.twos) * int64_t(f);
    fs.xl = radix_int_limbs(base, f + 1);
    fs.at = fs.s >= 0 ? size_t(fs.s / 64) : 0;
    fs.nbuf = fs.s >= 0 ? fs.at + fs.xl + 1 : fs.xl;
    fs.qc = radix_odd_power_limbs(fs.b, f);
    const auto low = [&](const cr::binary_log_bound &l) { return uint64_t((u128(l.floor_q56) * f) >> 56) + 1; };
    const int64_t a_lo = int64_t(low(fs.b.base_bound)) + fs.s, a_hi = int64_t(cr::power_bits(fs.b.base_bound, f)) + 1 + fs.s;
    SBN4_INVARIANT(a_lo >= 1, "radix parse: the dividend is at least o^f 2^bits");
    fs.na_lo = cr::limbs_for_bits(uint64_t(a_lo)), fs.na_hi = cr::limbs_for_bits(uint64_t(a_hi));
    fs.nb_lo = cr::limbs_for_bits(low(fs.b.odd_bound));
    fs.nb_hi = sbn4::algo::min(fs.qc, cr::limbs_for_bits(cr::power_bits(fs.b.odd_bound, f)));
    fs.qn = fs.na_hi - fs.nb_lo + 1;
    fs.power_bytes = radix_odd_power_bytes(fs.b, f, rule);
    fs.parse_bytes = radix_parse_int_bytes(base, f, rule);
    fs.div_frame = 0;
    for (size_t na = fs.na_lo; na <= fs.na_hi; ++na)
        for (size_t nb = fs.nb_lo; nb <= sbn4::algo::min(na, fs.nb_hi); ++nb) {
            const div_method m = div_method_for(na, nb, residue_want::quotient);
            if (m == div_method::word || m == div_method::school || m == div_method::hensel) continue;
            div_plan p;
            if (div_query(na, nb, residue_want::quotient, mul_limits{0, rule.threads}, p, *rule.tu).ok())
                fs.div_frame = sbn4::algo::max(fs.div_frame, p.frame_bytes);
        }
}
uint64_t fraction_bytes(const fraction_shape &fs) noexcept {
    return limbs_bytes(fs.qc) + limbs_bytes(fs.nbuf) + limbs_bytes(fs.qn) +
           sbn4::algo::max({fs.power_bytes, fs.parse_bytes, fs.div_frame});
}

// r[0 .. rn) += q 2^sh (the sum below B^rn).
void add_shifted(limb *r, size_t rn, const limb *q, size_t qn, uint64_t sh) noexcept {
    const size_t off = size_t(sh / 64);
    const unsigned k = unsigned(sh % 64);
    const size_t n = qn + (k && q[qn - 1] >> (64 - k) ? 1 : 0);
    SBN4_INVARIANT(off + n <= rn, "radix parse: b^f within X");
    limb carry = 0, prev = 0;
    for (size_t i = 0; i < n; ++i) {
        const limb cur = i < qn ? q[i] : 0;
        const limb w = k ? cur << k | prev >> (64 - k) : cur;
        prev = cur;
        const limb t = r[off + i] + carry;
        carry = t < carry;
        r[off + i] = t + w;
        carry += r[off + i] < w;
    }
    const limb out = carry ? core::add_1(r + off + n, rn - off - n, carry) : 0;
    SBN4_INVARIANT(!out, "radix parse: b^f within X");
}

// M_f = the fraction part, written to out[0 .. limbs_for_bits(bits)) (ORed: out's limbs there are zero but for the bits
// at and above `bits` of the top one). False on an invalid digit.
bool fraction_run(const exec &e, limb *out, const uint8_t *digits, const fraction_shape &fs, const cr::DigitPlan &dp,
                  const mul_rule &rule) noexcept {
    frame_scope scope(e.stack);
    limb *Q = e.stack.take<limb>(fs.qc), *A = e.stack.take<limb>(fs.nbuf), *q = e.stack.take<limb>(fs.qn);
    radix_odd_power(e, Q, fs.b, fs.f, rule);
    size_t nb = fs.qc;
    while (nb > 1 && !Q[nb - 1]) --nb;
    limb *X = A + fs.at;
    const size_t nf = radix_int_limbs(dp.base, fs.f);
    if (!radix_parse_int(e, X, digits, fs.f, dp, rule)) return false;
    std::memset(X + nf, 0, (fs.xl - nf) * sizeof(limb));
    add_shifted(X, fs.xl, Q, nb, uint64_t(fs.b.twos) * fs.f);   // X = F + b^f = F + o^f 2^(t f)
    size_t na;
    if (fs.s >= 0) {
        std::memset(A, 0, fs.at * sizeof(limb));
        const unsigned k = unsigned(fs.s % 64);
        A[fs.at + fs.xl] = k ? core::mul_1(X, X, fs.xl, limb(1) << k) : 0;
        na = fs.nbuf;
    } else {   // A = floor(X / 2^-s), in place
        const size_t off = size_t(-fs.s / 64);
        const unsigned k = unsigned(-fs.s % 64);
        na = fs.xl - off;
        for (size_t i = 0; i < na; ++i)
            A[i] = k ? X[i + off] >> k | (i + off + 1 < fs.xl ? X[i + off + 1] << (64 - k) : 0) : X[i + off];
    }
    while (na > 1 && !A[na - 1]) --na;
    SBN4_INVARIANT(na >= fs.na_lo && na <= fs.na_hi && nb >= fs.nb_lo && nb <= fs.nb_hi,
                   "radix parse: the division within its quote");
    const status st = fdiv_residue(e, q, nullptr, A, na, Q, nb, residue_want::quotient, *rule.tu);
    SBN4_INVARIANT(st.ok(), "radix parse: the division within its quote");
    (void)st;
    // q = M_f + 2^bits, M_f < 2^bits
    const size_t ql = cr::limbs_for_bits(fs.bits), top = size_t(fs.bits / 64);
    const unsigned k = unsigned(fs.bits % 64);
    SBN4_INVARIANT(((q[top] >> k) & 1) && !(q[top] >> k >> 1), "radix parse: the quotient in [2^bits, 2^(bits + 1))");
    for (size_t i = top + 1; i < na - nb + 1; ++i) SBN4_INVARIANT(!q[i], "radix parse: the quotient in [2^bits, 2^(bits + 1))");
    for (size_t i = 0; i < ql; ++i) out[i] |= i == top ? q[i] & ((limb(1) << k) - 1) : q[i];
    return true;
}

}  // namespace

size_t radix_int_limbs(unsigned base, uint64_t count) noexcept {
    cr::base_info b;
    (void)cr::base_info_of(base, b);
    return cr::limbs_for_bits(cr::power_bits(b.base_bound, count));
}

namespace {

// The quote and the run with the ladder's stored spectra st and the frames f (no_spectra and one width for the small
// trees, which never fork; the large ones plan both in their own frames, below, so the small ones keep a small
// machine-stack frame).
uint64_t int_bytes(const geometry &g, uint64_t count, const mul_rule &rule, const stored_ladder &st,
                   const tree_frames &f) noexcept {
    const unsigned top = split_of(count);
    uint64_t build;
    uint64_t storage = ladder_bytes(g, top, rule, build);
    for (unsigned k = 0; k <= top; ++k)
        if (st.on[k]) storage += st.sp[k].table_bytes + take_bytes(st.sp[k].spectrum_bytes), build = sbn4::algo::max(build, st.sp[k].forward_bytes);
    return storage + sbn4::algo::max(build, node_bytes(g, count, rule.threads ? rule.threads : 1, rule, f, st));
}
uint64_t int_bytes_small(const geometry &g, uint64_t count, const mul_rule &rule) noexcept {
    uint64_t perfect[1][64];
    tree_frames f{{}, 0, perfect};
    frames_of(g, split_of(count), rule.threads ? rule.threads : 1, true, rule, no_spectra, f);
    return int_bytes(g, count, rule, no_spectra, f);
}
[[gnu::noinline]] uint64_t int_bytes_stored(const geometry &g, uint64_t count, const mul_rule &rule) noexcept {
    stored_ladder st;
    plan_ladder(g, count, rule, st);
    uint64_t perfect[max_widths][64];
    tree_frames f{{}, 0, perfect};
    frames_of(g, split_of(count), rule.threads ? rule.threads : 1, false, rule, st, f);
    return int_bytes(g, count, rule, st, f);
}
bool int_run(const exec &e, limb *out, const uint8_t *digits, uint64_t count, const geometry &g, const cr::DigitPlan &dp,
             const mul_rule &rule, const stored_ladder &st, const tree_frames &f) noexcept {
    frame_scope scope(e.stack);
    const unsigned top = split_of(count);
    run r(g, digits, dp, rule, st, f);
    for (unsigned j = 0; j <= top; ++j) {
        const size_t cap = g.power(j);
        limb *p = e.stack.take<limb>(j < 2 ? cap : 2 * g.power(j - 1));
        if (j < 2) {
            const limb *src = radix_seed_power(g.b.odd, j);
            const size_t have = j ? 12 : 6;
            std::memcpy(p, src, sbn4::algo::min(cap, have) * sizeof(limb));
            if (cap > have) std::memset(p + have, 0, (cap - have) * sizeof(limb));
        } else {
            mul_by_rule(e, p, r.power[j - 1], g.power(j - 1), r.power[j - 1], g.power(j - 1), true, rule);
            for (size_t i = cap; i < 2 * g.power(j - 1); ++i) SBN4_INVARIANT(!p[i], "radix parse: a power within its capacity");
        }
        r.power[j] = p;
    }
    for (unsigned k = 0; k <= top; ++k) {   // the stored spectra (planned on one rank)
        if (!st.on[k]) continue;
        r.tables[k] = spectrum_tables(st.sp[k], e.stack, e.team);
        r.spec[k] = e.stack.take(size_t(st.sp[k].spectrum_bytes), 64);
        spectrum_forward(st.sp[k], r.tables[k], e, r.spec[k], r.power[k], g.power(k));
    }
    return &st == &no_spectra ? node<false>(r, e, out, 0, count) : node<true>(r, e, out, 0, count);
}
bool int_run_small(const exec &e, limb *out, const uint8_t *digits, uint64_t count, const geometry &g, const cr::DigitPlan &dp,
                   const mul_rule &rule) noexcept {
    uint64_t perfect[1][64];
    tree_frames f{{}, 0, perfect};
    frames_of(g, split_of(count), width_of(e), true, rule, no_spectra, f);
    return int_run(e, out, digits, count, g, dp, rule, no_spectra, f);
}
[[gnu::noinline]] bool int_run_stored(const exec &e, limb *out, const uint8_t *digits, uint64_t count, const geometry &g,
                                      const cr::DigitPlan &dp, const mul_rule &rule) noexcept {
    stored_ladder st;
    plan_ladder(g, count, rule, st);
    uint64_t perfect[max_widths][64];
    tree_frames f{{}, 0, perfect};
    frames_of(g, split_of(count), width_of(e), false, rule, st, f);
    return int_run(e, out, digits, count, g, dp, rule, st, f);
}

}  // namespace

uint64_t radix_parse_int_bytes(unsigned base, uint64_t count, const mul_rule &rule) noexcept {
    geometry g;
    SBN4_REQUIRE(cr::base_info_of(base, g.b) && g.b.odd > 1 && count >= 1, "radix parse: a base 3..63, not a power of two");
    (void)cr::base_info_of(base, g.b);
    if (count <= leaf_digits) return 0;
    return g.power(split_of(count)) >= stored_min_limbs ? int_bytes_stored(g, count, rule) : int_bytes_small(g, count, rule);
}

bool radix_parse_int(const exec &e, limb *out, const uint8_t *digits, uint64_t count, const cr::DigitPlan &dp,
                     const mul_rule &rule) noexcept {
    geometry g;
    (void)cr::base_info_of(dp.base, g.b);
    SBN4_REQUIRE(g.b.odd > 1 && count >= 1, "radix parse: a base 3..63, not a power of two");
    if (count <= leaf_digits) return cr::parse_integer_blocks(out, g.value(count), digits, count, leaf_digits, dp);
    return g.power(split_of(count)) >= stored_min_limbs ? int_run_stored(e, out, digits, count, g, dp, rule)
                                                        : int_run_small(e, out, digits, count, g, dp, rule);
}

size_t radix_parse_fraction_limbs(unsigned base, uint64_t int_digits, uint64_t bits) noexcept {
    cr::base_info b;
    (void)cr::base_info_of(base, b);
    return sbn4::algo::max<size_t>(1, cr::limbs_for_bits((int_digits ? cr::power_bits(b.base_bound, int_digits) : 0) + bits));
}

uint64_t radix_parse_fraction_bytes(unsigned base, uint64_t int_digits, uint64_t frac_digits, uint64_t bits,
                                    const mul_rule &rule) noexcept {
    cr::base_info b;
    SBN4_REQUIRE(cr::base_info_of(base, b) && b.odd > 1 && int_digits + frac_digits >= 1,
                 "radix parse: a base 3..63, not a power of two; a digit");
    uint64_t need = int_digits ? radix_parse_int_bytes(base, int_digits, rule) : 0;
    if (frac_digits && bits) {
        fraction_shape fs;
        fraction_shape_of(fs, base, frac_digits, bits, rule);
        need = sbn4::algo::max(need, fraction_bytes(fs));
    }
    return need;
}

bool radix_parse_fraction(const exec &e, limb *out, const uint8_t *digits, uint64_t int_digits, uint64_t frac_digits,
                          uint64_t bits, const cr::DigitPlan &dp, const mul_rule &rule) noexcept {
    cr::base_info b;
    SBN4_REQUIRE(cr::base_info_of(dp.base, b) && b.odd > 1 && int_digits + frac_digits >= 1,
                 "radix parse: a base 3..63, not a power of two; a digit");
    const size_t on = radix_parse_fraction_limbs(dp.base, int_digits, bits), lo = size_t(bits / 64);
    std::memset(out, 0, sbn4::algo::min(on, lo) * sizeof(limb));
    if (int_digits) {   // I 2^bits: I parsed at limb bits / 64, shifted in place
        const size_t ni = radix_int_limbs(dp.base, int_digits);
        SBN4_INVARIANT(lo + ni <= on, "radix parse: I within the output");
        if (!radix_parse_int(e, out + lo, digits, int_digits, dp, rule)) return false;
        std::memset(out + lo + ni, 0, (on - lo - ni) * sizeof(limb));
        if (const unsigned k = unsigned(bits % 64)) {
            const limb c = core::mul_1(out + lo, out + lo, ni, limb(1) << k);
            if (lo + ni < on) out[lo + ni] = c;
            else SBN4_INVARIANT(!c, "radix parse: I 2^bits within the output");
        }
    } else {
        std::memset(out + sbn4::algo::min(on, lo), 0, (on - sbn4::algo::min(on, lo)) * sizeof(limb));
    }
    if (!frac_digits) return true;
    if (!bits) return radix_first_invalid(digits + int_digits, frac_digits, dp) == frac_digits;
    fraction_shape fs;
    fraction_shape_of(fs, dp.base, frac_digits, bits, rule);
    return fraction_run(e, out, digits + int_digits, fs, dp, rule);
}

uint64_t radix_first_invalid(const uint8_t *digits, uint64_t count, const cr::DigitPlan &dp) noexcept {
    return cr::validate_digits(digits, size_t(count), dp.base, dp.identity ? nullptr : dp.decode);
}

}  // namespace sbn4::plan
