// SPDX-License-Identifier: LGPL-3.0-or-later
// What the fp operations above the inline S range share (plan/fp.hpp; docs/design/fp-large.md, docs/proofs/fp-large.md),
// internal to their files: plan/fp.cpp (the route, the entries a route runs, the plans' description), plan/fp_mul.cpp
// (the products), plan/fp_inv.cpp (inv's Newton ladder and the steps the other ladders share), plan/fp_rsqrt.cpp
// (rsqrt's Newton and Halley ladder), plan/fp_km.cpp (div and sqrt by one Karp-Markstein level, the division by a
// short divisor), plan/fp_root.cpp (km_root and short_root) and plan/fp_cbrt.cpp. Namespace fp_parts: what one of
// them defines and others call (each defined once); the anonymous namespace: the small helpers each file compiles
// inline.
#pragma once
#include "plan/fp.hpp"
#include "common/query_count.hpp"
#include "plan/linear.hpp"
#include "plan/spectrum.hpp"
#include "core/div_short.hpp"
#include "core/u52/u52.hpp"
#include "core/word.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

namespace fp_parts {

using fp::fx;
using fp::fxr;
using fp::limb;

// A level's products' quotes together: ok while each fits (bytes: the largest frame); insufficient once one does not
// (bytes: the largest of each one's frame or smallest step); any other failure at once.
struct quotes {
    status st = ok_status();
    uint64_t bytes = 0;
    bool hard = false;
    void add(const status &r, uint64_t frame) noexcept {
        if (hard) return;
        if (!r.ok() && r.c != code::insufficient) {
            st = r, hard = true;
            return;
        }
        bytes = sbn4::algo::max(bytes, r.ok() ? frame : r.needed);
        if (!r.ok()) st = r;
    }
};

// plan/fp_inv.cpp (their comments there)
fp_method high_method(int64_t k, const tuning &tu) noexcept;
status high_fresh(fp_method m, const exec &e, limb *h, const limb *A, const limb *B, int64_t k, const tuning &tu) noexcept;
int inv_ladder(int64_t k, fp_method top, const tuning &tu, int64_t *ns, fp_method *ty) noexcept;
quotes &add_high(quotes &q, int64_t kt, const mul_limits &rest, const tuning &tu) noexcept;
bool inv_spec(int64_t n, int64_t np, int64_t nb, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept;
void negate_on(const exec &e, limb *x, int64_t n) noexcept;
bool residual_window(const exec &e, limb *W, int64_t len) noexcept;
void not_copy(const exec &e, limb *d, const limb *s, size_t n) noexcept;
void newton_update(const exec &e, limb *xp, int64_t n, int64_t w, const limb *H, bool pos) noexcept;
status inv_run(const exec &e, fxr &out, limb *z, const fx &b, int64_t k, fp_method top, const tuning &tu) noexcept;

// plan/fp_rsqrt.cpp (their comments there)
int rsqrt_ladder(int64_t k, fp_method top, const tuning &tu, int64_t *ns, fp_method *ty) noexcept;
status rsqrt_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, fp_method top, const tuning &tu) noexcept;

// plan/fp_km.cpp (their comments there)
limb sub_from_on(const exec &e, limb *r, const limb *a, int64_t na, int64_t j0, int64_t len) noexcept;
bool km_spec_plan(int64_t h, const int64_t *kts, unsigned nkt, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept;

// plan/fp_root.cpp (their comments there)
status sqrt_ext_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, const tuning &tu) noexcept;
status sqrt_short_run(const exec &e, fxr &out, limb *z, const fx &x, int64_t k, const tuning &tu) noexcept;

}  // namespace fp_parts

using namespace fp_parts;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-const-variable"
namespace {

using fp::fx;
using fp::fxr;
using fp::limb;

// The method's own buffers, each a 64-byte aligned take (plan/mul.hpp take_bytes: its alignment included): the high
// shape's product (full), the zero-extended long window (two limbs more: the middle product's spare, its ring's result
// in it) and the window (middle).
constexpr int64_t middle_room(int64_t k) noexcept { return 2 * k + 2; }
uint64_t own_bytes(const fp::mulshape &s, fp_method m) noexcept {
    if (m == fp_method::full) return s.full ? 0 : take_bytes(uint64_t(2 * s.k) * sizeof(limb));
    if (m == fp_method::middle)
        return take_bytes(uint64_t(middle_room(s.k)) * sizeof(limb)) + take_bytes(uint64_t(s.k + 1) * sizeof(limb));
    return 0;
}

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status r;
    r.c = code::insufficient;
    r.about = subject::memory_bytes;
    r.needed = needed;
    r.limit = limit;
    return r;
}

// The result's exponent and length: the product's top position ea + eb, its limbs n (one zero limb at the top at most:
// the operands' top limbs are nonzero).
fxr finish(const limb *z, int64_t n, int64_t top, uint64_t sign) noexcept {
    if (!z[n - 1]) --n, --top;
    return {top, uint64_t(n) | sign};
}

constexpr int inv_levels_max = 64;

// The S kernel's seed at n limbs, top-aligned at xn (grid e_top - n): its stripped top limb 0; a value of B^e_top
// (inv's short route) clamped to B^n - 1 (docs/proofs/fp-large.md §2.1).
void place_seed(limb *xn, int64_t n, const fxr &s, int64_t e_top) noexcept {
    if (s.e > e_top) {
        std::memset(xn, 0xff, size_t(n) * 8);
        return;
    }
    const int64_t m0 = fp::len(s.ns);
    SBN4_INVARIANT(s.e - m0 == e_top - n, "fp: the seed at its grid");
    if (m0 < n) std::memset(xn + m0, 0, size_t(n - m0) * 8);
}

quotes &add_mul(quotes &q, uint64_t an, uint64_t bn, bool square, const mul_limits &rest, const tuning &tu) noexcept {
    mul_plan mp{};
    const status r = mul_query(an, bn, square, rest, mp, tu);
    q.add(r, mp.frame_bytes);
    return q;
}
quotes &add_mulmid(quotes &q, uint64_t an, uint64_t bn, const mul_limits &rest, const tuning &tu, size_t spare_room = 0) noexcept {
    mulmid_plan mp{};
    const status r = mulmid_query(an, bn, rest, mp, tu, spare_room);
    q.add(r, mp.frame_bytes);
    return q;
}
// A later phase's quotes r on what `later` bytes of its buffers (taken after the earlier phase) leave: the phase needs
// both. lim: the limits the earlier phase had; later_limits: the phase's.
mul_limits later_limits(const mul_limits &lim, uint64_t later) noexcept {
    return {!lim.memory_bytes ? 0 : lim.memory_bytes > later ? lim.memory_bytes - later : 1, lim.threads};
}
void add_after(quotes &q, uint64_t later, const quotes &r, const mul_limits &lim) noexcept {
    if (r.hard) {
        q.add(r.st, 0);
        return;
    }
    const uint64_t need = later + r.bytes;
    q.add(r.st.ok() && !(lim.memory_bytes && need > lim.memory_bytes) ? ok_status() : insufficient(need, lim.memory_bytes), need);
}

// The ladder's own buffers in limbs, each one take: X (the levels below the top, top-aligned), A (the residual's
// operand: the divisor's window with a zero limb on top, or the exact product X b), F (the residual, w + 4 limbs). H
// (the correction, w + 2 limbs) is a level's own, taken around its high product (a stored-spectrum level has none).
struct inv_bufs {
    int64_t x, a, f, h;
};
inv_bufs inv_sizes(const int64_t *ns, int L, int64_t nb) noexcept {
    inv_bufs s{ns[L - 1], 0, 0, 0};
    for (int i = 1; i <= L; ++i) {
        const int64_t n = ns[i - 1], np = ns[i], w = np - n;
        s.a = sbn4::algo::max(s.a, nb <= n ? n + nb : np + 5);   // [b_K, 0] and two limbs: the middle product's spare
        s.f = sbn4::algo::max(s.f, w + 4);
        s.h = sbn4::algo::max(s.h, w + 2);
    }
    return s;
}
uint64_t inv_own_bytes(const inv_bufs &s) noexcept {
    return take_bytes(uint64_t(s.x) * 8) + take_bytes(uint64_t(s.a) * 8) + take_bytes(uint64_t(s.f) * 8);
}

// The shape the plain product's route measured best for these operands (its PQ16 ring or fold; false for another tier):
// the stored spectrum takes it where it runs every use. width: the team's ranks the route uses (a PQ16 team: 2, 4 or
// 8; 1 the caller alone).
unsigned pq16_ranks(unsigned w) noexcept { return w >= 8 ? 8 : w >= 4 ? 4 : w >= 2 ? 2 : 1; }
bool mulmid_route_shape(int64_t an, int64_t bn, unsigned threads, const tuning &tu, core::pq16_shape &s,
                        unsigned &width) noexcept {
    mulmid_plan mp;
    if (!mulmid_query(uint64_t(an), uint64_t(bn), mul_limits{0, threads}, mp, tu).ok()) return false;
    if (mp.tier != uint8_t(mulmid_tier::pq16_ring) && mp.tier != uint8_t(mulmid_tier::pq16_fold)) return false;
    s = plan_shape(mp.product);
    width = pq16_ranks(mp.product.width);
    return true;
}
bool mul_route_shape(int64_t an, int64_t bn, unsigned threads, const tuning &tu, core::pq16_shape &s,
                     unsigned &width) noexcept {
    mul_plan mp;
    if (!mul_query(uint64_t(an), uint64_t(bn), false, mul_limits{0, threads}, mp, tu).ok()) return false;
    if (mp.tier != uint8_t(mul_tier::pq16) && mp.tier != uint8_t(mul_tier::pq16_fold)) return false;
    s = plan_shape(mp);
    width = pq16_ranks(mp.width);
    return true;
}

// Where the middle product an x bn's route is NTT48's middle product: the stored short side's plan on its primes and
// ranks, on the route's layout (Flat, or Bailey's: teams only, from about 365K limbs on 16 ranks, 740K on 8, 976K on 4,
// 2.1M on 2). On Bailey's layout the stored spectrum was left out at first (2026-10-26: its extra pass over the A planes
// against the column work it saves, whole calls up to +12 % at 0.96-1.2M on 16 ranks); with the plain levels inv on 16
// ranks ran 1.16-1.25 times its time on 8 at 393K-524K. With it (2026-10-30, bench/runs/2026-10-30_divmt fpw4/fpw5.tsv,
// one process, 5 passes, against the plain levels): inv 0.86-0.91 at 393K-655K on 16 ranks, 0.96-1.05 above; 0.87-0.95
// on 8 ranks, 0.96-1.0 on 4; fdiv 0.95-1.07 on 16 (geomean 1.0), 0.93-1.03 on 8, 0.98-1.03 on 4.
// Bailey's layout only on 2 .. 8 ranks: its stored spectrum (the rows and their columns written back, read again by each
// tile) saved more than it cost there and lost on one rank and across the two CCDs (2026-11-03, bench/runs/2026-11-03_div,
// divisions without : with it: W8 at 4M limbs 62.7 : 56.9 ms, W4 at 2M 42.5 : 41.5; W16 at 8M 73.7 : 78.0, at 52M
// 479 : 506; one rank at 16M, past the tables, 1.242 : 1.255 s).
bool mulmid_route_ntt48(int64_t an, int64_t bn, unsigned threads, const tuning &tu, spectrum_plan &sp) noexcept {
    mulmid_plan mp;
    if (!mulmid_query(uint64_t(an), uint64_t(bn), mul_limits{0, threads}, mp, tu).ok()) return false;
    const bool bailey = mp.tier == uint8_t(mulmid_tier::ntt48_middle_bailey);
    if (!bailey && mp.tier != uint8_t(mulmid_tier::ntt48_middle)) return false;
    const unsigned w = mp.product.ntt.width > 1 ? mp.product.ntt.width : 1;
    if (bailey && (w < 2 || w > 8)) return false;
    return spectrum_query_ntt48_middle(uint64_t(an), uint64_t(bn), mp.product.ntt.np, w, bailey, sp).ok();
}

// A middle product's window r (len limbs) of a value below B^(len - 1), c in [-1, 1]: all ones (the value 0 with c =
// -1) read as 0.
void window_floor(limb *r, int64_t len) noexcept {
    if (r[len - 1] == ~limb(0)) std::memset(r, 0, size_t(len) * 8);
}

// -x mod B^n in place.
void negate(limb *x, int64_t n) noexcept {
    for (int64_t i = 0; i < n; ++i) x[i] = ~x[i];
    (void)core::add_1(x, size_t(n), 1);
}

// The ladder's own buffers in limbs (0: not taken): Y (the levels below the top, top-aligned), F (the residual: Newton
// n + 2, Halley n' - n + 6) and a level's work area, its parts at 64-byte offsets in two phases (the residual's buffers
// are spent when the correction's are written): first S (Y^2; a Newton level's zero-extended to its residual's long
// operand n + n' + 4) and after it P (an exact residual's product S x, 2n + nx, for x of at most n limbs) or XA (x's
// window: a Newton level's zero-padded below, n' + 3; a Halley level's with n + 2 zero limbs above, n' + n + 5); then
// Halley's C (4 F +- 3 F^2, len limbs) and after it Q (the residual's top squared and its triple), PF (Y x C's window)
// in Q's place once C is made, H (the correction) in C's place once PF is; a Newton level's H in S's place.
struct rsqrt_bufs {
    int64_t y, f, work;
};
constexpr int64_t up8(int64_t n) noexcept { return (n + 7) & ~int64_t(7); }   // a limb offset at 64 bytes
// A level's work parts: [0] S, [1] P or XA (after S), [2] C, [3] Q / PF (after C), [4] H.
struct rsqrt_parts {
    int64_t at[5], need;
};
rsqrt_parts rsqrt_parts_of(fp_method ty, int64_t n, int64_t np, int64_t nx) noexcept {
    const int64_t w = np - n, K = np + 3;
    rsqrt_parts r{};
    if (ty == fp_method::halley) {
        const int64_t len = K - n + 3, lt = len - n + 3, second = nx <= n ? 2 * n + nx : K + n + 4;   // XA: and a spare
        r.at[0] = 0, r.at[1] = up8(2 * n), r.at[2] = 0, r.at[3] = up8(len), r.at[4] = 0;   // H: w + 4 <= len
        r.need = sbn4::algo::max(r.at[1] + second, r.at[3] + sbn4::algo::max(2 * lt + 1, n + len - 1));
    } else {
        const int64_t sn = nx <= n ? 2 * n : n + np + 6, second = nx <= n ? 2 * n + nx : nx < K ? K : 0;   // S: a spare
        r.at[0] = 0, r.at[1] = up8(sn), r.at[2] = r.at[3] = 0, r.at[4] = 0;   // H: w + 2 <= sn
        r.need = r.at[1] + second;
        (void)w;
    }
    return r;
}
rsqrt_bufs rsqrt_sizes(const int64_t *ns, const fp_method *ty, int L, int64_t nx) noexcept {
    rsqrt_bufs b{ns[L - 1], 0, 0};
    for (int i = 1; i <= L; ++i) {
        const int64_t n = ns[i - 1], np = ns[i], K = np + 3;
        b.f = sbn4::algo::max(b.f, ty[i] == fp_method::halley ? K - n + 3 : n + 2);
        b.work = sbn4::algo::max(b.work, rsqrt_parts_of(ty[i], n, np, nx).need);
    }
    return b;
}
uint64_t opt_take(int64_t limbs) noexcept { return limbs ? take_bytes(uint64_t(limbs) * 8) : 0; }
uint64_t rsqrt_own_bytes(const rsqrt_bufs &b) noexcept { return opt_take(b.y) + opt_take(b.f) + opt_take(b.work); }
limb *opt_take(frame &f, int64_t limbs) noexcept { return limbs ? f.take<limb>(size_t(limbs)) : nullptr; }

// h = floor(h / 2) over n limbs.
void halve(limb *h, int64_t n) noexcept {
    for (int64_t i = 0; i + 1 < n; ++i) h[i] = (h[i] >> 1) | (h[i + 1] << 63);
    h[n - 1] >>= 1;
}

// div's sizes: h = ceil((k + 3) / 2) (the reciprocal's and q0's limbs), K = k + 2 (b's window), kt = k + 3 - h; buffers
// Y, Q0 (h), A ([b_K, 0], K + 1, or the exact product q0 b, h + nb; then Q, k + 1: q at the guard limb), W (the
// residual, K - h + 2; also a's padded top), H (kt; none with y's spectrum: its products' buffer holds it).
struct div_bufs {
    int64_t h, kt, y, q0, a, w, hh, q;
};
div_bufs div_sizes(int64_t k, int64_t nb, bool spec = false) noexcept {   // A: [b_K, 0] and the middle product's spare
    const int64_t h = (k + 4) / 2, K = k + 2, kt = k + 3 - h;
    return {h, kt, h, h, sbn4::algo::max(nb <= h ? nb + h : K + 3, k + 1), K - h + 2, spec ? 0 : kt, 0};
}
// Y before the reciprocal (its result); the rest after it.
uint64_t div_first_bytes(const div_bufs &s) noexcept { return opt_take(s.y); }
uint64_t div_later_bytes(const div_bufs &s) noexcept {
    return opt_take(s.q0) + opt_take(s.a) + opt_take(s.w) + opt_take(s.hh) + opt_take(s.q);
}
uint64_t div_own_bytes(const div_bufs &s) noexcept { return div_first_bytes(s) + div_later_bytes(s); }
// The products' buffer: PQ16 the linear product (2h limbs); NTT48 the zero-extended factor (2h + 1) and the window (h + 2).
int64_t km_spec_limbs(const spectrum_plan &sp, int64_t h) noexcept {
    return sp.kind == uint8_t(spectrum_kind::ntt48) ? 3 * h + 3 : 2 * h;
}
// What the spectrum holds through the level (the tables and the spectrum, each one take), and the products' buffer,
// taken around each application (the residual's product runs in its place).
uint64_t spec_hold_bytes(const spectrum_plan &sp) noexcept { return sp.table_bytes + take_bytes(sp.spectrum_bytes); }
uint64_t spec_products_bytes(const spectrum_plan &sp, int64_t h) noexcept {
    return take_bytes(uint64_t(km_spec_limbs(sp, h)) * sizeof(limb));
}
// The level's need beyond the hold: the forward, an application with its products' buffer, or the residual's `bytes`.
uint64_t spec_level_need(const spectrum_plan &sp, int64_t h, uint64_t bytes) noexcept {
    return sbn4::algo::max(sbn4::algo::max(spec_products_bytes(sp, h) + sp.apply_bytes, sp.forward_bytes), bytes);
}
// Whether div / sqrt by m on `width` ranks hold y's spectrum (sp its plan).
bool div_spec(fp_method m, int64_t k, int64_t nb, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    const div_bufs sz = div_sizes(k, nb);
    return m == fp_method::km_spec && km_spec_plan(sz.h, &sz.kt, 1, width, sp, tu);
}

// sqrt's sizes: h = ceil((k + 5) / 2) (the inverse root's and s0's limbs), L = h + 3 (the residual's window), kt =
// k + 2 + c0 - h (c0 = ex + 2 e_top_r: 1 for odd exponents, 2 for even; the buffers for 2); Y, S0 (h), P (S0^2, 2h; also
// x's padded top; then Q, k + 2 <= 2h: s at the guard limb, a zero top limb for c0 = 1), W (L), H (kt; none with y's
// spectrum: its products' buffer holds it).
struct sqrt_bufs {
    int64_t h, y, s0, p, w, hh, q;
};
sqrt_bufs sqrt_sizes(int64_t k, bool spec = false) noexcept {
    const int64_t h = (k + 6) / 2;
    return {h, h, h, 2 * h, h + 3, spec ? 0 : k + 4 - h, 0};
}
// Y before the inverse root (its result); the rest after it.
uint64_t sqrt_first_bytes(const sqrt_bufs &s) noexcept { return opt_take(s.y); }
uint64_t sqrt_later_bytes(const sqrt_bufs &s) noexcept {
    return opt_take(s.s0) + opt_take(s.p) + opt_take(s.w) + opt_take(s.hh) + opt_take(s.q);
}
uint64_t sqrt_own_bytes(const sqrt_bufs &s) noexcept { return sqrt_first_bytes(s) + sqrt_later_bytes(s); }
bool sqrt_spec(fp_method m, int64_t k, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    const int64_t h = sqrt_sizes(k).h, kts[2] = {k + 3 - h, k + 4 - h};   // kt for odd and even exponents
    return m == fp_method::km_spec && km_spec_plan(h, kts, 2, width, sp, tu);
}

// km_root's buffers (the method and its buffers: plan/fp_root.cpp sqrt_ext_run)
struct sqrt_ext_bufs {
    int64_t s0, y, a, w, pr, q;
};
sqrt_ext_bufs sqrt_ext_sizes(int64_t k) noexcept {
    const int64_t h0 = fp_sqrt_root_seed, hy = k + 5 - h0;
    return {h0, hy, k + 7, hy + 1, 2 * hy + 1, k + 1};   // A: and the middle product's spare
}
uint64_t sqrt_ext_own_bytes(const sqrt_ext_bufs &s) noexcept {
    return opt_take(s.s0) + opt_take(s.y) + opt_take(s.a) + opt_take(s.w) + opt_take(s.pr) + opt_take(s.q);
}
status sqrt_ext_quote(int64_t k, const mul_limits &rest, uint64_t &bytes, const tuning &tu) noexcept {
    const int64_t h0 = fp_sqrt_root_seed, hy = k + 5 - h0;
    quotes q;
    add_mulmid(q, uint64_t(k + 5), uint64_t(h0), rest, tu, size_t(k + 7));   // A its spare
    add_mul(q, uint64_t(hy + 1), uint64_t(hy), false, rest, tu);
    bytes = q.bytes;
    return q.st;
}

// y's k + 2 limbs and the product x y's k + 2 + nx.
uint64_t sqrt_short_own_bytes(int64_t k, int64_t nx) noexcept {
    return take_bytes(uint64_t(k + 2) * sizeof(limb)) + take_bytes(uint64_t(k + 2 + nx) * sizeof(limb));
}

}  // namespace
#pragma clang diagnostic pop

}  // namespace sbn4::plan
