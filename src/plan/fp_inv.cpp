// SPDX-License-Identifier: LGPL-3.0-or-later
// fp inv above the inline S range: the Newton ladder (fp_method::newton, newton_spec; docs/proofs/fp-large.md §2) and
// the level steps rsqrt's, div's and sqrt's ladders share (the high product, the residual's sign, the update), the
// division by a short divisor's inverse (§8). The route and the other operations: plan/fp_parts.hpp.
#include "common/algo.hpp"
#include "plan/fp_parts.hpp"

namespace sbn4::plan {

// ---- inv above the S tier: the Newton ladder (fp_method::newton; docs/proofs/fp-large.md §2) ----

namespace fp_parts {

// The high product's method at k: the fmul route's (its methods are the high shape's).
fp_method high_method(int64_t k, const tuning &tu) noexcept {
    const fp_method m = fp_route_method(fp_route_op::mul, k, tu);
    return m == fp_method::s_kernel && k > core::fp::mul_max_limbs ? fp_method::full : m;
}

// The high product of two k-limb integers of any values (top limbs may be zero): h[0 .. k) with A B / B^k - h in
// (-1/B, 2) (docs/proofs/fp-large.md §2.3). s_kernel core::mulhigh (floor - {0, 1}); full the product's top
// half (floor); middle the window [k - 1, 2k) of [A, 0] x B cut by one limb (floor + {-1, 0, 1}): T + c = -1 at T = 0
// wraps to all ones, which no product reads (T <= B^(k+1) - 2B), so it is 0. The own buffers as fp_mul_query_method's
// for the high shape {k, k, k}; fails only for the frame (insufficient, needed 0: the caller's query has it) or as the
// products' fresh paths do, before writing h.
status high_fresh(fp_method m, const exec &e, limb *h, const limb *A, const limb *B, int64_t k, const tuning &tu) noexcept {
    if (m == fp_method::s_kernel) {
        core::mulhigh(h, A, B, size_t(k));
        return ok_status();
    }
    if (e.stack.room(1) < own_bytes(fp::mulshape{k, k, k, false}, m)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    if (m == fp_method::full) {
        limb *P = e.stack.take<limb>(size_t(2 * k));
        const status st = mul_call(e, P, A, size_t(k), B, size_t(k), tu);
        if (!st.ok()) return st;
        exec_copy(e, h, P + k, size_t(k));
        return ok_status();
    }
    limb *X = e.stack.take<limb>(size_t(middle_room(k))), *W = e.stack.take<limb>(size_t(k + 1));
    exec_copy(e, X, A, size_t(k));
    exec_zero(e, X + k, size_t(k));
    const status st = mulmid_fresh(e, W, X, size_t(2 * k), B, size_t(k), tu, X, size_t(middle_room(k)));
    if (!st.ok()) return st;
    if (W[k] == ~limb(0)) {
        int64_t i = 0;
        while (i < k && W[i] == ~limb(0)) ++i;
        if (i == k) {
            exec_zero(e, h, size_t(k));
            return ok_status();
        }
    }
    exec_copy(e, h, W + 1, size_t(k));
    return ok_status();
}

// inv's ladder, the seed first: ns[L] = k, ns[i - 1] = ceil((ns[i] + 2) / 2) (w = ns[i] - ns[i - 1] <= ns[i - 1] - 2),
// down to the first size the route gives the S kernel (fp_inline_max at the latest): ns[0], the seed. ty[i] the method
// of level i (ns[i - 1] -> ns[i]): `top` for the top level, the route at its size below (newton or newton_spec).
// Returns L.
int inv_ladder(int64_t k, fp_method top, const tuning &tu, int64_t *ns, fp_method *ty) noexcept {
    int64_t dn[inv_levels_max + 1];
    fp_method dt[inv_levels_max + 1];
    int c = 0;
    fp_method m = top;
    dn[c] = k, dt[c] = m, ++c;
    for (int64_t n = k;;) {
        n = (n + 3) / 2;
        m = n <= fp_inline_max ? fp_method::s_kernel : fp_route_method(fp_route_op::inv, n, tu);
        dn[c] = n, dt[c] = m, ++c;
        if (m == fp_method::s_kernel) break;
    }
    for (int i = 0; i < c; ++i) ns[i] = dn[c - 1 - i], ty[i] = dt[c - 1 - i];
    return c - 1;
}

}  // namespace fp_parts

namespace fp_parts {

quotes &add_high(quotes &q, int64_t kt, const mul_limits &rest, const tuning &tu) noexcept {
    fp_plan hp{};
    const status r = fp_mul_query_method(fp::mulshape{kt, kt, kt, false}, false, high_method(kt, tu), rest, hp, tu);
    q.add(r, hp.frame_bytes);
    return q;
}

}  // namespace fp_parts

namespace fp_parts {

// A newton_spec level n -> n' (docs/proofs/fp-large.md §2.8): X_n's spectrum once for the residual window, the middle
// product of [b_K, 0] (K + 1 limbs, K = n' + 2) by X_n, and the correction X_n F_w (kt = w + 2 limbs of F). PQ16: the
// residual's route's shape and ranks (else, the caller alone, the query's), the correction linear (n + kt = K limbs),
// each directly or folded (plan/spectrum.hpp). NTT48 (the residual's route its Flat middle product): the correction as
// the same middle product of [F_w, 0^(K + 1 - kt)] by X_n (one plan for both, §2.8). It runs where the residual is the
// window (nb > n) and one of them admits it (on a team: the route's); else the level is newton's. sp: the plan.
bool inv_spec(int64_t n, int64_t np, int64_t nb, unsigned width, spectrum_plan &sp, const tuning &tu) noexcept {
    if (nb <= n) return false;
    const int64_t K = np + 2, kt = np - n + 2;
    const spectrum_use uses[2] = {{uint64_t(K + 1), uint64_t(n), spectrum_mode::middle},
                                  {uint64_t(kt), uint64_t(n), spectrum_mode::linear}};
    const size_t spares[2] = {size_t(K + 3), 0};   // A is the middle use's spare
    const mulmid_spec_route rt = mulmid_route_spec(size_t(K + 1), size_t(n), width, tu);
    if ((rt.tier == mulmid_tier::pq16_ring || rt.tier == mulmid_tier::pq16_fold) &&
        spectrum_query_on(rt.shape, uses, 2, sp, tu, pq16_ranks(rt.width), spares).ok())
        return true;
    const bool bailey = rt.tier == mulmid_tier::ntt48_middle_bailey;
    if ((bailey || rt.tier == mulmid_tier::ntt48_middle) && spectrum_from_ntt48_middle(rt.ntt, sp)) {
        if (bailey) sp.ntt.rows_stored = 1;
        return true;
    }
    return width <= 1 && spectrum_query(0, uses, 2, sp, tu, 1, spares).ok();   // a team: only where its route runs PQ16
}

}  // namespace fp_parts

namespace {

// Its frame: the tables, the spectrum, the correction's product (K limbs; PQ16: in A, spent by then) and the forward's or
// an application's scratch (each one take; the window's middle use already quoted with A as its spare in inv_spec).
bool spec_product_in_a(const spectrum_plan &sp) noexcept { return sp.kind != uint8_t(spectrum_kind::ntt48); }
uint64_t spec_level_bytes(const spectrum_plan &sp, int64_t np) noexcept {
    const int64_t K = np + 2;
    const uint64_t uses = spec_product_in_a(sp) ? sp.apply_bytes : take_bytes(uint64_t(K) * sizeof(limb)) + sp.apply_bytes;
    return sp.table_bytes + take_bytes(sp.spectrum_bytes) + sbn4::algo::max(uses, sp.forward_bytes);
}

// A level's products within `rest` (quotes: ok, insufficient or another failure; bytes as quotes::bytes).
status inv_level_quote(fp_method t, int64_t n, int64_t np, int64_t nb, unsigned width, const mul_limits &rest,
                       uint64_t &bytes, const tuning &tu) noexcept {
    spectrum_plan sp;
    if (t == fp_method::newton_spec && inv_spec(n, np, nb, width, sp, tu)) {
        bytes = spec_level_bytes(sp, np);
        return rest.memory_bytes && bytes > rest.memory_bytes ? insufficient(bytes, rest.memory_bytes) : ok_status();
    }
    quotes q;
    if (nb <= n) add_mul(q, uint64_t(n), uint64_t(nb), false, rest, tu);
    else add_mulmid(q, uint64_t(np + 3), uint64_t(n), rest, tu, size_t(np + 5));   // A its spare
    const uint64_t hb = take_bytes(uint64_t(np - n + 2) * sizeof(limb));   // H, around the high product
    quotes r;
    add_high(r, np - n + 2, later_limits(rest, hb), tu);
    add_after(q, hb, r, rest);
    bytes = q.bytes;
    return q.st;
}

}  // namespace

namespace fp_parts {

// The residual from the window W = mulmid([b_K, 0], X) (len = w + 4 limbs): F = -signed(W) (docs/proofs/fp-large.md
// §2.2). |F| in place; returns F > 0 (x below 1 / b).
bool residual_window(const exec &e, limb *W, int64_t len) noexcept {
    const bool pos = W[len - 1] >> 63;
    if (pos) negate_on(e, W, len);
    return pos;
}

}  // namespace fp_parts

namespace {

// The exact residual (nb <= n): P = X b (n + nb limbs), E0 = -signed(P mod B^(nb+1)); |F| = |E0| B^(w + 3 - nb) in
// F[0 .. w + 4) (its low limbs cut when nb > w + 3). P's low limbs are overwritten. Returns E0 > 0.
bool residual_exact(limb *F, limb *P, int64_t nb, int64_t w) noexcept {
    const bool pos = P[nb] >> 63;
    if (pos) negate(P, nb + 1);
    const int64_t sh = w + 3 - nb;
    if (sh >= 0) {
        std::memset(F, 0, size_t(sh) * 8);
        std::memcpy(F + sh, P, size_t(nb + 1) * 8);
    } else {
        std::memcpy(F, P - sh, size_t(w + 4) * 8);
    }
    return pos;
}

// x' = X B^w + (pos ? H : -H): X in xp[w .. w + n), H w + 2 <= n limbs; positive overflow clamps to B^(w+n) - 1
// (1 / |b| <= B^e_top; docs/proofs/fp-large.md §2.4), no underflow (x' is near 1 / |b|).
// d[0 .. n) = ~s[0 .. n): on e's team as exec_copy (its first exec_copy_width ranks from exec_copy_min words).
struct not_job {
    limb *d;
    const limb *s;
    size_t n;
};
void not_part(void *p, unsigned rank, unsigned width) {
    const auto &j = *static_cast<const not_job *>(p);
    // (n / width rounded up: rounded down, a multiple of 8 left the last n % width limbs to nobody; 2026-11-03)
    const size_t chunk = ((j.n + width - 1) / width + 7) & ~size_t(7), begin = rank * chunk;
    for (size_t i = begin; i < j.n && i < begin + chunk; ++i) j.d[i] = ~j.s[i];
}

}  // namespace

namespace fp_parts {

void not_copy(const exec &e, limb *d, const limb *s, size_t n) noexcept {
    const unsigned w = e.team.width < exec_copy_width ? e.team.width : exec_copy_width;
    not_job j{d, s, n};
    if (n < exec_copy_min || !e.team.t || w < 2) not_part(&j, 0, 1);
    else team_run(team_part(e.team, 0, w), not_part, &j);
}

// negate on e's team (the complement in place by parts, then the one's carry, which stops at its first limb that does
// not overflow): 26M limbs on the caller took 9 ms of a 16-rank division at 52M limbs (bench/runs/2026-11-03_div)
void negate_on(const exec &e, limb *x, int64_t n) noexcept {
    not_copy(e, x, x, size_t(n));   // (elementwise: in place)
    (void)core::add_1(x, size_t(n), 1);
}

void newton_update(const exec &e, limb *xp, int64_t n, int64_t w, const limb *H, bool pos) noexcept {
    if (pos) {
        exec_copy(e, xp, H, size_t(w));
        limb c = core::add_n(xp + w, xp + w, H + w, 2);
        c = core::add_1(xp + w + 2, size_t(n - 2), c);
        if (c) std::memset(xp, 0xff, size_t(w + n) * 8);
        return;
    }
    not_copy(e, xp, H, size_t(w));
    const limb borrow = 1 - core::add_1(xp, size_t(w), 1);   // -H mod B^w borrows unless its low limbs are zero
    limb b = core::sub_n(xp + w, xp + w, H + w, 2, borrow);
    b = core::sub_1(xp + w + 2, size_t(n - 2), b);
    SBN4_INVARIANT(!b, "fp inv: a Newton level stays positive");
    (void)b;
}

// The ladder (the fresh path and the plan's execution): its buffers from e.stack, the products' fresh paths on what
// they leave. insufficient (needed 0: the query has it) before z is written; else z, out = 1 / b at k limbs.
status inv_run(const exec &e, fxr &out, limb *z, const fx &b, int64_t k, fp_method top, const tuning &tu) noexcept {
    SBN4_EXECUTION_SCOPE();
    int64_t ns[inv_levels_max + 1];
    fp_method ty[inv_levels_max + 1];
    const int L = inv_ladder(k, top, tu, ns, ty);
    const unsigned width = e.team.t ? e.team.width : 1;
    const int64_t nbf = fp::len(b.ns), nb = nbf < k + 2 ? nbf : k + 2, e_top = 1 - b.e;
    const limb *bd = b.d + (nbf - nb);   // the limbs the ladder reads: the top k + 2
    const inv_bufs sz = inv_sizes(ns, L, nb);
    if (e.stack.room(1) < inv_own_bytes(sz)) return insufficient(0, 0);
    frame_scope scope(e.stack);
    limb *X = e.stack.take<limb>(size_t(sz.x)), *A = e.stack.take<limb>(size_t(sz.a));
    limb *F = e.stack.take<limb>(size_t(sz.f));
    // The seed: the S kernel at ns[0] limbs (grid e_top - ns[0]), top-aligned in X; its stripped top limb 0, its short
    // route's B^e_top clamped to B^n - 1.
    int64_t n = ns[0];
    limb *xn = X + (sz.x - n);
    place_seed(xn, n, sbn4_fp_inv(xn, &b, 64 * (e_top - n) + 2), e_top);
    for (int i = 1; i <= L; ++i) {
        const int64_t np = ns[i], w = np - n, K = np + 2, kt = w + 2;
        limb *xp = i == L ? z : X + (sz.x - np);   // the top level writes z (untouched until here)
        spectrum_plan sp;
        if (ty[i] == fp_method::newton_spec && inv_spec(n, np, nb, width, sp, tu)) {
            if (e.stack.room(1) < spec_level_bytes(sp, np)) return insufficient(0, 0);
            frame_scope level(e.stack);
            const void *tab = spectrum_tables(sp, e.stack, e.team);
            void *spec = e.stack.take(size_t(sp.spectrum_bytes), 64);
            limb *R = spec_product_in_a(sp) ? A : e.stack.take<limb>(size_t(K));   // A: spent when R is written
            spectrum_forward(sp, tab, e, spec, xn, size_t(n));
            if (nb >= K && (sp.kind == uint8_t(spectrum_kind::ntt48) || !sp.folds)) {
                spectrum_apply(sp, tab, e, F, bd + (nb - K), size_t(K + 1), spec, xn, size_t(n),
                               spectrum_mode::middle, tu, A, size_t(K + 3), size_t(K));
            } else {
                if (nb >= K) {   // [b_K, 0] (b_K the top K limbs, zero-padded below a shorter b)
                    exec_copy(e, A, bd + (nb - K), size_t(K));
                } else {
                    exec_zero(e, A, size_t(K - nb));
                    exec_copy(e, A + (K - nb), bd, size_t(nb));
                }
                A[K] = 0;
                spectrum_apply(sp, tab, e, F, A, size_t(K + 1), spec, xn, size_t(n), spectrum_mode::middle, tu, A,
                               size_t(K + 3));   // the window (A: its spare)
            }
            const bool pos = residual_window(e, F, w + 4);
            const limb *Hk = R + n;   // H: the top kt limbs of X_n F_w
            if (sp.kind == uint8_t(spectrum_kind::ntt48)) {   // the same middle product: [F_w, 0^(K + 1 - kt)] X_n
                spectrum_apply(sp, tab, e, R, F + 2, size_t(K + 1), spec, xn, size_t(n), spectrum_mode::middle, tu,
                               nullptr, 0, size_t(kt));
                window_floor(R, w + 4);   // floor(X_n F_w / B^(n-1)) + c: H its limbs [1, kt + 1)
                Hk = R + 1;
            } else {
                spectrum_apply(sp, tab, e, R, F + 2, size_t(kt), spec, xn, size_t(n), spectrum_mode::linear, tu);   // X_n F_w
            }
            if (i == L) exec_copy(e, z + w, xn, size_t(n));
            newton_update(e, xp, n, w, Hk, pos);
            xn = xp, n = np;
            continue;
        }
        bool pos;
        status st;
        if (nb <= n) {   // e exact: X b
            st = mul_call(e, A, xn, size_t(n), bd, size_t(nb), tu);
            if (!st.ok()) return st;
            pos = residual_exact(F, A, nb, w);
        } else {         // the window of [b_K, 0] X (b_K the top K limbs, zero-padded below a shorter b)
            if (nb >= K) {
                st = mulmid_fresh(e, F, bd + (nb - K), size_t(K + 1), xn, size_t(n), tu, A, size_t(K + 3), size_t(K));
            } else {
                exec_zero(e, A, size_t(K - nb));
                exec_copy(e, A + (K - nb), bd, size_t(nb));
                A[K] = 0;
                st = mulmid_fresh(e, F, A, size_t(K + 1), xn, size_t(n), tu, A, size_t(K + 3));   // A: its spare
            }
            if (!st.ok()) return st;
            pos = residual_window(e, F, w + 4);
        }
        frame_scope correction(e.stack);
        limb *H = e.stack.take<limb>(size_t(kt));
        st = high_fresh(high_method(kt, tu), e, H, xn + (n - kt), F + 2, kt, tu);
        if (!st.ok()) return st;
        if (i == L) exec_copy(e, z + w, xn, size_t(n));
        newton_update(e, xp, n, w, H, pos);
        xn = xp, n = np;
    }
    int64_t zn = k, ze = e_top;
    if (!z[k - 1]) --zn, --ze;
    out = {ze, uint64_t(zn) | (b.ns & fp::sign_bit)};
    return ok_status();
}

}  // namespace fp_parts

// ---- short divisors (fp_method::short_div; docs/proofs/fp-large.md §8) ----

// 1 / b = B^(nb - eb) / D (D: b's nb limbs): z = floor(B^(k + nb - 1) / D) at grid e_top - k, k limbs, the top one
// nonzero (D < B^nb); D = B^(nb - 1) is B^e_top exactly.
fxr fp_inv_short(limb *z, const fx &b, int64_t k) noexcept {
    const int64_t nb = fp::len(b.ns), e_top = 1 - b.e;
    const uint64_t sign = b.ns & fp::sign_bit;
    SBN4_REQUIRE(nb <= fp_short_limbs && k >= 1, "fp inv short: a short divisor");
    if (nb == 1 ? b.d[0] == 1 : b.d[1] == 1 && b.d[0] == 0) {
        z[0] = 1;
        return {e_top + 1, 1 | sign};
    }
    limb r[2] = {0, 0};
    r[nb - 1] = 1;   // the remainder in B^(nb - 1) < D, then k zero limbs
    core::div_short(z, r, nullptr, 0, size_t(k), b.d, size_t(nb));
    return {e_top, uint64_t(k) | sign};
}

status fp_inv_query_method(int64_t k, int64_t nb, fp_method m, const mul_limits &lim, fp_plan &p,
                           const tuning &tu) noexcept {
    SBN4_COUNT_QUERY_KEY(fp_inv, uint64_t(k), uint64_t(nb), unsigned(m), lim.memory_bytes, lim.threads, &tu);
    fp_plan q{};
    q.k = k;
    q.kb = nb < k + 2 ? nb : k + 2;
    q.threads = lim.threads ? lim.threads : 1;
    q.op = uint8_t(fp_route_op::inv);
    q.method = uint8_t(m);
    status u;
    u.c = code::unsupported;
    if (k <= 0) {   // zero: nothing runs
        q.kb = 0;
        q.method = uint8_t(fp_method::s_kernel);
        p = q;
        return ok_status();
    }
    if (m == fp_method::s_kernel || m == fp_method::short_div) {
        if (m == fp_method::s_kernel ? k > core::fp::div_max_limbs : nb > fp_short_limbs) return u;
        p = q;
        return ok_status();
    }
    if (m != fp_method::newton && m != fp_method::newton_spec) return u;
    int64_t ns[inv_levels_max + 1];
    fp_method ty[inv_levels_max + 1];
    const int L = inv_ladder(k, m, tu, ns, ty);
    const uint64_t own = inv_own_bytes(inv_sizes(ns, L, q.kb));
    // the products on what the buffers leave (at least 1 byte: 0 would mean no limit); below the buffers, or when a
    // level does not fit, needed = the buffers and every level's smallest step
    const bool short_room = lim.memory_bytes && lim.memory_bytes < own;
    const mul_limits rest{!lim.memory_bytes ? 0 : short_room ? 1 : lim.memory_bytes - own ? lim.memory_bytes - own : 1,
                          lim.threads};
    uint64_t sub = 0;
    bool fit = !short_room;
    for (int i = 1; i <= L && fit; ++i) {
        uint64_t bytes = 0;
        const status r = inv_level_quote(ty[i], ns[i - 1], ns[i], q.kb, q.threads, rest, bytes, tu);
        if (r.c == code::insufficient) fit = false;
        else if (!r.ok()) return r;
        else sub = sbn4::algo::max(sub, bytes);
    }
    if (!fit) {
        uint64_t need = 0;
        for (int i = 1; i <= L; ++i) {
            uint64_t bytes = 0;
            const status r = inv_level_quote(ty[i], ns[i - 1], ns[i], q.kb, q.threads, mul_limits{1, lim.threads}, bytes, tu);
            if (!r.ok() && r.c != code::insufficient) return r;
            need = sbn4::algo::max(need, bytes);
        }
        return insufficient(own + need, lim.memory_bytes);
    }
    q.frame_bytes = own + sub;
    p = q;
    return ok_status();
}

status fp_inv_query(int64_t k, int64_t nb, const mul_limits &lim, fp_plan &p, const tuning &tu) noexcept {
    fp_method m = nb <= fp_short_limbs && k >= fp_short_div_min ? fp_method::short_div : fp_route_method(fp_route_op::inv, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::div_max_limbs) m = fp_method::newton;
    return fp_inv_query_method(k, nb, m, lim, p, tu);
}

fxr fp_inv_execute(const fp_plan &p, const exec &e, limb *z, const fx &b, const tuning &tu) noexcept {
    if (p.k <= 0) return {0, 0};
    if (fp_method(p.method) == fp_method::s_kernel) return sbn4_fp_inv(z, &b, 64 * (1 - b.e - p.k) + 2);
    SBN4_REQUIRE(sbn4::algo::min<int64_t>(fp::len(b.ns), p.k + 2) == p.kb, "fp inv: b of the plan's limbs");
    if (fp_method(p.method) == fp_method::short_div) return fp_inv_short(z, b, p.k);
    fxr out{};
    const status st = inv_run(e, out, z, b, p.k, fp_method(p.method), tu);
    SBN4_INVARIANT(st.ok(), "fp inv: the ladder within the plan's quote");
    (void)st;
    return out;
}

status fp_inv_fresh(const exec &e, fxr &out, limb *z, const fx &b, int64_t leps, const tuning &tu) noexcept {
    const int64_t k = fp::inv_need(b, leps);
    if (k <= 0) {
        out = {0, 0};
        return ok_status();
    }
    if (fp::len(b.ns) <= fp_short_limbs && k >= fp_short_div_min) {
        out = fp_inv_short(z, b, k);
        return ok_status();
    }
    fp_method m = fp_route_method(fp_route_op::inv, k, tu);
    if (m == fp_method::s_kernel && k > core::fp::div_max_limbs) m = fp_method::newton;
    if (m == fp_method::s_kernel) {
        out = sbn4_fp_inv(z, &b, leps);
        return ok_status();
    }
    const status st = inv_run(e, out, z, b, k, m, tu);
    if (st.ok() || st.c != code::insufficient) return st;
    // the frame's room did not hold the ladder: the query's status for it (needed: the smallest quote)
    fp_plan p;
    const uint64_t room = e.stack.room(1);
    const status q = fp_inv_query_method(k, fp::len(b.ns), m,
                                         mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, p, tu);
    SBN4_INVARIANT(!q.ok(), "fp inv: the fresh path fails only where the query does");
    return q;
}

}  // namespace sbn4::plan
