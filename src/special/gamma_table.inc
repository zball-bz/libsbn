// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of special/gamma.cpp's translation unit, included there at its place inside the file's anonymous namespace (not
// a header of its own: it uses what the file and the parts before it define). The table route for small precisions
// (1/Gamma(1 + u) from special/gen/rgamma_taylor.hpp, Stirling's rf_rect; docs/proofs/gamma-fn.md 11). Before it: the
// reflection in special/gamma.cpp; after it: special/gamma_low.inc.

// ---------------------------------------------------------------------------------------------------------------
// Small precisions (docs/proofs/gamma-fn.md 11): 1/Gamma(1 + u) = R(u) = 1 + t(u), t = sum_{i>=1} c_i u^i from the
// generated table (special/gen/rgamma_taylor.hpp), x = r + u: Gamma(x) = rf(1 + u, r - 1) / R (r >= 1), (-1)^|r| / (R u
// rf(1 - u, |r|)) (r <= 0); log|Gamma(x)| = log rf - log1p(t) (r = 2: log1p(u) - log1p(t)), -log1p(t) - log|u| - log rf.

namespace tg = special::gen;

// the terms at a bits for |u| <= 2^-lu: the least n with te_n - n lu <= -a - 2 (te_i - i lu does not increase), 0 past
// the table
int tab_terms(int64_t a, int64_t lu) noexcept {
    auto ok = [&](int i) { return int64_t(tg::rgamma_coefs[i].te) - int64_t(i) * lu <= -a - 2; };
    if (!ok(tg::rgamma_count)) return 0;
    int lo = 1, hi = tg::rgamma_count;   // ok(hi)
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (ok(mid)) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
int64_t tab_guard(int n) noexcept { return int64_t(std::bit_width(unsigned(4 * n))) + 3; }   // 2^g >= 32 n

// out = (-1)^an A + (-1)^bn B (magnitudes from the same lowest limb; out apart from both, room max(na, nb) + 1): out's
// length (its top limb nonzero; 0 for zero), its sign in *on
int64_t fix_add(limb *out, const limb *A, int64_t na, bool an, const limb *Bv, int64_t nb, bool bn, bool *on) noexcept {
    while (na && !A[na - 1]) --na;
    while (nb && !Bv[nb - 1]) --nb;
    if (an != bn) {
        int c = na != nb ? (na > nb ? 1 : -1) : 0;
        for (int64_t i = na - 1; !c && i >= 0; --i) c = A[i] != Bv[i] ? (A[i] > Bv[i] ? 1 : -1) : 0;
        if (!c) return *on = false, 0;
        if (c < 0) std::swap(A, Bv), std::swap(na, nb), std::swap(an, bn);
        limb b = core::sub_n(out, A, Bv, size_t(nb));
        for (int64_t i = nb; i < na; ++i) {
            const limb ai = A[i];
            out[i] = ai - b, b = ai < b;
        }
        while (na && !out[na - 1]) --na;
        *on = an;
        return na;
    }
    if (na < nb) std::swap(A, Bv), std::swap(na, nb);
    limb c = core::add_n(out, A, Bv, size_t(nb));
    for (int64_t i = nb; i < na; ++i) {
        const limb v = A[i] + c;
        c = v < c, out[i] = v;
    }
    out[na] = c;
    *on = an;
    return na + int64_t(c);
}

// t = sum_{i<n} c_i u^i (n >= 2) on the grid B^-L0 within 2^-(a + 1) of R(u) - 1 (11.2): Horner from c_(n-1), s_i = c_i +
// u s_(i+1) on the grid B^-L_i, L_i = ceil((a + g - i lu) / 64), each product the high part of s's and u's top limbs
// (core::mulhigh; s's limbs below its grid and u's below its last are zeros), every step < 4 units of its grid. |u| <=
// 2^-lu (u.e <= 0); S: L1 + 3 limbs (positions -L1 - 1 .. 1), U: L0 + 2, P: L1 + 2, tz: L0 + 2.
fx tab_t(const fx &u, int64_t lu, int64_t a, int n, limb *S, limb *U, limb *P, limb *tz) noexcept {
    const int64_t g = tab_guard(n);
    auto Lof = [&](int64_t i) { return (a + g - i * lu + 63) >> 6; };
    const int64_t L0 = Lof(0), L1 = Lof(1), SLO = -L1 - 1, NU = L0 + 2;
    std::memset(S, 0, size_t(L1 + 3) * 8);
    const int64_t hu = u.e, nu = fp::len(u.ns);
    const bool uneg = (u.ns & fp::sign_bit) != 0;
    {
        const int64_t k = sbn4::algo::min(nu, NU);
        std::memset(U, 0, size_t(NU - k) * 8);
        std::memcpy(U + (NU - k), u.d + (nu - k), size_t(k) * 8);
    }
    auto spos = [&](int64_t pos) { return S + (pos - SLO); };
    auto upos = [&](int64_t pos) { return U + (pos - hu + NU); };
    auto coef = [&](int i, int64_t lo, const limb *&cd) {   // c_i's limbs at positions >= lo
        const tg::rgamma_coef &ce = tg::rgamma_coefs[i];
        const int64_t clo = int64_t(ce.hi) - int64_t(ce.len), cnt = int64_t(ce.hi) - lo;
        cd = tg::rgamma_limbs + ce.off + (lo - clo);
        return cnt > 0 ? cnt : int64_t(0);
    };
    int64_t lo = -Lof(n - 1);
    const limb *cd = nullptr;
    int64_t cnt = coef(n - 1, lo, cd);
    while (cnt && !cd[cnt - 1]) --cnt;
    if (cnt) std::memcpy(spos(lo), cd, size_t(cnt) * 8);
    int64_t hi = lo + cnt;
    bool sneg = tg::rgamma_coefs[n - 1].neg != 0;
    for (int i = n - 2; i >= 1; --i) {
        const int64_t ln = -Lof(i), np = hi > lo ? hi + hu - ln : 0;
        if (np > 0) core::mulhigh(P, spos(hi - np), upos(hu - np), size_t(np));
        cnt = coef(i, ln, cd);
        bool on = false;
        const int64_t k = fix_add(spos(ln), cd, cnt, tg::rgamma_coefs[i].neg != 0, P, np > 0 ? np : 0, sneg != uneg, &on);
        lo = ln, hi = ln + k, sneg = on;
    }
    const int64_t ln = -L0, np = hi > lo ? hi + hu - ln : 0;
    if (np <= 0) return fx{tz, 0, 0};
    core::mulhigh(tz, spos(hi - np), upos(hu - np), size_t(np));
    int64_t tn = np;
    while (tn && !tz[tn - 1]) --tn;
    if (!tn) return fx{tz, 0, 0};
    return fx{tz, ln + tn, uint64_t(tn) | (sneg != uneg ? fp::sign_bit : 0)};
}

// The same for a <= 64 K - 9 (K = 2, 3, 4) in fixed point: every value K limbs in units of 2^-(64 K - 4) with its sign,
// u's top K limbs U = floor(|u| B^K), C_i = floor(|c_i| 2^(64 K - 4)) (the stored floor's limbs at positions -K .. -1,
// shifted), each product l0::mulhigh_u128<K> (within 2 units of |s| u), each step < 3.125 units: t within 5.25 units <
// 2^-(a + 2) (11.2). tz: K limbs.
template <int K> fx tab_t_fixed(const fx &u, int n, limb *tz) noexcept {
    limb U[K];
    const int64_t nu = fp::len(u.ns);
    for (int k = 0; k < K; ++k) {   // position k - K
        const int64_t j = int64_t(k - K) - u.e + nu;
        U[k] = j >= 0 && j < nu ? u.d[j] : 0;
    }
    const bool uneg = (u.ns & fp::sign_bit) != 0;
    auto coef = [&](int i, limb *c) {
        const tg::rgamma_coef &ce = tg::rgamma_coefs[i];
        const int64_t lo = int64_t(ce.hi) - int64_t(ce.len);
        limb t[K];
        for (int k = 0; k < K; ++k) {
            const int64_t pos = k - K;
            t[k] = pos >= lo && pos < ce.hi ? tg::rgamma_limbs[ce.off + (pos - lo)] : 0;
        }
        for (int k = 0; k < K; ++k) c[k] = (t[k] >> 4) | (k + 1 < K ? t[k + 1] << 60 : 0);
        return ce.neg != 0;
    };
    limb S[K];
    bool sn = coef(n - 1, S);
    for (int i = n - 2; i >= 1; --i) {
        limb P[K], C[K];
        core::l0::mulhigh_u128<K>(P, S, U);
        const bool pn = sn != uneg, cn = coef(i, C);
        if (pn == cn) {
            unsigned long long cy = 0;
            for (int k = 0; k < K; ++k) S[k] = __builtin_addcll(C[k], P[k], cy, &cy);
            sn = cn;
        } else {   // the larger magnitude minus the smaller
            int cmp = 0;
            for (int k = K - 1; k >= 0 && !cmp; --k) cmp = C[k] != P[k] ? (C[k] > P[k] ? 1 : -1) : 0;
            const limb *A = cmp >= 0 ? C : P, *B = cmp >= 0 ? P : C;
            unsigned long long bw = 0;
            for (int k = 0; k < K; ++k) S[k] = __builtin_subcll(A[k], B[k], bw, &bw);
            sn = cmp > 0 ? cn : cmp < 0 ? pn : false;
        }
    }
    limb T[K];
    core::l0::mulhigh_u128<K>(T, S, U);
    for (int k = K - 1; k >= 0; --k) tz[k] = (T[k] << 4) | (k ? T[k - 1] >> 60 : 0);   // |t| < 1: T < 2^(64 K - 4)
    int64_t tn = K, e = 0;
    while (tn && !tz[tn - 1]) --tn, --e;
    if (!tn) return fx{tz, 0, 0};
    return fx{tz, e, uint64_t(tn) | (sn != uneg ? fp::sign_bit : 0)};
}

// psi's table part (proof 14.1): R'(u) = D = sum_{i>=1} i c_i u^(i-1). The terms: the least n with te_n - (n - 1) lu +
// bit_width(n) <= -a - 2 (te_i bounds the weighted tail: sum_{j>=n} j |c_j| |u|^(j-1) <= n |u|^(n-1) 2^te_n); 0 past the
// table (a scan: the bit_width term is not monotone)
int tab_terms_d(int64_t a, int64_t lu) noexcept {
    for (int i = 2; i <= tg::rgamma_count; ++i)
        if (int64_t(tg::rgamma_coefs[i].te) - int64_t(i - 1) * lu + int64_t(std::bit_width(unsigned(i))) <= -a - 2) return i;
    return 0;
}
int64_t tab_guard_d(int n) noexcept { return 2 * int64_t(std::bit_width(unsigned(n))) + 4; }   // 2^g >= 8 n (n + 3)

// D within 2^-(a + 1) (n >= 2): Horner on the coefficients i c_i (the stored floor on the step's grid times i: < i
// units), s_i = i c_i + u s_(i+1) on B^-L_i, L_i = ceil((a + g - (i - 1) lu) / 64), each step < (3 + i) units; D = s_1.
// S: L1 + 4 limbs (positions -L1 - 1 .. 2), U: L1 + 2, P: L1 + 2, C: L1 + 4, dz: L1 + 4.
fx tab_d(const fx &u, int64_t lu, int64_t a, int n, limb *S, limb *U, limb *P, limb *C, limb *dz) noexcept {
    const int64_t g = tab_guard_d(n);
    auto Lof = [&](int64_t i) { return (a + g - (i - 1) * lu + 63) >> 6; };
    const int64_t L1 = Lof(1), SLO = -L1 - 1, NU = L1 + 2;
    std::memset(S, 0, size_t(L1 + 4) * 8);
    const int64_t hu = u.e, nu = fp::len(u.ns);
    const bool uneg = (u.ns & fp::sign_bit) != 0;
    {
        const int64_t k = sbn4::algo::min(nu, NU);
        std::memset(U, 0, size_t(NU - k) * 8);
        std::memcpy(U + (NU - k), u.d + (nu - k), size_t(k) * 8);
    }
    auto spos = [&](int64_t pos) { return S + (pos - SLO); };
    auto upos = [&](int64_t pos) { return U + (pos - hu + NU); };
    auto coef = [&](int i, int64_t lo) {   // i c_i's limbs at positions >= lo into C: their count
        const tg::rgamma_coef &ce = tg::rgamma_coefs[i];
        const int64_t clo = int64_t(ce.hi) - int64_t(ce.len), cnt = int64_t(ce.hi) - lo;
        if (cnt <= 0) return int64_t(0);
        C[cnt] = core::mul_1(C, tg::rgamma_limbs + ce.off + (lo - clo), size_t(cnt), limb(i));
        int64_t k = cnt + 1;
        while (k && !C[k - 1]) --k;
        return k;
    };
    int64_t lo = -Lof(n - 1);
    int64_t cnt = coef(n - 1, lo);
    if (cnt) std::memcpy(spos(lo), C, size_t(cnt) * 8);
    int64_t hi = lo + cnt;
    bool sneg = tg::rgamma_coefs[n - 1].neg != 0;
    for (int i = n - 2; i >= 1; --i) {
        const int64_t ln = -Lof(i), np = hi > lo ? hi + hu - ln : 0;
        if (np > 0) core::mulhigh(P, spos(hi - np), upos(hu - np), size_t(np));
        cnt = coef(i, ln);
        bool on = false;
        const int64_t k = fix_add(spos(ln), C, cnt, tg::rgamma_coefs[i].neg != 0, P, np > 0 ? np : 0, sneg != uneg, &on);
        lo = ln, hi = ln + k, sneg = on;
    }
    const int64_t dn = hi - lo;
    if (dn <= 0) return fx{dz, 0, 0};
    std::memcpy(dz, spos(lo), size_t(dn) * 8);
    return fx{dz, hi, uint64_t(dn) | (sneg ? fp::sign_bit : 0)};
}

// The same in fixed point for a <= 64 K - 10 (K = 2, 3, 4; tab_t_fixed's units): i C_i (< 1.32 2^(64 K - 4): K limbs),
// each step < 2.125 + i units, D within 8.25 units < 2^-(a + 2). dz: K + 1 limbs.
template <int K> fx tab_d_fixed(const fx &u, int n, limb *dz) noexcept {
    limb U[K];
    const int64_t nu = fp::len(u.ns);
    for (int k = 0; k < K; ++k) {
        const int64_t j = int64_t(k - K) - u.e + nu;
        U[k] = j >= 0 && j < nu ? u.d[j] : 0;
    }
    const bool uneg = (u.ns & fp::sign_bit) != 0;
    auto coef = [&](int i, limb *c) {
        const tg::rgamma_coef &ce = tg::rgamma_coefs[i];
        const int64_t lo = int64_t(ce.hi) - int64_t(ce.len);
        limb t[K];
        for (int k = 0; k < K; ++k) {
            const int64_t pos = k - K;
            t[k] = pos >= lo && pos < ce.hi ? tg::rgamma_limbs[ce.off + (pos - lo)] : 0;
        }
        unsigned __int128 cy = 0;
        for (int k = 0; k < K; ++k) {
            const limb w = (t[k] >> 4) | (k + 1 < K ? t[k + 1] << 60 : 0);
            cy += (unsigned __int128)w * limb(i);
            c[k] = limb(cy), cy >>= 64;
        }
        return ce.neg != 0;
    };
    limb S[K];
    bool sn = coef(n - 1, S);
    for (int i = n - 2; i >= 1; --i) {
        limb P[K], C[K];
        core::l0::mulhigh_u128<K>(P, S, U);
        const bool pn = sn != uneg, cn = coef(i, C);
        if (pn == cn) {
            unsigned long long cy = 0;
            for (int k = 0; k < K; ++k) S[k] = __builtin_addcll(C[k], P[k], cy, &cy);
            sn = cn;
        } else {
            int cmp = 0;
            for (int k = K - 1; k >= 0 && !cmp; --k) cmp = C[k] != P[k] ? (C[k] > P[k] ? 1 : -1) : 0;
            const limb *A = cmp >= 0 ? C : P, *B = cmp >= 0 ? P : C;
            unsigned long long bw = 0;
            for (int k = 0; k < K; ++k) S[k] = __builtin_subcll(A[k], B[k], bw, &bw);
            sn = cmp > 0 ? cn : cmp < 0 ? pn : false;
        }
    }
    // D = S 2^-(64 K - 4) = (16 S) B^-K: K + 1 limbs at positions -K .. 0
    dz[K] = S[K - 1] >> 60;
    for (int k = K - 1; k >= 0; --k) dz[k] = (S[k] << 4) | (k ? S[k - 1] >> 60 : 0);
    int64_t dn = K + 1, e = 1;
    while (dn && !dz[dn - 1]) --dn, --e;
    if (!dn) return fx{dz, 0, 0};
    return fx{dz, e, uint64_t(dn) | (sn ? fp::sign_bit : 0)};
}

// rf(v, m) and its derivative (rf_fix's numbers, proof 14.2): A = rf, A1 = rf' in fixed point with A's exponent (A1 / A
// = sum 1 / (v + k) < 16: one more limb), each block's B = sum a_i V_i and B' = sum i a_i V_(i-1); A1 <- A1 B + A B', A <-
// A B, both cut by A's normalization. K <= rf_jet_max. ws: 16 (K + 2) + 16 limbs; az: K + 3, adz: K + 4.
inline constexpr int rf_jet_max = 48;
int rf_jet_limbs(int64_t bits, uint64_t m) noexcept {   // the relative bits wanted on H = A1 / A
    return int((bits + 24 + int64_t(std::ceil(std::log2(50.0 * double(m) + 300))) + 63) / 64);
}
void rf_jet(const fx &v, uint64_t r, int K, limb *ws, limb *az, limb *adz, fx &A_out, fx &D_out) noexcept {
    const int M = K + 1;
    limb *V = ws, *pr = V + 5 * M, *Bv = pr + 2 * M + 4, *Bd = Bv + M + 2, *A = Bd + M + 2, *A1 = A + M + 1;
    limb *P1 = A1 + M + 2, *P2 = P1 + 2 * M + 4, *P3 = P2 + 2 * M + 4;
    std::memset(V, 0, size_t(5 * M) * 8);
    V[K] = 1;
    const int64_t nv = fp::len(v.ns);
    for (int k = 0; k < M; ++k) {
        const int64_t j = int64_t(k - K) - v.e + nv;
        V[M + k] = j >= 0 && j < nv ? v.d[j] : 0;
    }
    for (int i = 2; i <= 4; ++i) {
        core::mul_basecase(pr, V + (i - 1) * M, size_t(M), V + M, size_t(M));
        std::memcpy(V + i * M, pr + K, size_t(M) * 8);
    }
    // x[0 .. n) (top limb nonzero) and y (ny limbs, same scale): A = the top M limbs of x << lz, A1 = y the same way (M + 1)
    auto norm = [&](const limb *x, int n, const limb *y, int ny) {
        const int top = n - 1, lz = __builtin_clzll(x[top]);
        for (int k = M - 1, src = top; k >= 0; --k, --src) {
            const limb hi = src >= 0 ? x[src] : 0, lo = src >= 1 ? x[src - 1] : 0;
            A[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
        }
        for (int k = M, src = top + 1; k >= 0; --k, --src) {
            const limb hi = src >= 0 && src < ny ? y[src] : 0, lo = src >= 1 && src - 1 < ny ? y[src - 1] : 0;
            A1[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
        }
        return 64 * (int64_t(top) + 1 - M - K) - lz;
    };
    int64_t ea = 0;
    bool first = true;
    for (uint64_t j0 = 0; j0 < r; j0 += 4) {
        const int mb = int(sbn4::algo::min<uint64_t>(4, r - j0));
        limb a[5] = {1, 0, 0, 0, 0};
        for (int t = 0; t < mb; ++t) {
            const limb ct = j0 + limb(t);
            for (int i = t + 1; i >= 1; --i) a[i] = a[i - 1] + ct * a[i];
            a[0] *= ct;
        }
        std::memset(Bv, 0, size_t(M + 2) * 8), std::memset(Bd, 0, size_t(M + 2) * 8);
        Bv[K] = a[0];
        for (int i = 1; i <= mb; ++i) {
            Bv[M] += core::addmul_1(Bv, V + i * M, size_t(M), a[i]);
            for (int t = 0; t < i; ++t) Bd[M] += core::addmul_1(Bd, V + (i - 1) * M, size_t(M), a[i]);   // i a_i V_(i-1)
        }
        int nb = M + 1;
        while (!Bv[nb - 1]) --nb;
        int nd = M + 1;
        while (nd && !Bd[nd - 1]) --nd;
        if (first) {
            ea = norm(Bv, nb, Bd, M + 1);
            first = false;
            continue;
        }
        // P1 = A1 Bv + A Bd (2 M + 3 limbs), P3 = A Bv
        std::memset(P1, 0, size_t(2 * M + 4) * 8), std::memset(P2, 0, size_t(2 * M + 4) * 8);
        core::mul_basecase(P1, A1, size_t(M + 1), Bv, size_t(nb));
        if (nd) {
            core::mul_basecase(P2, A, size_t(M), Bd, size_t(nd));
            const limb cy = core::add_n(P1, P1, P2, size_t(M + nd));
            core::add_1(P1 + M + nd, size_t(2 * M + 3 - (M + nd)), cy);
        }
        std::memset(P3, 0, size_t(2 * M + 4) * 8);
        core::mul_basecase(P3, A, size_t(M), Bv, size_t(nb));
        int np = M + nb;
        while (!P3[np - 1]) --np;
        ea += norm(P3, np, P1, 2 * M + 3);
    }
    // A 2^ea and A1 2^ea as fx: ea = 64 q + sh
    const int64_t q = ea >= 0 ? ea / 64 : -((-ea + 63) / 64), sh = ea - 64 * q;
    auto emit = [&](limb *dst, const limb *x, int n) {   // x << sh on n + 1 limbs at positions q ..
        dst[n] = sh ? x[n - 1] >> (64 - sh) : 0;
        for (int k = n - 1; k >= 0; --k) dst[k] = sh ? (x[k] << sh) | (k ? x[k - 1] >> (64 - sh) : 0) : x[k];
        int64_t len = n + 1, e = q + n + 1;
        while (len && !dst[len - 1]) --len, --e;
        return fx{dst, e, uint64_t(len)};
    };
    A_out = emit(az, A, M);
    D_out = emit(adz, A1, M + 1);
}

// rf(v, r) = v (v + 1) ... (v + r - 1) for v in [1/2, 3/2] (exact, v.e <= 1) on K <= 8 fraction limbs (11.4): M = K + 1
// limb fixed point (one integer limb), V_i = v^i (i <= 4) truncated (V_i within i units of B^-K); blocks of 4 factors,
// each block's integer polynomial prod (y + j0 + t) = sum a_i y^i (a_i < 2^64 for r < 2^14) against the V_i (every term
// positive and v^i >= 2^-4: the block's relative error below 4 2^4 B^-K); the running product's mantissa M limbs
// (normalized, truncated: 2 B^-K relative each), its exponent apart; v cut to K fraction limbs (2 B^-K relative per
// factor). Relative error below (66 nb + 2 r) B^-K < (19 r + 70) B^-K: K from rf_small_limbs keeps it below
// 2^-(pw + 16). bz: M + 2 limbs.
int rf_small_limbs(int64_t pw, uint64_t r) noexcept {
    return int((pw + 16 + int64_t(std::ceil(std::log2(19.0 * double(r) + 70))) + 63) / 64);
}
template <int K> fx rf_small(const fx &v, uint64_t r, limb *bz) noexcept {
    constexpr int M = K + 1;
    limb V[5][M] = {};
    V[0][K] = 1;
    const int64_t nv = fp::len(v.ns);
    for (int k = 0; k < M; ++k) {   // position k - K
        const int64_t j = int64_t(k - K) - v.e + nv;
        V[1][k] = j >= 0 && j < nv ? v.d[j] : 0;
    }
    auto mulfix = [&](limb *out, const limb *a, const limb *b) {   // floor-ish(a b / B^K), M limbs (values below 2^64 B^0)
        limb p[2 * M] = {};
        for (int i = 0; i < M; ++i) {
            unsigned __int128 c = 0;
            for (int j = 0; j < M; ++j) {
                c += (unsigned __int128)a[i] * b[j] + p[i + j];
                p[i + j] = limb(c), c >>= 64;
            }
            p[i + M] = limb(c);
        }
        for (int k = 0; k < M; ++k) out[k] = p[K + k];
    };
    for (int i = 2; i <= 4; ++i) mulfix(V[i], V[i - 1], V[1]);
    limb A[M] = {};
    int64_t ea = 0;   // the product = A 2^ea (A's top limb normalized)
    bool first = true;
    for (uint64_t j0 = 0; j0 < r; j0 += 4) {
        const int mb = int(sbn4::algo::min<uint64_t>(4, r - j0));
        limb a[5] = {1, 0, 0, 0, 0};
        for (int t = 0; t < mb; ++t) {   // a(y) *= (y + j0 + t)
            const limb ct = j0 + limb(t);
            for (int i = t + 1; i >= 1; --i) a[i] = a[i - 1] + ct * a[i];
            a[0] *= ct;
        }
        limb Bv[M + 1] = {};   // sum a_i V_i, in units of B^-K
        for (int i = 0; i <= mb; ++i) {
            unsigned __int128 c = 0;
            for (int k = 0; k < M; ++k) {
                c += (unsigned __int128)a[i] * V[i][k] + Bv[k];
                Bv[k] = limb(c), c >>= 64;
            }
            Bv[M] += limb(c);
        }
        if (first) {   // A = Bv normalized to M limbs
            int top = M;
            while (!Bv[top]) --top;
            const int lz = __builtin_clzll(Bv[top]);
            // the top M limbs of Bv << lz, from limb top down
            for (int k = M - 1, src = top; k >= 0; --k, --src) {
                const limb hi = src >= 0 ? Bv[src] : 0, lo = src >= 1 ? Bv[src - 1] : 0;
                A[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
            }
            ea = 64 * (int64_t(top) + 1 - M - K) - lz;
            first = false;
            continue;
        }
        limb p[2 * M + 1] = {};
        for (int i = 0; i < M; ++i) {
            unsigned __int128 c = 0;
            for (int j = 0; j < M + 1; ++j) {
                c += (unsigned __int128)A[i] * Bv[j] + p[i + j];
                p[i + j] = limb(c), c >>= 64;
            }
            p[i + M + 1] = limb(c);
        }
        int top = 2 * M;
        while (!p[top]) --top;
        const int lz = __builtin_clzll(p[top]);
        for (int k = M - 1, src = top; k >= 0; --k, --src) {
            const limb hi = src >= 0 ? p[src] : 0, lo = src >= 1 ? p[src - 1] : 0;
            A[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
        }
        ea += 64 * (int64_t(top) + 1 - M - K) - lz;
    }
    // A 2^ea as an fx: ea = 64 q + sh, A << sh on M + 1 limbs at positions q ..
    const int64_t q = ea >= 0 ? ea / 64 : -((-ea + 63) / 64), sh = ea - 64 * q;
    bz[M] = sh ? A[M - 1] >> (64 - sh) : 0;
    for (int k = M - 1; k >= 0; --k) bz[k] = sh ? (A[k] << sh) | (k ? A[k - 1] >> (64 - sh) : 0) : A[k];
    int64_t n = M + 1, e = q + M + 1;
    while (!bz[n - 1]) --n, --e;
    return fx{bz, e, uint64_t(n)};
}

// rf_small for 8 < K <= rf_fix_max fraction limbs (the same numbers and bound; the products by core::mul_basecase, the
// block sums by core::addmul_1). ws: 9 (K + 1) + 8 limbs; bz: K + 3.
inline constexpr int rf_fix_max = 20;   // (above it rf_rect: bench/runs/2026-11-09_gamma gr.cpp)
fx rf_fix(const fx &v, uint64_t r, int K, limb *ws, limb *bz) noexcept {
    const int M = K + 1;
    limb *V = ws, *pr = V + 5 * M, *Bv = pr + 2 * M + 2, *A = Bv + M + 2;
    std::memset(V, 0, size_t(5 * M) * 8);
    V[K] = 1;
    const int64_t nv = fp::len(v.ns);
    for (int k = 0; k < M; ++k) {
        const int64_t j = int64_t(k - K) - v.e + nv;
        V[M + k] = j >= 0 && j < nv ? v.d[j] : 0;
    }
    for (int i = 2; i <= 4; ++i) {
        core::mul_basecase(pr, V + (i - 1) * M, size_t(M), V + M, size_t(M));
        std::memcpy(V + i * M, pr + K, size_t(M) * 8);
    }
    // the top M limbs of x[0 .. n) (its top limb nonzero) shifted to a normalized mantissa into A; its exponent shift
    auto norm = [&](const limb *x, int n) {
        const int top = n - 1, lz = __builtin_clzll(x[top]);
        for (int k = M - 1, src = top; k >= 0; --k, --src) {
            const limb hi = src >= 0 ? x[src] : 0, lo = src >= 1 ? x[src - 1] : 0;
            A[k] = lz ? (hi << lz) | (lo >> (64 - lz)) : hi;
        }
        return 64 * (int64_t(top) + 1 - M - K) - lz;
    };
    int64_t ea = 0;
    bool first = true;
    for (uint64_t j0 = 0; j0 < r; j0 += 4) {
        const int mb = int(sbn4::algo::min<uint64_t>(4, r - j0));
        limb a[5] = {1, 0, 0, 0, 0};
        for (int t = 0; t < mb; ++t) {
            const limb ct = j0 + limb(t);
            for (int i = t + 1; i >= 1; --i) a[i] = a[i - 1] + ct * a[i];
            a[0] *= ct;
        }
        std::memset(Bv, 0, size_t(M + 1) * 8);
        Bv[K] = a[0];
        for (int i = 1; i <= mb; ++i) Bv[M] += core::addmul_1(Bv, V + i * M, size_t(M), a[i]);
        int nb = M + 1;
        while (!Bv[nb - 1]) --nb;
        if (first) {
            ea = norm(Bv, nb);
            first = false;
            continue;
        }
        core::mul_basecase(pr, A, size_t(M), Bv, size_t(nb));
        int np = M + nb;
        while (!pr[np - 1]) --np;
        ea += norm(pr, np);   // (pr = A Bv in units of 2^ea B^-K: norm counts the B^-K)
    }
    const int64_t q = ea >= 0 ? ea / 64 : -((-ea + 63) / 64), sh = ea - 64 * q;
    bz[M] = sh ? A[M - 1] >> (64 - sh) : 0;
    for (int k = M - 1; k >= 0; --k) bz[k] = sh ? (A[k] << sh) | (k ? A[k - 1] >> (64 - sh) : 0) : A[k];
    int64_t n = M + 1, e = q + M + 1;
    while (!bz[n - 1]) --n, --e;
    return fx{bz, e, uint64_t(n)};
}

// the table route's numbers
struct tab_shape {
    bool use = false, zero = false, pole = false;
    tsplit sp;
    double lres = 0;          // log2 |f| (an upper bound)
    int64_t pw = 0;           // relative bits (Gamma, 1/Gamma), -leps + 8 (log|Gamma|)
    int64_t a = 0, lu = 1;    // t's absolute bits; |u| <= 2^-lu
    int64_t ug = 0;           // u~'s grid (bits): |u - u~| < 2^ug
    int n = 0;                // terms (n < 2: t = 0)
    int nd = 0;               // psi: D's terms
    uint64_t m = 0;           // rf's factors
    size_t Lw = 0, Lu = 0;    // a working value's limbs; u~'s
    int Kj = 0;               // psi: rf_jet's limbs
};
// |r| up to this: the table route, above it Stirling (the measured crossover, bench/runs/2026-11-09_gamma gr.cpp: with
// a context covering the call X = 66 (pw / 64)^0.45, 67 .. 331 measured at 64 .. 2240 bits, interpolated between powers
// of two; without one, Stirling building its own, 2500); probes override it
inline constexpr int64_t tab_rmax_limit = int64_t(1) << 14;   // (rf_small's coefficients)
// psi's (its jet makes the table route dearer, Stirling cheap for large x): with a context X = 31 (pw / 64)^0.35 (31 ..
// 100 measured at 64 .. 2240 bits), without one 800 (700 .. 1300 measured)
#ifdef SBN4_GAMMA_TAB_RMAX
int64_t tab_rmax(int64_t, bool, bool) noexcept { return sbn4::algo::min<int64_t>(SBN4_GAMMA_TAB_RMAX, tab_rmax_limit - 1); }
#else
int64_t tab_rmax(int64_t pw, bool ctx, bool psi) noexcept {
    if (!ctx) return psi ? 800 : 2500;
    static constexpr int64_t T[] = {48, 66, 90, 124, 169, 231, 316, 432};   // 66 (2^k / 64)^0.45, k = 5 .. 12
    static constexpr int64_t TP[] = {25, 31, 40, 50, 64, 82, 104, 132};     // 31 (2^k / 64)^0.35
    const int64_t *t = psi ? TP : T;
    const int64_t q = sbn4::algo::clamp<int64_t>(pw, 32, 4095), k = int64_t(std::bit_width(uint64_t(q))) - 1;
    return t[k - 5] + (t[k - 4] - t[k - 5]) * (q - (int64_t(1) << k)) / (int64_t(1) << k);
}
#endif

tab_shape tab_shape_of(const fx &x, int64_t leps, gamma_fn fn, const gamma_ctx *ctx) noexcept {
    tab_shape c;
    if (!fp::len(x.ns)) return c.pole = true, c;
    if (x.e >= 2) return c;
    c.sp = tsplit_of(x);
    const tsplit &sp = c.sp;
    if (sp.uzero && sp.r <= 0) return c.pole = true, c;
    if (sp.r >= tab_rmax_limit || sp.r <= -tab_rmax_limit) return c;
    const bool psi = fn == gamma_fn::digamma, absl = psi || fn == gamma_fn::lgamma;   // (absolute targets)
    c.lres = psi ? lres_psi_split(sp) : lres_of(fn, sp.uzero ? lgam2(double(sp.r)) : lg_split(sp));
    if (c.lres + 2 < double(leps)) return c.use = true, c.zero = true, c;
    c.pw = sbn4::algo::max<int64_t>(16, absl ? -leps + 8 : int64_t(std::ceil(c.lres - double(leps))) + 8);
    {   // (Stirling's working bits are pw + 4; psi's context needs pw + 8)
        const int64_t X = tab_rmax(c.pw, ctx && ctx->p >= c.pw + (psi ? 8 : 4), psi);
        if (sp.r > X || sp.r < -X) return c;
    }
    c.a = psi ? -leps + 7 : fn == gamma_fn::lgamma ? -leps + 6 : c.pw;
    c.m = sp.r >= 2 ? uint64_t(sp.r - 1) : sp.r <= -1 ? uint64_t(-sp.r) : 0;
    if (psi) {   // the jet's limbs (H = sum 1/(v + k) < 16, wanted on 2^(leps - 5)); c_1 alone for an integer x
        c.Kj = rf_jet_limbs(-leps + 9, c.m);
        if (c.m >= 2 && c.Kj > rf_jet_max) return c;
        if (sp.uzero && c.a + 8 > tg::rgamma_prec + tg::rgamma_guard - 1) return c;
    }
    const double mag = 16 + (sp.uzero ? 0.0 : std::log2(double(std::abs(sp.lgu)) + 2));   // log|u|, log rf below 2^mag
    c.Lw = size_t((double(c.pw) + 64 + mag + sbn4::algo::max(0.0, c.lres)) / 64) + 6;
    if (sp.uzero) return c.use = true, c;   // x = r >= 1: R = 1, rf exact
    c.lu = sbn4::algo::max<int64_t>(1, -sp.lgu - 1);
    c.n = tab_terms(c.a, c.lu);
    if (!c.n) return c;
    if (c.n >= 2 && c.a + tab_guard(c.n) - c.lu > tg::rgamma_prec + tg::rgamma_guard - 1) return c;
    if (psi) {   // D's terms and coverage (f_1 = a + g_d)
        c.nd = tab_terms_d(c.a, c.lu);
        if (!c.nd || c.a + tab_guard_d(c.nd) > tg::rgamma_prec + tg::rgamma_guard - 1) return c;
    }
    // u~: |psi(x)| <= 1/|u| + 1.97 + 2.7 + ln|r| = Psi (|psi(1 + u)| <= 1.97, sum 1/(k -+ u) <= 2.7 + ln|r|); |u - u~| Psi
    // within 2^-(pw + 2) (relative) or 2^(leps - 5) (log2 Psi <= max(-lgu, 5) + 1: ln|r| + 4.7 < 2^5 for |r| < 2^14)
    static_assert(tab_rmax_limit <= (int64_t(1) << 14));
    const int64_t lpsi = sbn4::algo::max<int64_t>(-sp.lgu, 5) + 1;
    c.ug = (fn == gamma_fn::lgamma ? leps - 5 : -c.pw - 2) - lpsi;
    // psi: |psi'(x)| <= 1/u^2 + 1.65 + 4.9 (the reflection's sum 1/(k -+ u)^2 <= 2 zeta(2) + 4 for |u| <= 1/2) <=
    // 2^(max(-2 lgu, 3) + 1); |u - u~| psi' within 2^(leps - 6)
    if (psi) c.ug = leps - 6 - (sbn4::algo::max<int64_t>(-2 * sp.lgu, 3) + 1);
    c.Lu = size_t(sbn4::algo::max<int64_t>(0, (sp.lgu - c.ug) / 64)) + 3;
    c.use = true;
    return c;
}

template <bool M> bool run_tab(mem<M> &m, const exec &e, const tab_shape &c, const fx &x, int64_t leps, gamma_fn fn,
                               fxr &out, limb *z) noexcept {
    ops o{e};
    const tsplit &sp = c.sp;
    const size_t Lw = 2 * c.Lw + 8;
    limb ow = 1;
    const fx one{&ow, 1, 1};
    // u~ (exact on its grid): f, or 1 - f
    limb *ub = m.take(size_t(sp.nf) + 2);
    fx u{nullptr, 0, 0};
    if constexpr (!M) {
        if (!sp.uzero) {
            fx mag{x.d, sp.ef, uint64_t(sp.nf)};
            if (sp.upper) {   // B^nf - F (ef = 0)
                limb cy = 1;
                for (int64_t i = 0; i < sp.nf; ++i) {
                    const limb v = ~x.d[i] + cy;
                    cy = cy && !x.d[i], ub[i] = v;
                }
                int64_t nn = sp.nf, ee = 0;
                while (!ub[nn - 1]) --nn, --ee;
                mag = fx{ub, ee, uint64_t(nn)};
            }
            mag = trunc_view(mag, c.ug);
            u = fx{mag.d, mag.e, mag.ns | (sp.uneg ? fp::sign_bit : 0)};
        }
    }
    // t = R(u~) - 1
    const int64_t g = c.n >= 2 ? tab_guard(c.n) : 0;
    const int64_t L0 = sbn4::algo::max<int64_t>(1, (c.a + g + 63) >> 6), L1 = sbn4::algo::max<int64_t>(1, (c.a + g - c.lu + 63) >> 6);
    limb *S = m.take(size_t(L1) + 3), *U = m.take(size_t(L0) + 2), *P = m.take(size_t(L1) + 2), *tz = m.take(size_t(L0) + 2);
    fx t{nullptr, 0, 0};
    if constexpr (!M) {
        if (c.n >= 2) {
            if (c.a <= 64 * 2 - 9) t = tab_t_fixed<2>(u, c.n, tz);
            else if (c.a <= 64 * 3 - 9) t = tab_t_fixed<3>(u, c.n, tz);
            else if (c.a <= 64 * 4 - 9) t = tab_t_fixed<4>(u, c.n, tz);
            else t = tab_t(u, c.lu, c.a, c.n, S, U, P, tz);
        }
    }
    // R = 1 + t (exact), v = 1 + u~ (r >= 2) or 1 - u~ (r <= -1) on the grid max(u~'s, -pw - 40) (psi: leps - 24; proof
    // 11.3): within vz's room (1 - u~ exactly for a tiny u~ is longer: 1 - 2^-3906 wrote 61 limbs past a 24-limb room)
    limb *rz = m.take(size_t(L0) + 3), *vz = m.take(c.Lu + 3);
    fx R{nullptr, 0, 0}, v{nullptr, 0, 0};
    if constexpr (!M) {
        R = ops::add(rz, one, t, -64 * L0 - 64);
        if (c.m) {
            const int64_t gv = sbn4::algo::max<int64_t>(64 * (u.e - int64_t(fp::len(u.ns))) - 64, fn == gamma_fn::digamma ? leps - 24 : -c.pw - 40);
            v = sp.uzero ? one : ops::add(vz, one, u, gv, sp.r <= -1);
        }
    }
    if (fn == gamma_fn::digamma) {   // psi(x) = -D / R + H (r >= 1), -D / R - 1/u + H (r <= 0) (proof 14.1)
        const int64_t gd = tab_guard_d(sbn4::algo::max(c.nd, 2));
        const int64_t Ld = sbn4::algo::max<int64_t>(1, (c.a + gd + 63) >> 6);
        limb *Sd = m.take(size_t(Ld) + 4), *Ud = m.take(size_t(Ld) + 2), *Pd = m.take(size_t(Ld) + 2), *Cd = m.take(size_t(Ld) + 4),
             *dz = m.take(size_t(Ld) + 4);
        limb *ws = c.m >= 2 ? m.take(size_t(16 * (c.Kj + 2) + 16)) : nullptr, *az = m.take(size_t(c.Kj) + 3), *adz = m.take(size_t(c.Kj) + 4);
        limb *k1 = m.take(Lw), *k2 = m.take(Lw), *k3 = m.take(Lw), *k4 = m.take(Lw), *k5 = m.take(Lw);
        if constexpr (!M) {
            fx D{nullptr, 0, 0};
            if (sp.uzero) {   // D = c_1 on the grid -(a + 8)
                const tg::rgamma_coef &ce = tg::rgamma_coefs[1];
                const int64_t clo = int64_t(ce.hi) - int64_t(ce.len), lo = -((c.a + 8 + 63) >> 6);
                D = fx{tg::rgamma_limbs + ce.off + (lo - clo), ce.hi, uint64_t(ce.hi - lo) | (ce.neg ? fp::sign_bit : 0)};
            } else if (c.a <= 64 * 2 - 10) D = tab_d_fixed<2>(u, c.nd, dz);
            else if (c.a <= 64 * 3 - 10) D = tab_d_fixed<3>(u, c.nd, dz);
            else if (c.a <= 64 * 4 - 10) D = tab_d_fixed<4>(u, c.nd, dz);
            else D = tab_d(u, c.lu, c.a, c.nd, Sd, Ud, Pd, Cd, dz);
            fx res = o.div(k1, D, R, leps - 5);   // psi(1 + u) = -D / R
            if (fp::len(res.ns)) res.ns ^= fp::sign_bit;
            if (c.m >= 2) {   // H = rf'(v, m) / rf(v, m)
                fx A{nullptr, 0, 0}, A1{nullptr, 0, 0};
                rf_jet(v, c.m, c.Kj, ws, az, adz, A, A1);
                const fx H = o.div(k2, A1, A, leps - 5);
                res = ops::add(k3, res, H, leps - 4);
            } else if (c.m == 1) {
                const fx H = o.div(k2, one, v, leps - 5);
                res = ops::add(k3, res, H, leps - 4);
            }
            if (sp.r <= 0) {   // - 1/u
                const fx iu = o.div(k4, one, u, leps - 5);
                res = ops::add(k5, res, iu, leps - 4, true);
            }
            const fx tr = trunc_view(res, leps - 1);
            if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
            out = fxr{tr.e, tr.ns};
        }
        return o.ok;
    }
    // rf(v, m) relative 2^-(pw + 15.2)
    fx RF = v;
    double lrf = 0;
    const int Kr = rf_small_limbs(c.pw, c.m);
    limb *bz = m.take(12);
    if (c.m >= 2 && Kr <= 8) {
        if constexpr (!M) {
            switch (Kr) {
            case 0: case 1: case 2: RF = rf_small<2>(v, c.m, bz); break;
            case 3: RF = rf_small<3>(v, c.m, bz); break;
            case 4: RF = rf_small<4>(v, c.m, bz); break;
            case 5: RF = rf_small<5>(v, c.m, bz); break;
            case 6: RF = rf_small<6>(v, c.m, bz); break;
            case 7: RF = rf_small<7>(v, c.m, bz); break;
            default: RF = rf_small<8>(v, c.m, bz); break;
            }
            lrf = l2fx(RF) + 1e-9;
        }
    } else if (c.m >= 2 && Kr <= rf_fix_max) {
        limb *ws = m.take(size_t(9 * (Kr + 1) + 8)), *fz = m.take(size_t(Kr) + 3);
        if constexpr (!M) {
            RF = rf_fix(v, c.m, Kr, ws, fz);
            lrf = l2fx(RF) + 1e-9;
        }
    } else if (c.m >= 2) {
        const double vd = sp.r >= 2 ? 1 + sp.ud : 1 - sp.ud;
        RF = rf_rect(m, o, v, vd, std::log2(vd), c.m, c.pw, c.Lw, lrf);
    } else if (c.m == 1) {
        lrf = std::log2(sp.r >= 2 ? 1 + sp.ud : 1 - sp.ud) + 1e-9;
    }
    limb *k1 = m.take(Lw), *k2 = m.take(Lw), *k3 = m.take(Lw), *k4 = m.take(Lw);
    if constexpr (!M) {
        const int64_t pw = c.pw;
        fx res{nullptr, 0, 0};
        const bool flip = sp.r <= 0 && (-sp.r) % 2 == 1;   // (-1)^|r|
        if (fn == gamma_fn::lgamma) {
            fx L1p{nullptr, 0, 0};
            if (fp::len(t.ns)) {
                fxr lr{0, 0};
                if (!fp::log1p(e, lr, k1, t, leps - 5).ok()) o.ok = false;
                L1p = fx{k1, lr.e, lr.ns};
            }
            fx A{nullptr, 0, 0};   // the other terms: log rf, log1p(u), -log|u| - log rf
            if (sp.r == 2) {
                if (fp::len(u.ns)) {   // (x = 2: 0)
                    fxr lr{0, 0};
                    if (!fp::log1p(e, lr, k2, u, leps - 5).ok()) o.ok = false;
                    A = fx{k2, lr.e, lr.ns};
                }
            } else if (sp.r >= 3) {
                A = o.log(k2, RF, leps - 5);
            } else if (sp.r <= 0) {
                const fx au{u.d, u.e, uint64_t(fp::len(u.ns))};
                A = o.log(k2, au, leps - 5);
                A.ns ^= fp::len(A.ns) ? fp::sign_bit : 0;
                if (c.m) A = ops::add(k3, A, o.log(k4, RF, leps - 5), leps - 4, true);
            }
            res = ops::add(k4, A, L1p, leps - 4, true);
        } else {
            // magnitudes: R in [0.56, 1.13], u~ in [2^lgu, 2^(lgu + 1)), RF <= 2^lrf
            const bool inv = fn == gamma_fn::rgamma;
            if (sp.r >= 1) {
                if (inv) res = c.m ? o.div(k1, R, RF, leps - 2) : R;
                else res = c.m ? o.div(k1, RF, R, leps - 2) : o.div(k1, one, R, leps - 2);
            } else {
                fx D = o.mul(k2, R, u, sp.lgu - pw - 6);
                if (inv) {
                    res = c.m ? o.mul(k1, D, RF, leps - 2) : o.mul(k1, R, u, leps - 2);
                } else {
                    if (c.m) D = o.mul(k3, D, RF, ifloor(double(sp.lgu) + lrf) - pw - 6);
                    res = o.div(k1, one, D, leps - 2);
                }
                if (flip && fp::len(res.ns)) res.ns ^= fp::sign_bit;
            }
        }
        const fx tr = trunc_view(res, leps - 1);
        if (fp::len(tr.ns)) std::memcpy(z, tr.d, size_t(fp::len(tr.ns)) * 8);
        out = fxr{tr.e, tr.ns};
    }
    return o.ok;
}

uint64_t tab_frame(const tab_shape &c, const fx &x, int64_t leps, gamma_fn fn) noexcept {
    if (c.zero) return 0;
    mem<true> m;
    frame df;
    exec dummy{df};
    fxr o{0, 0};
    run_tab(m, dummy, c, x, leps, fn, o, nullptr);
    return m.used + sub_frame(int64_t(c.Lw) + 4, 1);
}
