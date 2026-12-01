// SPDX-License-Identifier: LGPL-3.0-or-later
// Fixed-width scalar Montgomery arithmetic (core/mont/mont.hpp, n = 1..16 limbs / 1024 bits) and
// wide 8-lane Montgomery rings (core/mont/ring8_wide.hpp, D = 1..20 digits / 1040 bits):
// scalar CIOS/redc/add/sub/neg/halve/pow/one/r2 against independent shift-and-subtract reference,
// and kernel::ring8_wide == portable::ring8_wide == core::mont::ctx across all D and Lazy modes.
#include "core/mont/mont.hpp"
#include "core/mont/ring8_wide.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

using namespace sbn4::core;
using namespace sbn4::core::mont;
using u128 = unsigned __int128;

namespace {

int ref_cmp(const limb *a, size_t an, const limb *b, size_t bn) {
    while (an && a[an - 1] == 0) --an;
    while (bn && b[bn - 1] == 0) --bn;
    if (an != bn) return an < bn ? -1 : 1;
    for (size_t i = an; i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

std::vector<limb> ref_add(const std::vector<limb> &a, const std::vector<limb> &b) {
    const size_t n = std::max(a.size(), b.size());
    std::vector<limb> r(n + 1, 0);
    limb cy = 0;
    for (size_t i = 0; i < n; ++i) {
        const u128 s = u128(i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0) + cy;
        r[i] = limb(s);
        cy = limb(s >> 64);
    }
    r[n] = cy;
    while (!r.empty() && r.back() == 0) r.pop_back();
    return r;
}

std::vector<limb> ref_sub(const std::vector<limb> &a, const std::vector<limb> &b) {
    std::vector<limb> r(a.size(), 0);
    limb br = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const limb av = a[i], bv = i < b.size() ? b[i] : 0;
        const limb d1 = av - bv;
        const limb b1 = av < bv;
        const limb d2 = d1 - br;
        const limb b2 = d1 < br;
        r[i] = d2;
        br = b1 | b2;
    }
    while (!r.empty() && r.back() == 0) r.pop_back();
    return r;
}

std::vector<limb> ref_mul_raw(const std::vector<limb> &a, const std::vector<limb> &b) {
    if (a.empty() || b.empty()) return {};
    std::vector<limb> r(a.size() + b.size(), 0);
    for (size_t i = 0; i < a.size(); ++i) {
        limb cy = 0;
        for (size_t j = 0; j < b.size(); ++j) {
            const u128 s = u128(a[i]) * b[j] + r[i + j] + cy;
            r[i + j] = limb(s);
            cy = limb(s >> 64);
        }
        r[i + b.size()] += cy;
    }
    while (!r.empty() && r.back() == 0) r.pop_back();
    return r;
}

unsigned bit_len(const std::vector<limb> &a) {
    size_t n = a.size();
    while (n && a[n - 1] == 0) --n;
    return n ? unsigned(64 * (n - 1) + (64 - __builtin_clzll(a[n - 1]))) : 0;
}

std::vector<limb> ref_shl1(std::vector<limb> a) {
    limb cy = 0;
    for (limb &x : a) {
        const limb nx = x >> 63;
        x = (x << 1) | cy;
        cy = nx;
    }
    if (cy) a.push_back(cy);
    return a;
}

std::vector<limb> ref_mod(const std::vector<limb> &a, const std::vector<limb> &m) {
    if (ref_cmp(a.data(), a.size(), m.data(), m.size()) < 0) {
        auto r = a;
        while (!r.empty() && r.back() == 0) r.pop_back();
        return r;
    }
    const unsigned ba = bit_len(a);
    std::vector<limb> rem;
    for (int bit = int(ba) - 1; bit >= 0; --bit) {
        rem = ref_shl1(std::move(rem));
        const size_t wi = size_t(bit) / 64, bi = size_t(bit) % 64;
        if (wi < a.size() && ((a[wi] >> bi) & 1)) {
            if (rem.empty()) rem.push_back(1);
            else rem[0] |= 1;
        }
        if (ref_cmp(rem.data(), rem.size(), m.data(), m.size()) >= 0) rem = ref_sub(rem, m);
    }
    return rem;
}

std::vector<limb> ref_mulmod(const std::vector<limb> &a, const std::vector<limb> &b, const std::vector<limb> &m) {
    return ref_mod(ref_mul_raw(a, b), m);
}

std::vector<limb> ref_powmod(std::vector<limb> a, const std::vector<limb> &e, const std::vector<limb> &m) {
    std::vector<limb> r{1};
    r = ref_mod(r, m);
    a = ref_mod(a, m);
    const unsigned be = bit_len(e);
    for (unsigned i = be; i-- > 0;) {
        r = ref_mulmod(r, r, m);
        if ((e[i / 64] >> (i % 64)) & 1) r = ref_mulmod(r, a, m);
    }
    return r;
}

std::vector<limb> ref_pow2_mod(unsigned k, const std::vector<limb> &m) {
    std::vector<limb> r{1};
    if (m.size() == 1 && m[0] == 1) return {};
    for (unsigned i = 0; i < k; ++i) {
        r = ref_shl1(std::move(r));
        if (ref_cmp(r.data(), r.size(), m.data(), m.size()) >= 0) r = ref_sub(r, m);
    }
    return r;
}

std::vector<limb> ref_halve(std::vector<limb> v, unsigned k, const std::vector<limb> &m) {
    if (m.size() == 1 && m[0] == 1) return {};
    for (unsigned i = 0; i < k; ++i) {
        if (!v.empty() && (v[0] & 1)) v = ref_add(v, m);
        for (size_t j = 0; j < v.size(); ++j)
            v[j] = (v[j] >> 1) | (j + 1 < v.size() ? v[j + 1] << 63 : 0);
        while (!v.empty() && v.back() == 0) v.pop_back();
    }
    return v;
}

std::vector<limb> rnd_mod_limbs(gate::rng &g, size_t n, unsigned kind) {
    std::vector<limb> m(n, 0);
    if (kind == 0) {   // all ones: 2^(64n) - 1
        std::fill(m.begin(), m.end(), ~limb(0));
    } else if (kind == 1) {   // minimal odd n-limb modulus: 2^(64*(n-1)) + 1 (or 3 for n=1)
        m[0] = (n == 1) ? 3 : 1;
        m[n - 1] |= limb(1) << (n == 1 ? 0 : g.below(64));
    } else {
        for (size_t i = 0; i < n; ++i) m[i] = g();
        m[0] |= 1;
        const unsigned shift = unsigned(g.below(64));
        m[n - 1] >>= shift;
        if (m[n - 1] == 0) m[n - 1] = 1;
        if (n == 1 && m[0] <= 1) m[0] = 3;
    }
    return m;
}

std::vector<limb> to_fixed(const std::vector<limb> &v, size_t n) {
    std::vector<limb> out(n, 0);
    for (size_t i = 0; i < std::min(n, v.size()); ++i) out[i] = v[i];
    return out;
}

bool test_scalar_ctx(gate::rng &g) {
    bool ok = true;
    for (size_t n = 1; n <= max_limbs; ++n) {
        const unsigned mod_kinds = gate::asan ? 3u : 4u;
        for (unsigned mk = 0; mk < mod_kinds; ++mk) {
            const std::vector<limb> mv = rnd_mod_limbs(g, n, mk);
            ctx C{};
            gate::watched([&] { init(C, mv.data(), n); }, "core::mont::init");
            ok = ok && C.n == n && limb(C.inv * mv[0] + 1) == 0;
            const std::vector<limb> ref_one = ref_pow2_mod(unsigned(64 * n), mv);
            const std::vector<limb> ref_r2 = ref_pow2_mod(unsigned(128 * n), mv);
            ok = ok && ref_cmp(C.one, n, ref_one.data(), ref_one.size()) == 0;
            ok = ok && ref_cmp(C.r2, n, ref_r2.data(), ref_r2.size()) == 0;
            {
                ctx C_nor2{};
                init(C_nor2, mv.data(), n, false);
                ok = ok && ref_cmp(C_nor2.one, n, ref_one.data(), ref_one.size()) == 0;
                ok = ok && is_zero(C_nor2.r2, max_limbs);
            }

            std::vector<limb> a(n), b(n), r(n), tmp(n), tbuf(2 * n);
            for (int rep = 0; rep < 8; ++rep) {
                if (rep == 0) {   // M - 1 edge
                    for (size_t i = 0; i < n; ++i) a[i] = mv[i], b[i] = mv[i];
                    a[0] -= 1;
                    b[0] -= (mv[0] >= 3 ? 2 : 1);
                } else if (rep == 1) {   // 0 and 1
                    std::fill(a.begin(), a.end(), 0);
                    std::fill(b.begin(), b.end(), 0);
                    b[0] = 1;
                } else {
                    for (size_t i = 0; i < n; ++i) a[i] = g(), b[i] = g();
                    a = to_fixed(ref_mod(a, mv), n);
                    b = to_fixed(ref_mod(b, mv), n);
                }
                std::vector<limb> am(n), bm(n);
                gate::watched([&] {
                    to(C, am.data(), a.data());
                    to(C, bm.data(), b.data());
                }, "core::mont::to");
                from(C, tmp.data(), am.data());
                ok = ok && ref_cmp(tmp.data(), n, a.data(), n) == 0;

                // mul + aliasing + sqr
                mul(C, r.data(), am.data(), bm.data());
                from(C, tmp.data(), r.data());
                const std::vector<limb> ex_mul = ref_mulmod(a, b, mv);
                ok = ok && ref_cmp(tmp.data(), n, ex_mul.data(), ex_mul.size()) == 0;

                tmp = am;
                mul(C, tmp.data(), tmp.data(), bm.data());
                ok = ok && tmp == r;
                tmp = bm;
                mul(C, tmp.data(), am.data(), tmp.data());
                ok = ok && tmp == r;
                tmp = am;
                mul(C, tmp.data(), tmp.data(), tmp.data());
                from(C, tmp.data(), tmp.data());
                const std::vector<limb> ex_sq_alias = ref_mulmod(a, a, mv);
                ok = ok && ref_cmp(tmp.data(), n, ex_sq_alias.data(), ex_sq_alias.size()) == 0;

                sqr(C, r.data(), am.data());
                from(C, tmp.data(), r.data());
                const std::vector<limb> ex_sqr = ref_mulmod(a, a, mv);
                ok = ok && ref_cmp(tmp.data(), n, ex_sqr.data(), ex_sqr.size()) == 0;
                tmp = am;
                sqr(C, tmp.data(), tmp.data());
                ok = ok && tmp == r;

                // raw redc on T < M * R (including near M * R - 1)
                if (rep == 0) {
                    std::fill(tbuf.begin(), tbuf.begin() + ptrdiff_t(n), ~limb(0));
                    for (size_t i = 0; i < n; ++i) tbuf[n + i] = mv[i];
                    tbuf[n] -= 1;   // (M - 1) * B^n + (B^n - 1) < M * B^n
                } else {
                    const std::vector<limb> t_raw = ref_mul_raw(a, b);
                    std::fill(tbuf.begin(), tbuf.end(), 0);
                    for (size_t i = 0; i < t_raw.size(); ++i) tbuf[i] = t_raw[i];
                }
                const std::vector<limb> t_copy = tbuf;
                redc(C, r.data(), tbuf.data());
                const std::vector<limb> ex_redc = ref_halve(ref_mod(t_copy, mv), unsigned(64 * n), mv);
                ok = ok && ref_cmp(r.data(), n, ex_redc.data(), ex_redc.size()) == 0;
                if (rep == 0) {
                    // Alias r == t and r == t + n
                    tbuf = t_copy;
                    redc(C, tbuf.data(), tbuf.data());
                    ok = ok && ref_cmp(tbuf.data(), n, ex_redc.data(), ex_redc.size()) == 0;
                    tbuf = t_copy;
                    redc(C, tbuf.data() + n, tbuf.data());
                    ok = ok && ref_cmp(tbuf.data() + n, n, ex_redc.data(), ex_redc.size()) == 0;
                }

                // add, sub, neg, halve
                add(C, r.data(), a.data(), b.data());
                const std::vector<limb> ex_add = ref_mod(ref_add(a, b), mv);
                ok = ok && ref_cmp(r.data(), n, ex_add.data(), ex_add.size()) == 0;
                tmp = a;
                add(C, tmp.data(), tmp.data(), b.data());
                ok = ok && tmp == r;

                sub(C, r.data(), a.data(), b.data());
                const std::vector<limb> ex_sub =
                    ref_cmp(a.data(), n, b.data(), n) >= 0 ? ref_sub(a, b) : ref_sub(ref_add(a, mv), b);
                ok = ok && ref_cmp(r.data(), n, ex_sub.data(), ex_sub.size()) == 0;
                tmp = b;
                sub(C, tmp.data(), a.data(), tmp.data());
                ok = ok && tmp == r;

                neg(C, r.data(), a.data());
                const std::vector<limb> ex_neg = is_zero(a.data(), n) ? std::vector<limb>{} : ref_sub(mv, a);
                ok = ok && ref_cmp(r.data(), n, ex_neg.data(), ex_neg.size()) == 0;

                halve(C, r.data(), a.data());
                const std::vector<limb> ex_h = ref_halve(a, 1, mv);
                ok = ok && ref_cmp(r.data(), n, ex_h.data(), ex_h.size()) == 0;
                tmp = a;
                halve(C, tmp.data(), tmp.data());
                ok = ok && tmp == r;
            }

            // pow: e = 0, e = 1, zero high limb, random multi-limb + alias
            {
                std::vector<limb> a(n), am(n), r(n), tmp(n);
                for (size_t i = 0; i < n; ++i) a[i] = g();
                a = to_fixed(ref_mod(a, mv), n);
                to(C, am.data(), a.data());
                for (int pk = 0; pk < 4; ++pk) {
                    std::vector<limb> ev;
                    if (pk == 0) ev = {};
                    else if (pk == 1) ev = {1};
                    else if (pk == 2) ev = {g() | 1, 0};
                    else {
                        ev.resize(1 + size_t(g.below(n)));
                        for (limb &x : ev) x = g();
                    }
                    gate::watched([&] { pow(C, r.data(), am.data(), ev.data(), ev.size()); }, "core::mont::pow");
                    from(C, tmp.data(), r.data());
                    const std::vector<limb> ex_pow = ref_powmod(a, ev, mv);
                    ok = ok && ref_cmp(tmp.data(), n, ex_pow.data(), ex_pow.size()) == 0;
                    tmp = am;
                    pow(C, tmp.data(), tmp.data(), ev.data(), ev.size());
                    ok = ok && tmp == r;
                }
            }
        }
    }
    // Explicit powmod_2 & pow_mont_2 edge cases (lz = 63, lazy threshold 2^62-1/2^62, lz = 0, a0 = 0/1, en = 0..5, aliasing)
    {
        const std::vector<std::vector<limb>> mods = {
            {1, 1},                                // 2^64 + 1 (lz = 63, lazy)
            {3, 1},                                // 2^64 + 3 (lazy)
            {~limb(0), (limb(1) << 62) - 1},       // max lazy modulus (2^126 - 1)
            {1, limb(1) << 62},                    // min non-lazy modulus (2^126 + 1)
            {1, limb(1) << 63},                    // 2^127 + 1 (lz = 0)
            {~limb(0), ~limb(0)},                  // 2^128 - 1
        };
        for (const auto &mv : mods) {
            ctx C{};
            init(C, mv.data(), 2);
            const std::vector<std::vector<limb>> bases = {
                {}, {1}, {mv[0] - 1, mv[1]}, {g(), mv[1] >> 1}, {g(), 0}
            };
            const std::vector<std::vector<limb>> exps = {
                {}, {0}, {1}, {2}, {g() | 1}, {g(), g() | 1}, {g(), 0, g(), g(), 1}
            };
            for (const auto &bv : bases) {
                for (const auto &ev : exps) {
                    const std::vector<limb> ex_pow = ref_powmod(bv, ev, mv);
                    limb out[2]{};
                    size_t rn = 99;
                    powmod_2(out, rn, bv.data(), bv.size(), ev.data(), ev.size(), mv.data());
                    ok = ok && ref_cmp(out, rn, ex_pow.data(), ex_pow.size()) == 0;
                    ok = ok && (rn == 0 || out[rn - 1] != 0);
                    // Alias r == a0, r == m, r == e
                    limb a_alias[2]{bv.size() > 0 ? bv[0] : 0, bv.size() > 1 ? bv[1] : 0};
                    size_t rn2 = 0;
                    powmod_2(a_alias, rn2, a_alias, bv.size(), ev.data(), ev.size(), mv.data());
                    ok = ok && rn2 == rn && ref_cmp(a_alias, rn2, out, rn) == 0;
                    limb m_alias[2]{mv[0], mv[1]};
                    size_t rn3 = 0;
                    powmod_2(m_alias, rn3, bv.data(), bv.size(), ev.data(), ev.size(), m_alias);
                    ok = ok && rn3 == rn && ref_cmp(m_alias, rn3, out, rn) == 0;
                    if (ev.size() <= 2) {
                        limb e_alias[2]{ev.size() > 0 ? ev[0] : 0, ev.size() > 1 ? ev[1] : 0};
                        size_t rn4 = 0;
                        powmod_2(e_alias, rn4, bv.data(), bv.size(), e_alias, ev.size(), mv.data());
                        ok = ok && rn4 == rn && ref_cmp(e_alias, rn4, out, rn) == 0;
                    }
                }
            }
        }
    }
    return ok;
}

template <unsigned D, bool Lazy>
bool test_wide_ring(gate::rng &g, unsigned &done) {
    using K = kernel::ring8_wide<D, Lazy>;
    using P = portable::ring8_wide<D, Lazy>;
    constexpr unsigned bits = 52 * D - (Lazy ? 2 : 0);
    constexpr size_t LMAX = (bits + 63) / 64;
    bool ok = true;

    // Boundary validation on wide_setup
    {
        std::vector<limb> dummy_m[8];
        const limb *ptrs[8];
        size_t lens[8];
        for (unsigned l = 0; l < 8; ++l) {
            dummy_m[l] = {3 + 2 * l};
            ptrs[l] = dummy_m[l].data(), lens[l] = 1;
        }
        wide_moduli<D> wm;
        ok = ok && wide_setup<D, Lazy>(ptrs, lens, wm);
        dummy_m[2][0] = 8;   // even rejected
        ok = ok && !wide_setup<D, Lazy>(ptrs, lens, wm);
        dummy_m[2][0] = 0;   // zero rejected
        ok = ok && !wide_setup<D, Lazy>(ptrs, lens, wm);
        // Oversized modulus (>= 2^bits) rejected, 2^bits - 1 accepted
        std::vector<limb> big(size_t((bits + 64) / 64), 0);
        big[bits / 64] = limb(1) << (bits % 64);
        big[0] |= 1;
        ptrs[2] = big.data(), lens[2] = big.size();
        ok = ok && !wide_setup<D, Lazy>(ptrs, lens, wm);
        std::fill(big.begin(), big.end(), 0);
        for (unsigned b = 0; b < bits; ++b) big[b / 64] |= limb(1) << (b % 64);
        while (!big.empty() && big.back() == 0) big.pop_back();
        ptrs[2] = big.data(), lens[2] = big.size();
        ok = ok && wide_setup<D, Lazy>(ptrs, lens, wm);
    }

    const unsigned rings = gate::asan ? 1 : 2;
    const unsigned ops = gate::asan ? 12 : 24;
    for (unsigned t = 0; t < rings; ++t) {
        std::vector<limb> mv[8];
        const limb *ptrs[8];
        size_t lens[8];
        for (unsigned l = 0; l < 8; ++l) {
            const unsigned k = unsigned(g.below(5));
            if (k == 0) {
                mv[l] = {l == 0 ? limb(1) : limb(3 + 2 * l)};
            } else if (k == 1) {
                mv[l].assign(LMAX, ~limb(0));
                const unsigned top_rem = bits % 64;
                if (top_rem) mv[l][LMAX - 1] = (limb(1) << top_rem) - 1;
                if (g.below(2)) mv[l][0] -= 2 * g.below(4);
            } else {
                const unsigned lb = 2 + unsigned(g.below(bits - 1));
                const size_t ln = (lb + 63) / 64;
                mv[l].resize(ln);
                for (size_t i = 0; i < ln; ++i) mv[l][i] = g();
                mv[l][0] |= 1;
                const unsigned rem = lb % 64;
                if (rem) mv[l][ln - 1] &= (limb(1) << rem) - 1;
                mv[l][(lb - 1) / 64] |= limb(1) << ((lb - 1) % 64);
            }
            while (mv[l].size() > 1 && mv[l].back() == 0) mv[l].pop_back();
            ptrs[l] = mv[l].data(), lens[l] = mv[l].size();
        }
        wide_moduli<D> wm;
        if (!wide_setup<D, Lazy>(ptrs, lens, wm)) return false;

        // Also initialize scalar ctx per lane when modulus fits (<= 1024 bits, > 1)
        ctx C[8]{};
        bool has_ctx[8]{};
        for (unsigned l = 0; l < 8; ++l) {
            if (mv[l].size() <= max_limbs && (mv[l].size() > 1 || mv[l][0] > 1)) {
                init(C[l], mv[l].data(), mv[l].size());
                has_ctx[l] = true;
            }
        }

        K kr(wm);
        P pr(wm);
        uint64_t a[D * 8], b[D * 8];
        auto same = [&](const typename K::value &x, const typename P::value &y) {
            K::store(x, a), P::store(y, b);
            return std::memcmp(a, b, sizeof a) == 0;
        };
        ok = ok && same(kr.one, pr.one) && same(kr.r2, pr.r2);

        K::store(kr.r2, a);
        uint64_t odig[D * 8];
        K::store(kr.one, odig);
        for (unsigned l = 0; l < 8; ++l) {
            uint64_t lo[wide_max_digits], lr2[wide_max_digits];
            for (unsigned j = 0; j < D; ++j) lo[j] = odig[8 * j + l], lr2[j] = a[8 * j + l];
            limb vo[LMAX + 1] = {}, vr2[LMAX + 1] = {};
            digits52_to_limbs(vo, LMAX, lo, D);
            digits52_to_limbs(vr2, LMAX, lr2, D);
            const auto eo = ref_pow2_mod(52 * D, mv[l]);
            const auto er2 = ref_pow2_mod(104 * D, mv[l]);
            ok = ok && ref_cmp(vo, LMAX, eo.data(), eo.size()) == 0;
            ok = ok && ref_cmp(vr2, LMAX, er2.data(), er2.size()) == 0;
        }

        struct slot {
            typename K::value kv;
            typename P::value pv;
            std::vector<limb> r[8];
        } s[4];
        auto make_fresh = [&](slot &sl) {
            uint64_t in_dig[D * 8] = {};
            for (unsigned l = 0; l < 8; ++l) {
                std::vector<limb> v(LMAX);
                for (size_t i = 0; i < LMAX; ++i) v[i] = g();
                const unsigned top_rem = (52 * D) % 64;
                if (top_rem) v[LMAX - 1] &= (limb(1) << top_rem) - 1;
                uint64_t d[wide_max_digits];
                limbs_to_digits52(d, D, v.data(), LMAX);
                for (unsigned j = 0; j < D; ++j) in_dig[8 * j + l] = d[j];
                sl.r[l] = ref_mod(v, mv[l]);
            }
            sl.kv = kr.to(K::load(in_dig));
            sl.pv = pr.to(P::load(in_dig));
        };
        auto check_slot = [&](const slot &sl) {
            bool good = same(sl.kv, sl.pv);
            K::store(sl.kv, a);
            for (unsigned idx = 0; idx < D * 8; ++idx) good = good && a[idx] <= wide_digit_mask;
            const typename K::value f = kr.from(sl.kv);
            good = good && same(f, pr.from(sl.pv));
            K::store(f, a);
            for (unsigned l = 0; l < 8; ++l) {
                uint64_t dl[wide_max_digits];
                for (unsigned j = 0; j < D; ++j) dl[j] = a[8 * j + l];
                limb got[LMAX + 1] = {};
                digits52_to_limbs(got, LMAX, dl, D);
                good = good && ref_cmp(got, LMAX, sl.r[l].data(), sl.r[l].size()) == 0;
            }
            return good;
        };

        for (slot &sl : s) make_fresh(sl);
        // Explicit neg(zero) and halve(zero) check
        {
            const auto kz = K::zero();
            const auto pz = P::zero();
            ok = ok && same(kr.neg(kz), pz) && same(kz, pr.neg(pz));
            ok = ok && same(kr.halve(kz), pz) && same(kz, pr.halve(pz));
        }
        for (unsigned step = 0; step < ops; ++step) {
            const unsigned op = unsigned(g.below(9)), i = unsigned(g.below(4)), j = unsigned(g.below(4)),
                           d = unsigned(g.below(4));
            slot nxt;
            switch (op) {
            case 0:
                nxt.kv = kr.mul(s[i].kv, s[j].kv), nxt.pv = pr.mul(s[i].pv, s[j].pv);
                for (unsigned l = 0; l < 8; ++l) nxt.r[l] = ref_mulmod(s[i].r[l], s[j].r[l], mv[l]);
                break;
            case 1:
                nxt.kv = kr.sqr(s[i].kv), nxt.pv = pr.sqr(s[i].pv);
                for (unsigned l = 0; l < 8; ++l) nxt.r[l] = ref_mulmod(s[i].r[l], s[i].r[l], mv[l]);
                break;
            case 2:
                nxt.kv = kr.add(s[i].kv, s[j].kv), nxt.pv = pr.add(s[i].pv, s[j].pv);
                for (unsigned l = 0; l < 8; ++l) nxt.r[l] = ref_mod(ref_add(s[i].r[l], s[j].r[l]), mv[l]);
                break;
            case 3:
                nxt.kv = kr.sub(s[i].kv, s[j].kv), nxt.pv = pr.sub(s[i].pv, s[j].pv);
                for (unsigned l = 0; l < 8; ++l) {
                    const auto &a0 = s[i].r[l], &b0 = s[j].r[l];
                    nxt.r[l] = ref_cmp(a0.data(), a0.size(), b0.data(), b0.size()) >= 0
                                   ? ref_sub(a0, b0)
                                   : ref_sub(ref_add(a0, mv[l]), b0);
                }
                break;
            case 4: {
                const uint8_t mask = uint8_t(g());
                nxt.kv = K::select(mask, s[i].kv, s[j].kv), nxt.pv = P::select(mask, s[i].pv, s[j].pv);
                for (unsigned l = 0; l < 8; ++l) nxt.r[l] = ((mask >> l) & 1) ? s[i].r[l] : s[j].r[l];
                break;
            }
            case 5:
                nxt.kv = kr.canonical(s[i].kv), nxt.pv = pr.canonical(s[i].pv);
                for (unsigned l = 0; l < 8; ++l) nxt.r[l] = s[i].r[l];
                break;
            case 6:
                nxt.kv = kr.neg(s[i].kv), nxt.pv = pr.neg(s[i].pv);
                for (unsigned l = 0; l < 8; ++l) nxt.r[l] = s[i].r[l].empty() ? std::vector<limb>{} : ref_sub(mv[l], s[i].r[l]);
                break;
            case 7:
                nxt.kv = kr.halve(s[i].kv), nxt.pv = pr.halve(s[i].pv);
                for (unsigned l = 0; l < 8; ++l) nxt.r[l] = ref_halve(s[i].r[l], 1, mv[l]);
                break;
            default: make_fresh(nxt); break;
            }
            // Cross-check scalar core::mont::ctx vs ring8_wide canonical product on step 0
            if (op == 0 && step == 0) {
                K::store(kr.from(s[i].kv), a);
                K::store(kr.from(s[j].kv), b);
                uint64_t prod_d[D * 8];
                K::store(kr.from(nxt.kv), prod_d);
                for (unsigned l = 0; l < 8; ++l) {
                    if (!has_ctx[l]) continue;
                    const size_t n_c = C[l].n;
                    uint64_t da[wide_max_digits], db[wide_max_digits], dp[wide_max_digits];
                    for (unsigned dd = 0; dd < D; ++dd)
                        da[dd] = a[8 * dd + l], db[dd] = b[8 * dd + l], dp[dd] = prod_d[8 * dd + l];
                    limb la[max_limbs], lb[max_limbs], lp[max_limbs], lm_a[max_limbs], lm_b[max_limbs], lm_p[max_limbs];
                    digits52_to_limbs(la, n_c, da, D);
                    digits52_to_limbs(lb, n_c, db, D);
                    digits52_to_limbs(lp, n_c, dp, D);
                    to(C[l], lm_a, la);
                    to(C[l], lm_b, lb);
                    mul(C[l], lm_p, lm_a, lm_b);
                    from(C[l], lm_a, lm_p);
                    ok = ok && ref_cmp(lm_a, n_c, lp, n_c) == 0;
                }
            }
            ok = ok && check_slot(nxt);
            uint8_t zk = kr.is_zero(nxt.kv), zp = pr.is_zero(nxt.pv), ek = kr.equal(nxt.kv, s[j].kv),
                    ep = pr.equal(nxt.pv, s[j].pv), zr = 0, er = 0;
            for (unsigned l = 0; l < 8; ++l) {
                zr |= uint8_t(nxt.r[l].empty()) << l;
                er |= uint8_t(ref_cmp(nxt.r[l].data(), nxt.r[l].size(), s[j].r[l].data(), s[j].r[l].size()) == 0) << l;
            }
            ok = ok && zk == zr && zp == zr && ek == er && ep == er;
            s[d] = nxt;
            ++done;
        }
    }
    return ok;
}

template <unsigned... Ds>
bool test_all_wide(gate::rng &g, unsigned &done, std::integer_sequence<unsigned, Ds...>) {
    return ((test_wide_ring<Ds + 1, false>(g, done) && test_wide_ring<Ds + 1, true>(g, done)) && ...);
}

template <unsigned D, unsigned K_rot>
bool check_rotate(gate::rng &g) {
    using K = kernel::ring8_wide<D, false>;
    using P = portable::ring8_wide<D, false>;
    uint64_t a[8 * D], kb[8 * D], pb[8 * D];
    for (auto &x : a) x = g() & wide_digit_mask;
    K::store(K::template rotate<K_rot>(K::load(a)), kb);
    P::store(P::template rotate<K_rot>(P::load(a)), pb);
    for (unsigned j = 0; j < D; ++j)
        for (unsigned l = 0; l < 8; ++l)
            if (kb[8 * j + l] != a[8 * j + ((l + K_rot) & 7)] || pb[8 * j + l] != kb[8 * j + l]) return false;
    return true;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    gate::rng g(0x0c0e'1024ull);
    CHECK(test_scalar_ctx(g));

    // Check wide_setup_same on an 800-bit modulus
    {
        std::vector<limb> m13(13);
        for (auto &x : m13) x = g();
        m13[0] |= 1, m13[12] = (m13[12] & ((limb(1) << 32) - 1)) | (limb(1) << 31);
        wide_moduli<16> wm;
        CHECK((wide_setup_same<16, false>(m13.data(), m13.size(), wm)));
        CHECK((wide_setup_same<16, true>(m13.data(), m13.size(), wm)));
        m13[0] &= ~limb(1);
        CHECK(!(wide_setup_same<16, false>(m13.data(), m13.size(), wm)));
    }

    unsigned done = 0;
    CHECK(test_all_wide(g, done, std::make_integer_sequence<unsigned, wide_max_digits>{}));
    CHECK((check_rotate<3, 1>(g) && check_rotate<3, 2>(g) && check_rotate<8, 4>(g) && check_rotate<20, 3>(g)));
    std::printf("mont_gate: scalar CIOS n=1..16 (1024-bit) and ring8_wide D=1..%u strict/lazy (%u ops); %.2f s\n",
                wide_max_digits, done, gate::seconds() - t0);
    return gate::finish("mont_gate");
}
