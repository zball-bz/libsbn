// SPDX-License-Identifier: LGPL-3.0-or-later
// Included inside sbn4::plan in src/plan/mod.cpp: arbitrary-precision modular square roots (sqrtmod_one),
// cube roots (cbrtmod_one), and general k-th roots (rootmod_one).

namespace {

template <class Ring>
status cipolla_sqrt_ring(const exec &e, const Ring &R, bool &exists, limb *r_m, const limb *a_m, const limb *p,
                         size_t np, const tuning &tu) noexcept {
    exists = false;
    const size_t ew = R.elem_words();
    frame &rf = R.work_frame(e.stack);
    frame_scope scope(rf);
    limb *w_m = rf.take<limb>(ew);
    limb *w_plain = rf.take<limb>(np);
    limb *t_m = rf.take<limb>(ew);
    limb *res_x = rf.take<limb>(ew);
    limb *res_y = rf.take<limb>(ew);
    limb *bx = rf.take<limb>(ew);
    limb *by = rf.take<limb>(ew);
    limb *nx = rf.take<limb>(ew);
    limb *ny = rf.take<limb>(ew);
    limb *xx = rf.take<limb>(ew);
    limb *yy = rf.take<limb>(ew);
    limb *xy = rf.take<limb>(ew);
    limb *yx = rf.take<limb>(ew);
    limb *exp_buf = rf.take<limb>(np);

    limb t0 = 1;
    std::memcpy(t_m, R.one_ptr(), ew * sizeof(limb));
    for (size_t iter = 0; iter < 4096; ++iter, ++t0) {
        if (iter > 0) R.add(t_m, t_m, R.one_ptr());
        R.sqr(e, w_m, t_m);
        R.sub(w_m, w_m, a_m);
        if (!is_zero_n(w_m, ew)) {
            R.to_plain(e, w_plain, w_m);
            const size_t wpn = strip(w_plain, np);
            if (wpn) {
                int j = 0;
                const status st = plan::jacobi_one(e, j, w_plain, wpn, false, p, np, tu);
                if (!st.ok()) return st;
                if (j == -1) break;
            }
        }
        if (iter == 4095) return ok_status();
    }

    auto mul2 = [&](limb *rx, limb *ry, const limb *ux, const limb *uy, const limb *vx, const limb *vy) noexcept {
        R.mul(e, xx, ux, vx);
        R.mul(e, yy, uy, vy);
        R.mul(e, xy, ux, vy);
        R.mul(e, yx, uy, vx);
        R.mul(e, yy, w_m, yy);
        R.add(rx, xx, yy);
        R.add(ry, xy, yx);
    };

    // exp_buf = (p + 1) / 2 = (p >> 1) + 1
    size_t en = rshift_bits(exp_buf, p, np, 1);
    const limb cy = en ? core::add_1(exp_buf, en, 1) : 1;
    if (cy && en < np) exp_buf[en++] = cy;
    en = strip(exp_buf, en);

    std::memcpy(res_x, R.one_ptr(), ew * sizeof(limb));
    std::memset(res_y, 0, ew * sizeof(limb));
    std::memcpy(bx, t_m, ew * sizeof(limb));
    std::memcpy(by, R.one_ptr(), ew * sizeof(limb));

    const size_t ebits = bitlen_n(exp_buf, en);
    for (size_t b = 0; b < ebits; ++b) {
        if ((exp_buf[b >> 6] >> (b & 63)) & 1ull) {
            mul2(nx, ny, res_x, res_y, bx, by);
            std::memcpy(res_x, nx, ew * sizeof(limb));
            std::memcpy(res_y, ny, ew * sizeof(limb));
        }
        if (b + 1 < ebits) {
            mul2(nx, ny, bx, by, bx, by);
            std::memcpy(bx, nx, ew * sizeof(limb));
            std::memcpy(by, ny, ew * sizeof(limb));
        }
    }

    if (is_zero_n(res_y, ew)) {
        R.sqr(e, xx, res_x);
        if (cmp_n(xx, a_m, ew) == 0) {
            std::memcpy(r_m, res_x, ew * sizeof(limb));
            exists = true;
        }
    }
    return ok_status();
}

template <class Ring>
status sqrtmod_ring(const exec &e, const Ring &R, bool &exists, limb *r_m, const limb *a_m, const limb *a0,
                    size_t a0n, const limb *p, size_t np, const tuning &tu) noexcept {
    exists = false;
    int jac = 0;
    status st = plan::jacobi_one(e, jac, a0, a0n, false, p, np, tu);
    if (!st.ok()) return st;
    if (jac != 1) return ok_status();

    const size_t ew = R.elem_words();
    frame &rf = R.work_frame(e.stack);
    frame_scope scope(rf);
    limb *exp_buf = rf.take<limb>(np + 1);
    limb *tmp = rf.take<limb>(ew);

    if ((p[0] & 3ull) == 3ull) {
        size_t en = rshift_bits(exp_buf, p, np, 2);
        if (en == 0) exp_buf[0] = 1, en = 1;
        else {
            const limb cy = core::add_1(exp_buf, en, 1);
            if (cy) exp_buf[en++] = cy;
        }
        en = strip(exp_buf, en);
        R.pow(e, r_m, a_m, exp_buf, en);
        R.sqr(e, tmp, r_m);
        exists = cmp_n(tmp, a_m, ew) == 0;
        return ok_status();
    }
    if ((p[0] & 7ull) == 5ull) {
        limb *a2 = rf.take<limb>(ew);
        limb *v = rf.take<limb>(ew);
        limb *i_v = rf.take<limb>(ew);
        const size_t en = rshift_bits(exp_buf, p, np, 3);
        R.add(a2, a_m, a_m);
        R.pow(e, v, a2, exp_buf, en);
        R.sqr(e, tmp, v);
        R.mul(e, i_v, a2, tmp);
        R.mul(e, tmp, a_m, v);
        R.sub(i_v, i_v, R.one_ptr());
        R.mul(e, r_m, tmp, i_v);
        R.sqr(e, tmp, r_m);
        exists = cmp_n(tmp, a_m, ew) == 0;
        return ok_status();
    }

    // p == 1 (mod 8): p - 1 = q * 2^s
    std::memcpy(exp_buf, p, np * sizeof(limb));
    exp_buf[0] -= 1;
    const size_t s = ctz_n(exp_buf, np);
    if (s > 24) return cipolla_sqrt_ring(e, R, exists, r_m, a_m, p, np, tu);

    const size_t qn = rshift_bits(exp_buf, exp_buf, np, s);
    limb z = 2;
    for (size_t iter = 0; iter < 4096; ++iter, ++z) {
        int j = 0;
        st = plan::jacobi_one(e, j, &z, 1, false, p, np, tu);
        if (!st.ok()) return st;
        if (j == -1) break;
        if (iter == 4095) return ok_status();
    }

    limb *q2 = rf.take<limb>(np);
    limb *c = rf.take<limb>(ew);
    limb *t = rf.take<limb>(ew);
    limb *u = rf.take<limb>(ew);
    limb *b = rf.take<limb>(ew);
    R.set_small(e, tmp, z);
    R.pow(e, c, tmp, exp_buf, qn);

    const size_t q2n = rshift_bits(q2, exp_buf, qn, 1);
    R.pow(e, u, a_m, q2, q2n);
    R.mul(e, r_m, a_m, u);
    R.mul(e, t, r_m, u);

    size_t m = s;
    while (cmp_n(t, R.one_ptr(), ew) != 0) {
        size_t i = 0;
        std::memcpy(tmp, t, ew * sizeof(limb));
        while (cmp_n(tmp, R.one_ptr(), ew) != 0) {
            R.sqr(e, tmp, tmp);
            if (++i >= m) return ok_status();
        }
        std::memcpy(b, c, ew * sizeof(limb));
        for (size_t k = 0; k + i + 1 < m; ++k) R.sqr(e, b, b);
        m = i;
        R.sqr(e, c, b);
        R.mul(e, t, t, c);
        R.mul(e, r_m, r_m, b);
    }
    R.sqr(e, tmp, r_m);
    exists = cmp_n(tmp, a_m, ew) == 0;
    return ok_status();
}

template <class Ring>
status cbrtmod_ring(const exec &e, const Ring &R, bool &exists, limb *r_m, const limb *a_m, const limb *p,
                    size_t np) noexcept {
    exists = false;
    const size_t ew = R.elem_words();
    frame &rf = R.work_frame(e.stack);
    frame_scope scope(rf);
    limb *exp_buf = rf.take<limb>(np + 1);
    limb *tmp = rf.take<limb>(ew);
    limb *w2 = rf.take<limb>(ew);
    auto cube = [&](limb *dst, const limb *x) noexcept {
        R.sqr(e, tmp, x);
        R.mul(e, dst, tmp, x);
    };

    const limb rem9 = mod_1(p, np, 9ull);
    const limb rem3 = rem9 % 3ull;
    if (rem3 == 2) {
        const size_t en0 = lshift_bits(exp_buf, p, np, 1);
        (void)core::sub_1(exp_buf, en0, 1);
        divrem_1(exp_buf, exp_buf, en0, 3ull);
        const size_t en = strip(exp_buf, en0);
        R.pow(e, r_m, a_m, exp_buf, en);
        cube(w2, r_m);
        exists = cmp_n(w2, a_m, ew) == 0;
        return ok_status();
    }
    if (rem9 == 7) {
        std::memcpy(exp_buf, p, np * sizeof(limb));
        const limb cy = core::add_1(exp_buf, np, 2);
        if (cy) exp_buf[np] = cy;
        const size_t en0 = cy ? np + 1 : np;
        divrem_1(exp_buf, exp_buf, en0, 9ull);
        const size_t en = strip(exp_buf, en0);
        R.pow(e, r_m, a_m, exp_buf, en);
        cube(w2, r_m);
        exists = cmp_n(w2, a_m, ew) == 0;
        return ok_status();
    }
    if (rem9 == 4) {
        const size_t en0 = lshift_bits(exp_buf, p, np, 1);
        const limb cy = core::add_1(exp_buf, en0, 1);
        if (cy) exp_buf[en0] = cy;
        const size_t en1 = cy ? en0 + 1 : en0;
        divrem_1(exp_buf, exp_buf, en1, 9ull);
        const size_t en = strip(exp_buf, en1);
        R.pow(e, r_m, a_m, exp_buf, en);
        cube(w2, r_m);
        exists = cmp_n(w2, a_m, ew) == 0;
        return ok_status();
    }

    // rem9 == 1: p - 1 = 3^s * m (s >= 2)
    limb *m_buf = rf.take<limb>(np);
    std::memcpy(m_buf, p, np * sizeof(limb));
    m_buf[0] -= 1;
    size_t mn = np;
    unsigned s = 0;
    while (mod_1(m_buf, mn, 3ull) == 0) {
        divrem_1(m_buf, m_buf, mn, 3ull);
        mn = strip(m_buf, mn);
        ++s;
    }

    const limb mr3 = mod_1(m_buf, mn, 3ull);
    std::memcpy(exp_buf, m_buf, mn * sizeof(limb));
    (void)core::sub_1(exp_buf, mn, mr3);
    divrem_1(exp_buf, exp_buf, mn, 3ull);
    const size_t k0n = strip(exp_buf, mn);

    limb *u = rf.take<limb>(ew);
    limb *am_m = rf.take<limb>(ew);
    limb *h = rf.take<limb>(ew);
    R.pow(e, u, a_m, exp_buf, k0n);
    if (mr3 == 1) {
        cube(w2, u);
        R.mul(e, am_m, a_m, w2);
        R.sqr(e, w2, u);
        R.mul(e, r_m, a_m, w2);
        R.sqr(e, h, am_m);
    } else {
        cube(w2, u);
        R.sqr(e, tmp, a_m);
        R.mul(e, am_m, tmp, w2);
        R.mul(e, r_m, a_m, u);
        std::memcpy(h, am_m, ew * sizeof(limb));
    }

    std::memcpy(w2, am_m, ew * sizeof(limb));
    for (unsigned i = 1; i < s; ++i) cube(w2, w2);
    if (cmp_n(w2, R.one_ptr(), ew) != 0) return ok_status();

    limb *c = rf.take<limb>(ew);
    limb *w3 = rf.take<limb>(ew);
    limb *bs = rf.take<limb>(ew);
    limb *b3 = rf.take<limb>(ew);
    limb z = 2;
    for (size_t iter = 0; iter < 4096; ++iter, ++z) {
        R.set_small(e, w2, z);
        R.pow(e, c, w2, m_buf, mn);
        std::memcpy(w3, c, ew * sizeof(limb));
        for (unsigned i = 1; i < s; ++i) cube(w3, w3);
        if (cmp_n(w3, R.one_ptr(), ew) != 0) break;
        if (iter == 4095) return ok_status();
    }

    unsigned t = s;
    while (cmp_n(h, R.one_ptr(), ew) != 0) {
        unsigned i = 0;
        limb *d = am_m;
        limb *prev = u;
        std::memcpy(d, h, ew * sizeof(limb));
        while (cmp_n(d, R.one_ptr(), ew) != 0) {
            std::memcpy(prev, d, ew * sizeof(limb));
            cube(d, d);
            if (++i >= t) return ok_status();
        }
        std::memcpy(bs, c, ew * sizeof(limb));
        for (unsigned j = 0; j + i + 1 < t; ++j) cube(bs, bs);
        cube(b3, bs);
        if (cmp_n(prev, w3, ew) == 0) {
            R.sqr(e, w2, bs);
            R.mul(e, r_m, r_m, w2);
            R.sqr(e, w2, b3);
            R.mul(e, h, h, w2);
        } else {
            R.mul(e, r_m, r_m, bs);
            R.mul(e, h, h, b3);
        }
        std::memcpy(c, b3, ew * sizeof(limb));
        t = i;
    }

    cube(w2, r_m);
    exists = cmp_n(w2, a_m, ew) == 0;
    return ok_status();
}

struct wide_bsgs_entry {
    uint64_t hash;
    uint16_t idx;
};

inline uint64_t mont_hash(const limb *x, size_t n) noexcept {
    return x[0] ^ ((n >= 2 ? x[1] : 0ull) * 0x9e3779b97f4a7c15ull);
}

template <class Ring>
status amm_prime_root_ring(const exec &e, const Ring &R, bool &exists, limb *r_m, const limb *a_m, uint64_t r,
                           const limb *p, size_t np) noexcept {
    exists = false;
    const size_t ew = R.elem_words();
    frame &rf = R.work_frame(e.stack);
    frame_scope scope(rf);
    limb *m_buf = rf.take<limb>(np + 1);
    std::memcpy(m_buf, p, np * sizeof(limb));
    m_buf[0] -= 1;
    size_t mn = np;
    unsigned s = 0;
    while (mod_1(m_buf, mn, r) == 0) {
        divrem_1(m_buf, m_buf, mn, r);
        mn = strip(m_buf, mn);
        ++s;
    }
    if (s == 0) return ok_status();
    if (s >= 2 && r > 1000000ull) {
        return status{code::unsupported, subject::size_limit, 0, r, 0};
    }

    limb *c = rf.take<limb>(ew);
    limb *h = rf.take<limb>(ew);
    limb *wr = rf.take<limb>(ew);
    limb *exp_buf = rf.take<limb>(np + 1);

    const uint64_t inv_m = nt::invmod_u64(mod_1(m_buf, mn, r), r);
    if (inv_m == 0) return ok_status();
    const uint64_t l = r - inv_m;

    std::memset(exp_buf, 0, (mn + 1) * sizeof(limb));
    exp_buf[mn] = core::mul_1(exp_buf, m_buf, mn, l);
    (void)core::add_1(exp_buf, mn + 1, 1);
    divrem_1(exp_buf, exp_buf, mn + 1, r);
    const size_t kn = strip(exp_buf, mn + 1);
    R.pow(e, r_m, a_m, exp_buf, kn);

    if (s == 1) {
        R.pow_u64(e, c, r_m, r);
        exists = cmp_n(c, a_m, ew) == 0;
        return ok_status();
    }

    limb *b = rf.take<limb>(ew);
    limb *br = rf.take<limb>(ew);
    limb *d = rf.take<limb>(ew);
    limb *prev = rf.take<limb>(ew);
    limb *gamma = rf.take<limb>(ew);
    limb *chk = rf.take<limb>(ew);

    std::memcpy(b, a_m, ew * sizeof(limb));
    R.pow(e, d, b, m_buf, mn);
    std::memcpy(chk, d, ew * sizeof(limb));
    for (unsigned u = 1; u < s; ++u) R.pow_u64(e, chk, chk, r);
    if (cmp_n(chk, R.one_ptr(), ew) != 0) return ok_status();

    R.pow_u64(e, h, d, l);

    limb z = 2;
    for (size_t iter = 0; iter < 4096; ++iter, ++z) {
        R.set_small(e, chk, z);
        R.pow(e, c, chk, m_buf, mn);
        std::memcpy(wr, c, ew * sizeof(limb));
        for (unsigned u = 1; u < s; ++u) R.pow_u64(e, wr, wr, r);
        if (cmp_n(wr, R.one_ptr(), ew) != 0) break;
        if (iter == 4095) return ok_status();
    }

    uint64_t B_step = 1;
    while (B_step * B_step < r) ++B_step;
    wide_bsgs_entry tab[1024];
    std::memcpy(chk, R.one_ptr(), ew * sizeof(limb));
    for (uint64_t jb = 0; jb < B_step; ++jb) {
        tab[jb] = {mont_hash(chk, ew), uint16_t(jb)};
        R.mul(e, chk, chk, wr);
    }
    sbn4::algo::sort(tab, tab + B_step, [](const wide_bsgs_entry &u, const wide_bsgs_entry &v) {
        return u.hash != v.hash ? u.hash < v.hash : u.idx < v.idx;
    });
    limb *giant = rf.take<limb>(ew);
    R.pow_u64(e, giant, wr, r - B_step);

    unsigned t = s;
    while (cmp_n(h, R.one_ptr(), ew) != 0) {
        unsigned i = 0;
        std::memcpy(d, h, ew * sizeof(limb));
        while (cmp_n(d, R.one_ptr(), ew) != 0) {
            std::memcpy(prev, d, ew * sizeof(limb));
            R.pow_u64(e, d, d, r);
            if (++i >= t) return ok_status();
        }
        std::memcpy(gamma, prev, ew * sizeof(limb));
        uint64_t e_log = 0;
        bool matched = false;
        for (uint64_t ig = 0; ig <= B_step && !matched; ++ig) {
            const uint64_t gh = mont_hash(gamma, ew);
            const auto *it = sbn4::algo::lower_bound(tab, tab + B_step, gh,
                                                     [](const wide_bsgs_entry &u, uint64_t key) { return u.hash < key; });
            while (it != tab + B_step && it->hash == gh) {
                const uint64_t cand = ig * B_step + it->idx;
                if (cand > 0 && cand < r) {
                    R.pow_u64(e, chk, wr, cand);
                    if (cmp_n(chk, prev, ew) == 0) {
                        e_log = cand;
                        matched = true;
                        break;
                    }
                }
                ++it;
            }
            if (!matched) R.mul(e, gamma, gamma, giant);
        }
        if (!matched || e_log == 0 || e_log >= r) return ok_status();
        const uint64_t j_exp = r - e_log;
        std::memcpy(b, c, ew * sizeof(limb));
        for (unsigned u = 0; u + i + 1 < t; ++u) R.pow_u64(e, b, b, r);
        R.pow_u64(e, br, b, r);
        R.pow_u64(e, chk, b, j_exp);
        R.mul(e, r_m, r_m, chk);
        R.pow_u64(e, chk, br, j_exp);
        R.mul(e, h, h, chk);
        std::memcpy(c, br, ew * sizeof(limb));
        t = i;
    }

    R.pow_u64(e, chk, r_m, r);
    exists = cmp_n(chk, a_m, ew) == 0;
    return ok_status();
}

template <class Ring>
status rootmod_ring(const exec &e, const Ring &R, bool &exists, limb *r_out, const limb *a0, size_t a0n, uint64_t k,
                    const limb *p, size_t np, const tuning &tu) noexcept {
    exists = false;
    const size_t ew = R.elem_words();
    frame &rf = R.work_frame(e.stack);
    frame_scope scope(rf);
    limb *cur_m = rf.take<limb>(ew);
    limb *res_m = rf.take<limb>(ew);
    limb *a_check_m = rf.take<limb>(ew);
    limb *cur_p = rf.take<limb>(np);
    limb *p_m1 = rf.take<limb>(np + 1);
    limb *M1 = rf.take<limb>(np + 1);
    limb *d_exp = rf.take<limb>(np + 1);

    std::memset(cur_p, 0, np * sizeof(limb));
    if (a0n) std::memcpy(cur_p, a0, a0n * sizeof(limb));
    R.from_plain(e, cur_m, cur_p);

    if (k == 1) {
        std::memcpy(r_out, cur_p, np * sizeof(limb));
        exists = true;
        return ok_status();
    }

    std::memcpy(p_m1, p, np * sizeof(limb));
    p_m1[0] -= 1;
    const uint64_t g = uint64_t(nt::gcd(u128_local(k), u128_local(mod_1(p_m1, np, k))));
    const uint64_t k1 = k / g;

    std::memcpy(M1, p_m1, np * sizeof(limb));
    size_t M1n = np;
    if (g > 1) {
        divrem_1(M1, M1, np, g);
        M1n = strip(M1, np);
    }

    nt::word_factor wf[nt::word_factor_max];
    const unsigned nf = g > 1 ? nt::factor_word(u128_local(g), wf) : 0u;
    for (unsigned fi = 0; fi < nf; ++fi) {
        const uint64_t r = uint64_t(wf[fi].p);
        if (r > 1000000ull) {
            std::memcpy(d_exp, p_m1, np * sizeof(limb));
            divrem_1(d_exp, d_exp, np, r);
            const size_t dn = strip(d_exp, np);
            if (mod_1(d_exp, dn, r) == 0) {
                return status{code::unsupported, subject::size_limit, 0, r, 0};
            }
        }
    }

    if (g > 1) {
        R.pow(e, res_m, cur_m, M1, M1n);
        if (cmp_n(res_m, R.one_ptr(), ew) != 0) return ok_status();
    }

    if (k1 > 1) {
        const uint64_t m0 = mod_1(M1, M1n, k1);
        const uint64_t u = nt::invmod_u64(m0, k1);
        if (u == 0) return ok_status();
        const uint64_t q = k1 - u;
        std::memset(d_exp, 0, (M1n + 1) * sizeof(limb));
        d_exp[M1n] = core::mul_1(d_exp, M1, M1n, q);
        (void)core::add_1(d_exp, M1n + 1, 1);
        divrem_1(d_exp, d_exp, M1n + 1, k1);
        const size_t dn = strip(d_exp, M1n + 1);
        R.pow(e, res_m, cur_m, d_exp, dn);
        std::memcpy(cur_m, res_m, ew * sizeof(limb));
        R.to_plain(e, cur_p, cur_m);
    }

    for (unsigned fi = 0; fi < nf; ++fi) {
        const uint64_t r = uint64_t(wf[fi].p);
        for (uint32_t rep = 0; rep < wf[fi].e; ++rep) {
            bool sub_ok = false;
            status st = ok_status();
            if (r == 2) {
                if (fi > 0 || rep > 0) R.to_plain(e, cur_p, cur_m);
                const size_t cpn = strip(cur_p, np);
                st = sqrtmod_ring(e, R, sub_ok, res_m, cur_m, cur_p, cpn, p, np, tu);
            } else if (r == 3) {
                st = cbrtmod_ring(e, R, sub_ok, res_m, cur_m, p, np);
            } else {
                st = amm_prime_root_ring(e, R, sub_ok, res_m, cur_m, r, p, np);
            }
            if (!st.ok()) return st;
            if (!sub_ok) return ok_status();
            std::memcpy(cur_m, res_m, ew * sizeof(limb));
        }
    }

    if (a0n) {
        std::memset(cur_p, 0, np * sizeof(limb));
        std::memcpy(cur_p, a0, a0n * sizeof(limb));
        R.from_plain(e, a_check_m, cur_p);
        R.pow_u64(e, res_m, cur_m, k);
        if (cmp_n(res_m, a_check_m, ew) != 0) return ok_status();
    }
    R.to_plain(e, r_out, cur_m);
    exists = true;
    return ok_status();
}

}  // namespace

status sqrtmod_one(const exec &e, core::limb *r, size_t &rn, bool &exists, const core::limb *a, size_t na,
                   const core::limb *p, size_t np, const tuning &tu) noexcept {
    na = strip(a, na);
    np = strip(p, np);
    if (np == 0 || (np == 1 && p[0] < 2) || ((np > 1 || p[0] > 2) && !(p[0] & 1))) {
        return status{code::unsupported, subject::domain, 0, 0, 0};
    }
    if (np == 1) {
        const limb a0 = na == 0 ? 0 : (na == 1 ? a[0] % p[0] : mod_1(a, na, p[0]));
        const uint64_t root = nt::sqrtmod(a0, p[0]);
        if (root == UINT64_MAX) {
            exists = false, rn = 0;
        } else {
            exists = true;
            r[0] = root;
            rn = root ? 1 : 0;
        }
        return ok_status();
    }

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const size_t red_need = reduce_mod_bytes(na, np, threads, tu);
    const size_t jac_need = (np < gcd_hgcd_min) ? 0 : jacobi_exact_bytes(np, np, threads, tu);
    const size_t extra_bytes = sbn4::algo::max(red_need, jac_need);

    if (np <= small_mont_max) {
        if (start_room < extra_bytes) return insufficient_mem(extra_bytes, start_room);
        alignas(64) limb local_rf_buf[448]{};
        frame local_rf(local_rf_buf, sizeof(local_rf_buf));
        frame_scope scope(e.stack);
        limb a0_buf[small_mont_max]{};
        size_t a0n = 0;
        const status rs = reduce_mod(e, a0_buf, a0n, a, na, p, np, tu);
        if (!rs.ok()) return propagate_insuff(rs, start_room, e);
        if (a0n == 0) {
            exists = true, rn = 0;
            return ok_status();
        }
        core::mont::ctx C{};
        core::mont::init(C, p, np);
        small_mont_ring R{&C, &local_rf};
        limb am[small_mont_max]{}, r_m[small_mont_max]{}, r_tmp[small_mont_max]{};
        R.from_plain(e, am, a0_buf);
        bool ok_sub = false;
        const status ss = sqrtmod_ring(e, R, ok_sub, r_m, am, a0_buf, a0n, p, np, tu);
        if (!ss.ok()) return propagate_insuff(ss, start_room, e);
        if (!ok_sub) {
            exists = false, rn = 0;
            return ok_status();
        }
        R.to_plain(e, r_tmp, r_m);
        rn = strip(r_tmp, np);
        if (rn) std::memcpy(r, r_tmp, rn * sizeof(limb));
        exists = true;
        return ok_status();
    }
    auto run_sqrt_big = [&](const exec &be, const limb *pre_a0, size_t pre_a0n, uint64_t setup_extra,
                            size_t err_room) noexcept -> status {
        frame_scope scope(be.stack);
        big_mont bm{};
        const status bs = bm.setup(be, p, np, tu, /*need_r2=*/true, 34 * np, setup_extra);
        if (!bs.ok()) return bs;
        big_mont_ring R{&bm};
        limb *a0_buf = be.stack.take<limb>(np);
        limb *am = be.stack.take<limb>(np);
        limb *r_m = be.stack.take<limb>(np);
        limb *r_tmp = be.stack.take<limb>(np);
        size_t a0n = pre_a0n;
        if (pre_a0) {
            if (a0n) std::memcpy(a0_buf, pre_a0, a0n * sizeof(limb));
        } else {
            const status rs = reduce_mod(be, a0_buf, a0n, a, na, p, np, tu);
            if (!rs.ok()) return propagate_insuff(rs, err_room, be);
            if (a0n == 0) {
                exists = true, rn = 0;
                return ok_status();
            }
        }
        if (a0n < np) std::memset(a0_buf + a0n, 0, (np - a0n) * sizeof(limb));
        R.to(be, am, a0_buf);
        bool ok_sub = false;
        const status ss = sqrtmod_ring(be, R, ok_sub, r_m, am, a0_buf, a0n, p, np, tu);
        if (!ss.ok()) return propagate_insuff(ss, err_room, be);
        if (!ok_sub) {
            exists = false, rn = 0;
            return ok_status();
        }
        R.from(be, r_tmp, r_m);
        rn = strip(r_tmp, np);
        if (rn) std::memcpy(r, r_tmp, rn * sizeof(limb));
        exists = true;
        return ok_status();
    };
    if (np <= 16) {
        if (start_room < red_need) return insufficient_mem(red_need, start_room);
        frame_scope sc_red(e.stack);
        limb a0_buf[16]{};
        size_t a0n = 0;
        const status rs = reduce_mod(e, a0_buf, a0n, a, na, p, np, tu);
        if (!rs.ok()) return propagate_insuff(rs, start_room, e);
        if (a0n == 0) {
            exists = true, rn = 0;
            return ok_status();
        }
        alignas(64) uint8_t local_buf[small_stack_frame_bytes];
        frame local_f(local_buf, sizeof(local_buf));
        const exec local_e{local_f, e.team};
        return run_sqrt_big(local_e, a0_buf, a0n, 0, sizeof(local_buf));
    }
    return run_sqrt_big(e, nullptr, 0, extra_bytes, start_room);
}

status cbrtmod_one(const exec &e, core::limb *r, size_t &rn, bool &exists, const core::limb *a, size_t na,
                   const core::limb *p, size_t np, const tuning &tu) noexcept {
    na = strip(a, na);
    np = strip(p, np);
    if (np == 0 || (np == 1 && p[0] < 2) || ((np > 1 || p[0] > 2) && !(p[0] & 1))) {
        return status{code::unsupported, subject::domain, 0, 0, 0};
    }
    if (np == 1) {
        const limb a0 = na == 0 ? 0 : (na == 1 ? a[0] % p[0] : mod_1(a, na, p[0]));
        const uint64_t root = nt::cbrtmod(a0, p[0]);
        if (root == UINT64_MAX) {
            exists = false, rn = 0;
        } else {
            exists = true;
            r[0] = root;
            rn = root ? 1 : 0;
        }
        return ok_status();
    }

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const size_t red_need = reduce_mod_bytes(na, np, threads, tu);

    if (np <= small_mont_max) {
        if (start_room < red_need) return insufficient_mem(red_need, start_room);
        alignas(64) limb local_rf_buf[384]{};
        frame local_rf(local_rf_buf, sizeof(local_rf_buf));
        frame_scope scope(e.stack);
        limb a0_buf[small_mont_max]{};
        size_t a0n = 0;
        const status rs = reduce_mod(e, a0_buf, a0n, a, na, p, np, tu);
        if (!rs.ok()) return propagate_insuff(rs, start_room, e);
        if (a0n == 0) {
            exists = true, rn = 0;
            return ok_status();
        }
        core::mont::ctx C{};
        core::mont::init(C, p, np);
        small_mont_ring R{&C, &local_rf};
        limb am[small_mont_max]{}, r_m[small_mont_max]{}, r_tmp[small_mont_max]{};
        R.from_plain(e, am, a0_buf);
        bool ok_sub = false;
        const status cs = cbrtmod_ring(e, R, ok_sub, r_m, am, p, np);
        if (!cs.ok()) return propagate_insuff(cs, start_room, e);
        if (!ok_sub) {
            exists = false, rn = 0;
            return ok_status();
        }
        R.to_plain(e, r_tmp, r_m);
        rn = strip(r_tmp, np);
        if (rn) std::memcpy(r, r_tmp, rn * sizeof(limb));
        exists = true;
        return ok_status();
    }
    auto run_cbrt_big = [&](const exec &be, const limb *pre_a0, size_t pre_a0n, uint64_t setup_extra,
                            size_t err_room) noexcept -> status {
        frame_scope scope(be.stack);
        big_mont bm{};
        const status bs = bm.setup(be, p, np, tu, /*need_r2=*/true, 40 * np, setup_extra);
        if (!bs.ok()) return bs;
        big_mont_ring R{&bm};
        limb *a0_buf = be.stack.take<limb>(np);
        limb *am = be.stack.take<limb>(np);
        limb *r_m = be.stack.take<limb>(np);
        limb *r_tmp = be.stack.take<limb>(np);
        size_t a0n = pre_a0n;
        if (pre_a0) {
            if (a0n) std::memcpy(a0_buf, pre_a0, a0n * sizeof(limb));
        } else {
            const status rs = reduce_mod(be, a0_buf, a0n, a, na, p, np, tu);
            if (!rs.ok()) return propagate_insuff(rs, err_room, be);
            if (a0n == 0) {
                exists = true, rn = 0;
                return ok_status();
            }
        }
        if (a0n < np) std::memset(a0_buf + a0n, 0, (np - a0n) * sizeof(limb));
        R.to(be, am, a0_buf);
        bool ok_sub = false;
        const status cs = cbrtmod_ring(be, R, ok_sub, r_m, am, p, np);
        if (!cs.ok()) return propagate_insuff(cs, err_room, be);
        if (!ok_sub) {
            exists = false, rn = 0;
            return ok_status();
        }
        R.from(be, r_tmp, r_m);
        rn = strip(r_tmp, np);
        if (rn) std::memcpy(r, r_tmp, rn * sizeof(limb));
        exists = true;
        return ok_status();
    };
    if (np <= 16) {
        if (start_room < red_need) return insufficient_mem(red_need, start_room);
        frame_scope sc_red(e.stack);
        limb a0_buf[16]{};
        size_t a0n = 0;
        const status rs = reduce_mod(e, a0_buf, a0n, a, na, p, np, tu);
        if (!rs.ok()) return propagate_insuff(rs, start_room, e);
        if (a0n == 0) {
            exists = true, rn = 0;
            return ok_status();
        }
        alignas(64) uint8_t local_buf[small_stack_frame_bytes];
        frame local_f(local_buf, sizeof(local_buf));
        const exec local_e{local_f, e.team};
        return run_cbrt_big(local_e, a0_buf, a0n, 0, sizeof(local_buf));
    }
    return run_cbrt_big(e, nullptr, 0, red_need, start_room);
}

status rootmod_one(const exec &e, core::limb *r, size_t &rn, bool &exists, const core::limb *a, size_t na, uint64_t k,
                   const core::limb *p, size_t np, const tuning &tu) noexcept {
    na = strip(a, na);
    np = strip(p, np);
    if (k == 0 || np == 0 || (np == 1 && p[0] < 2) || ((np > 1 || p[0] > 2) && !(p[0] & 1))) {
        return status{code::unsupported, subject::domain, 0, 0, 0};
    }
    if (np == 1) {
        const limb a0 = na == 0 ? 0 : (na == 1 ? a[0] % p[0] : mod_1(a, na, p[0]));
        bool unsup = false;
        const uint64_t root = nt::rootmod(a0, k, p[0], &unsup);
        if (unsup) return status{code::unsupported, subject::size_limit, 0, 0, 0};
        if (root == UINT64_MAX) {
            exists = false, rn = 0;
        } else {
            exists = true;
            r[0] = root;
            rn = root ? 1 : 0;
        }
        return ok_status();
    }

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const size_t red_need = reduce_mod_bytes(na, np, threads, tu);
    const size_t jac_need = (np < gcd_hgcd_min) ? 0 : jacobi_exact_bytes(np, np, threads, tu);
    const size_t extra_bytes = sbn4::algo::max(red_need, jac_need);

    if (np <= small_mont_max) {
        if (start_room < extra_bytes) return insufficient_mem(extra_bytes, start_room);
        alignas(64) limb local_rf_buf[768]{};
        frame local_rf(local_rf_buf, sizeof(local_rf_buf));
        frame_scope scope(e.stack);
        limb a0_buf[small_mont_max]{};
        size_t a0n = 0;
        const status rs = reduce_mod(e, a0_buf, a0n, a, na, p, np, tu);
        if (!rs.ok()) return propagate_insuff(rs, start_room, e);
        if (a0n == 0) {
            exists = true, rn = 0;
            return ok_status();
        }
        core::mont::ctx C{};
        core::mont::init(C, p, np);
        small_mont_ring R{&C, &local_rf};
        limb r_tmp[small_mont_max]{};
        bool ok_sub = false;
        const status ss = rootmod_ring(e, R, ok_sub, r_tmp, a0_buf, a0n, k, p, np, tu);
        if (!ss.ok()) return ss.c == code::insufficient ? propagate_insuff(ss, start_room, e) : ss;
        if (!ok_sub) {
            exists = false, rn = 0;
            return ok_status();
        }
        rn = strip(r_tmp, np);
        if (rn) std::memcpy(r, r_tmp, rn * sizeof(limb));
        exists = true;
        return ok_status();
    }
    auto run_root_big = [&](const exec &be, const limb *pre_a0, size_t pre_a0n, uint64_t setup_extra,
                            size_t err_room) noexcept -> status {
        frame_scope scope(be.stack);
        big_mont bm{};
        const status bs = bm.setup(be, p, np, tu, /*need_r2=*/true, 46 * np, setup_extra);
        if (!bs.ok()) return bs;
        big_mont_ring R{&bm};
        limb *a0_buf = be.stack.take<limb>(np);
        limb *r_tmp = be.stack.take<limb>(np);
        size_t a0n = pre_a0n;
        if (pre_a0) {
            if (a0n) std::memcpy(a0_buf, pre_a0, a0n * sizeof(limb));
        } else {
            const status rs = reduce_mod(be, a0_buf, a0n, a, na, p, np, tu);
            if (!rs.ok()) return propagate_insuff(rs, err_room, be);
            if (a0n == 0) {
                exists = true, rn = 0;
                return ok_status();
            }
        }
        if (a0n < np) std::memset(a0_buf + a0n, 0, (np - a0n) * sizeof(limb));
        bool ok_sub = false;
        const status ss = rootmod_ring(be, R, ok_sub, r_tmp, a0_buf, a0n, k, p, np, tu);
        if (!ss.ok()) return ss.c == code::insufficient ? propagate_insuff(ss, err_room, be) : ss;
        if (!ok_sub) {
            exists = false, rn = 0;
            return ok_status();
        }
        rn = strip(r_tmp, np);
        if (rn) std::memcpy(r, r_tmp, rn * sizeof(limb));
        exists = true;
        return ok_status();
    };
    if (np <= 16) {
        if (start_room < red_need) return insufficient_mem(red_need, start_room);
        frame_scope sc_red(e.stack);
        limb a0_buf[16]{};
        size_t a0n = 0;
        const status rs = reduce_mod(e, a0_buf, a0n, a, na, p, np, tu);
        if (!rs.ok()) return propagate_insuff(rs, start_room, e);
        if (a0n == 0) {
            exists = true, rn = 0;
            return ok_status();
        }
        alignas(64) uint8_t local_buf[small_stack_frame_bytes];
        frame local_f(local_buf, sizeof(local_buf));
        const exec local_e{local_f, e.team};
        return run_root_big(local_e, a0_buf, a0n, 0, sizeof(local_buf));
    }
    return run_root_big(e, nullptr, 0, extra_bytes, start_room);
}
