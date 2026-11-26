// SPDX-License-Identifier: LGPL-3.0-or-later
// Included inside sbn4::plan in src/plan/mod.cpp: Baillie-PSW primality (is_prime_one) and
// exact perfect-power decomposition (is_perfect_power_one).

namespace {

// 7 odd-prime products covering all primes 3..313 (each < 2^64), plus 317.
inline constexpr limb trial_prime_products[7] = {
    16294579238595022365ull,   // 3..53
    7145393598349078859ull,    // 59..101
    6408001374760705163ull,    // 103..149
    690862709424854779ull,     // 151..191
    4312024209383942993ull,    // 193..233
    71235931512604841ull,      // 239..271
    192878245514479103ull,     // 277..313
};

constexpr uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    if (!a) return b;
    if (!b) return a;
    const unsigned z = unsigned(__builtin_ctzll(a | b));
    a >>= unsigned(__builtin_ctzll(a));
    do {
        b >>= unsigned(__builtin_ctzll(b));
        if (a > b) {
            const uint64_t t = a;
            a = b, b = t;
        }
        b -= a;
    } while (b);
    return a << z;
}

template <class Ring>
bool is_prime_ring(const exec &e, const Ring &R, const limb *n, size_t nn, const tuning &tu, status &out_st) noexcept {
    frame &rf = R.work_frame(e.stack);
    frame_scope scope(rf);
    limb *exp_buf = rf.take<limb>(nn);
    limb *x = rf.take<limb>(nn);
    limb *v0 = rf.take<limb>(nn);
    limb *v1 = rf.take<limb>(nn);
    limb *w = rf.take<limb>(nn);
    limb *t0 = rf.take<limb>(nn);
    limb *pm = rf.take<limb>(nn);
    limb *m1 = rf.take<limb>(nn);
    limb *two = rf.take<limb>(nn);

    // 1) Base-2 SPRP: n - 1 = 2^s * d
    std::memcpy(exp_buf, n, nn * sizeof(limb));
    exp_buf[0] -= 1;   // n >= 2^104 is odd
    const size_t s = ctz_n(exp_buf, nn);
    const size_t dn = rshift_bits(exp_buf, exp_buf, nn, s);
    const size_t dbits = bitlen_n(exp_buf, dn);

    R.add(two, R.one_ptr(), R.one_ptr());
    R.neg(m1, R.one_ptr());
    std::memcpy(x, two, nn * sizeof(limb));   // 2^1 mod n
    for (size_t b = dbits - 1; b-- > 0;) {
        R.sqr(e, x, x);
        if ((exp_buf[b >> 6] >> (b & 63)) & 1ull) R.add(x, x, x);
    }

    bool mr_pass = (cmp_n(x, R.one_ptr(), nn) == 0) || (cmp_n(x, m1, nn) == 0);
    for (size_t u = 1; u < s && !mr_pass; ++u) {
        R.sqr(e, x, x);
        if (cmp_n(x, R.one_ptr(), nn) == 0) return false;
        if (cmp_n(x, m1, nn) == 0) mr_pass = true;
    }
    if (!mr_pass) return false;

    // 2) Square rejection before Lucas P search (perfect squares have no P with ((P^2-4)/n) = -1)
    {
        limb s_small[10]{}, r_small[11]{};
        frame_scope sq_sc(e.stack);
        const size_t sn = (nn + 1) / 2;
        const size_t rn = sn + 1;
        limb *sq_s = (nn <= core::mont::max_limbs) ? s_small : e.stack.take<limb>(sn);
        limb *sq_r = (nn <= core::mont::max_limbs) ? r_small : e.stack.take<limb>(rn);
        out_st = plan::fsqrt_residue(e, sq_s, sq_r, n, nn, plan::root_want::remainder, tu);
        if (!out_st.ok()) return false;
        if (is_zero_n(sq_r, rn)) return false;
    }

    // 3) Extra-strong Lucas (Q = 1): find P = 3, 4, ... with jacobi(P^2 - 4, n) == -1
    limb P = 3;
    for (;; ++P) {
        const limb p2m4 = P * P - 4;
        int j = 0;
        out_st = plan::jacobi_one(e, j, &p2m4, 1, false, n, nn, tu);
        if (!out_st.ok()) return false;
        if (j == -1) break;
        if (j == 0) return false;
    }

    // Compute n + 1 = 2^t * ev
    std::memcpy(exp_buf, n, nn * sizeof(limb));
    const limb carry = core::add_1(exp_buf, nn, 1);
    const size_t t_val = carry ? (is_zero_n(exp_buf, nn) ? 64 * nn : ctz_n(exp_buf, nn)) : ctz_n(exp_buf, nn);
    const size_t wl = t_val / 64, bl = t_val % 64;
    size_t ev_n = 0;
    if (wl < nn) {
        for (size_t i = 0; i < nn - wl; ++i) {
            const limb lo = exp_buf[wl + i];
            const limb hi = (wl + i + 1 < nn) ? exp_buf[wl + i + 1] : carry;
            exp_buf[i] = bl ? ((lo >> bl) | (hi << (64 - bl))) : lo;
        }
        ev_n = strip(exp_buf, nn - wl);
    } else {
        exp_buf[0] = carry >> bl;
        ev_n = exp_buf[0] ? 1 : 0;
    }
    const size_t ebits = bitlen_n(exp_buf, ev_n);

    R.set_small(e, pm, P);
    std::memcpy(v0, two, nn * sizeof(limb));
    std::memcpy(v1, pm, nn * sizeof(limb));
    for (size_t b = ebits; b-- > 0;) {
        R.mul(e, w, v0, v1);
        R.sub(w, w, pm);
        if ((exp_buf[b >> 6] >> (b & 63)) & 1ull) {
            R.sqr(e, t0, v1);
            R.sub(v1, t0, two);
            std::memcpy(v0, w, nn * sizeof(limb));
        } else {
            R.sqr(e, t0, v0);
            R.sub(v0, t0, two);
            std::memcpy(v1, w, nn * sizeof(limb));
        }
    }

    R.neg(m1, two);
    R.add(t0, v1, v1);
    R.mul(e, w, pm, v0);
    if (cmp_n(t0, w, nn) == 0 && (cmp_n(v0, two, nn) == 0 || cmp_n(v0, m1, nn) == 0)) return true;

    for (size_t k = 0; k + 1 < t_val; ++k) {
        if (is_zero_n(v0, nn)) return true;
        R.sqr(e, w, v0);
        R.sub(v0, w, two);
    }
    return false;
}

constexpr u128_local make_sq_mask(uint32_t mod) noexcept {
    u128_local m = 0;
    for (uint32_t i = 0; i < mod; ++i) m |= u128_local(1) << ((uint64_t(i) * i) % mod);
    return m;
}
inline constexpr uint64_t sq_mask_63 = uint64_t(make_sq_mask(63));
inline constexpr u128_local sq_mask_65 = make_sq_mask(65);
inline constexpr uint64_t sq_mask_11 = uint64_t(make_sq_mask(11));

constexpr uint64_t pow_mod64(uint64_t a, uint64_t e) noexcept {
    uint64_t r = 1;
    for (; e; e >>= 1, a *= a)
        if (e & 1) r *= a;
    return r;
}

constexpr u128_local pow_mod128(u128_local a, u128_local e) noexcept {
    u128_local r = 1;
    for (; e; e >>= 1, a *= a)
        if (e & 1) r *= a;
    return r;
}

constexpr u128_local binvert128(u128_local a) noexcept {
    u128_local x = core::binvert_limb(uint64_t(a));
    x *= 2 - a * x;
    return x;
}

status exact_pow_eq(const exec &e, bool &out_eq, const limb *r, size_t rn, uint64_t p, const limb *target, size_t tn,
                    const tuning &tu) noexcept {
    out_eq = false;
    if (rn == 0 || p == 0) return ok_status();
    if (p == 1) {
        out_eq = cmp_limbs(r, rn, target, tn) == 0;
        return ok_status();
    }
    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const size_t cap_n = tn + 1;

    limb small_acc[6]{}, small_base[6]{}, small_prod[6]{};
    const bool use_local = (cap_n <= 6);
    if (!use_local) {
        mul_plan mp{};
        const status qs = plan::mul_query(tn, tn, false, mul_limits{0, threads}, mp, tu);
        if (!qs.ok()) return qs;
        const uint64_t need = 4 * take_limbs_bytes(cap_n) + mp.frame_bytes;
        if (start_room < need) return insufficient_mem(need, start_room);
    }

    frame_scope scope(e.stack);
    limb *acc = use_local ? small_acc : e.stack.take<limb>(cap_n);
    limb *base = use_local ? small_base : e.stack.take<limb>(cap_n);
    limb *prod = use_local ? small_prod : e.stack.take<limb>(cap_n);
    std::memcpy(base, r, rn * sizeof(limb));
    size_t bn = rn;
    acc[0] = 1;
    size_t an = 1;

    const unsigned bits = 64u - unsigned(__builtin_clzll(p));
    for (unsigned b = 0; b < bits; ++b) {
        if ((p >> b) & 1ull) {
            const size_t prod_n = an + bn;
            if (prod_n > cap_n ||
                (an > 0 && bn > 0 && (bitlen_n(acc, an) + bitlen_n(base, bn) - 1) > bitlen_n(target, tn))) {
                out_eq = false;
                return ok_status();
            }
            const status st = plan::mul_call(e, prod, acc, an, base, bn, tu);
            if (!st.ok()) return propagate_insuff(st, start_room, e);
            an = strip(prod, prod_n);
            if (an > tn) {
                out_eq = false;
                return ok_status();
            }
            std::memcpy(acc, prod, an * sizeof(limb));
        }
        if (b + 1 < bits) {
            if (2 * bn > cap_n || (2 * bitlen_n(base, bn) - 1) > bitlen_n(target, tn)) {
                out_eq = false;
                return ok_status();
            }
            const status st = plan::sqr_call(e, prod, base, bn, tu);
            if (!st.ok()) return propagate_insuff(st, start_room, e);
            bn = strip(prod, 2 * bn);
            if (bn > tn) {
                out_eq = false;
                return ok_status();
            }
            std::memcpy(base, prod, bn * sizeof(limb));
        }
    }
    out_eq = cmp_limbs(acc, an, target, tn) == 0;
    return ok_status();
}

void pow_mod_bk(const exec &e, limb *res, const limb *y, size_t k, uint64_t p, const mul_rule &rule) noexcept {
    if (k == 0) return;
    frame_scope scope(e.stack);
    limb *base = e.stack.take<limb>(k);
    limb *prod = e.stack.take<limb>(k);
    std::memcpy(base, y, k * sizeof(limb));
    std::memset(res, 0, k * sizeof(limb));
    res[0] = 1;

    const unsigned bits = 64u - unsigned(__builtin_clzll(p));
    for (unsigned b = 0; b < bits; ++b) {
        if ((p >> b) & 1ull) {
            plan::mullo(e, prod, res, k, base, k, k, false, rule);
            std::memcpy(res, prod, k * sizeof(limb));
        }
        if (b + 1 < bits) {
            plan::mullo(e, prod, base, k, base, k, k, true, rule);
            std::memcpy(base, prod, k * sizeof(limb));
        }
    }
}

}  // namespace

status is_prime_one(const exec &e, bool &is_p, nt::proof *how, const core::limb *n, size_t nn,
                    const tuning &tu) noexcept {
    nn = strip(n, nn);
    if (nn == 0 || (nn == 1 && n[0] < 2)) {
        is_p = false;
        if (how) *how = nt::proof::proven;
        return ok_status();
    }
    if (nn == 1 || (nn == 2 && n[1] < (limb(1) << 40))) {
        const u128_local x = nn == 1 ? u128_local(n[0]) : ((u128_local(n[1]) << 64) | n[0]);
        is_p = nt::is_prime_word(x, how, false);
        return ok_status();
    }
    if (!(n[0] & 1)) {
        is_p = false;
        if (how) *how = nt::proof::proven;
        return ok_status();
    }
    for (limb prod : trial_prime_products) {
        const limb rem = mod_1(n, nn, prod);
        if (gcd_u64(rem, prod) > 1) {
            is_p = false;
            if (how) *how = nt::proof::proven;
            return ok_status();
        }
    }
    if (mod_1(n, nn, 317ull) == 0) {
        is_p = false;
        if (how) *how = nt::proof::proven;
        return ok_status();
    }

    status st = ok_status();
    bool res = false;
    if (nn <= core::mont::max_limbs) {
        alignas(64) limb local_rf_buf[256]{};
        frame local_rf(local_rf_buf, sizeof(local_rf_buf));
        core::mont::ctx C{};
        core::mont::init(C, n, nn);
        small_mont_ring R{&C, &local_rf};
        res = is_prime_ring(e, R, n, nn, tu, st);
    } else {
        const unsigned threads = e.team.t ? e.team.width : 1u;
        plan::sqrt_plan sp_sq{};
        st = plan::sqrt_query(nn, plan::root_want::remainder, mul_limits{0, threads}, sp_sq, tu);
        if (!st.ok()) return st;
        const size_t sn = (nn + 1) / 2;
        const uint64_t sqrt_need = take_limbs_bytes(sn) + take_limbs_bytes(sn + 1) + sp_sq.frame_bytes;

        frame_scope scope(e.stack);
        big_mont bm{};
        st = bm.setup(e, n, nn, tu, /*need_r2=*/false, 12 * nn, sqrt_need);
        if (!st.ok()) return st;
        big_mont_ring R{&bm};
        res = is_prime_ring(e, R, n, nn, tu, st);
    }
    if (!st.ok()) return st;
    is_p = res;
    if (how) *how = res ? nt::proof::probable : nt::proof::proven;
    return ok_status();
}

status is_perfect_power_one(const exec &e, bool &is_pp, core::limb *base, size_t *bn, uint64_t *exp_out,
                            const core::limb *n, size_t nn, const tuning &tu) noexcept {
    nn = strip(n, nn);
    if (nn == 0 || (nn == 1 && n[0] <= 1)) {
        is_pp = false;
        return ok_status();
    }

    const size_t B = bitlen_n(n, nn);
    const size_t v2 = ctz_n(n, nn);
    if (v2 == 1) {
        is_pp = false;
        return ok_status();
    }
    if (v2 == B - 1) {
        is_pp = (v2 >= 2);
        if (is_pp) {
            if (base && bn) base[0] = 2, *bn = 1;
            if (exp_out) *exp_out = uint64_t(v2);
        }
        return ok_status();
    }

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const mul_rule rule{&tu, threads, false};

    if (nn > 2) {
        plan::sqrt_plan sp_sq{};
        status st = plan::sqrt_query(nn, plan::root_want::remainder, mul_limits{0, threads}, sp_sq, tu);
        if (!st.ok()) return st;
        const size_t max_m = (nn + 2) / 3 + 2;
        mul_plan mp_full{};
        st = plan::mul_query(nn, nn, false, mul_limits{0, threads}, mp_full, tu);
        if (!st.ok()) return st;
        const uint64_t bdiv_b =
            plan::binvert_bytes(max_m, nn, rule) + plan::mullo_need(max_m, max_m, max_m, false, rule).frame;
        const uint64_t pow_b = 5 * take_limbs_bytes(nn + 2) + mp_full.frame_bytes;
        const uint64_t sq_b = take_limbs_bytes((nn + 1) / 2) + take_limbs_bytes((nn + 1) / 2 + 1) + sp_sq.frame_bytes;
        const uint64_t persistent_b = 2 * take_limbs_bytes(nn + 2) + 4 * take_limbs_bytes(max_m);
        const uint64_t newton_b = 7 * take_limbs_bytes(max_m) + bdiv_b;
        const uint64_t need = persistent_b + sbn4::algo::max({sq_b, newton_b, pow_b});
        if (start_room < need) return insufficient_mem(need, start_room);
    }

    limb small_ncur[4]{};
    limb small_base_acc[4]{};
    frame_scope scope(e.stack);
    limb *n_cur = (nn <= 2) ? small_ncur : e.stack.take<limb>(nn + 2);
    size_t nn_cur = rshift_bits(n_cur, n, nn, v2);
    uint64_t g_exp = uint64_t(v2);

    static constexpr uint32_t small_ps[10] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31};
    static constexpr uint64_t small_prod = 100280245065ull;   // 3 * 5 * ... * 31
    uint32_t small_val[10]{};
    {
        const limb rem_all = mod_1(n_cur, nn_cur, small_prod);
        for (size_t idx = 0; idx < 10; ++idx) {
            const uint32_t q = small_ps[idx];
            if (rem_all % q != 0) continue;
            uint32_t vq = 0;
            while (mod_1(n_cur, nn_cur, q) == 0) {
                divrem_1(n_cur, n_cur, nn_cur, q);
                nn_cur = strip(n_cur, nn_cur);
                ++vq;
            }
            small_val[idx] = vq;
            if (vq == 1) {
                is_pp = false;
                return ok_status();
            }
            g_exp = g_exp ? uint64_t(nt::gcd(u128_local(g_exp), u128_local(vq))) : vq;
            if (g_exp == 1) {
                is_pp = false;
                return ok_status();
            }
        }
    }

    uint64_t total_exp = 1;
    status st = ok_status();
    if (nn_cur == 1 && n_cur[0] == 1) {
        total_exp = g_exp;
    } else {
        auto try_prime_exp = [&](uint64_t p, bool &took) noexcept -> status {
            took = false;
            const size_t B_cur = bitlen_n(n_cur, nn_cur);
            if (p == 2) {
                if ((n_cur[0] & 7ull) != 1ull) return ok_status();
                const limb r45045 = mod_1(n_cur, nn_cur, 45045ull);
                if (!((sq_mask_63 >> (r45045 % 63)) & 1ull)) return ok_status();
                if (!((sq_mask_65 >> (r45045 % 65)) & 1ull)) return ok_status();
                if (!((sq_mask_11 >> (r45045 % 11)) & 1ull)) return ok_status();
                limb s_buf[4]{}, r_buf[4]{};
                frame_scope sq_sc(e.stack);
                const size_t sn = (nn_cur + 1) / 2, rn = sn + 1;
                limb *sq_s = (nn_cur <= 2) ? s_buf : e.stack.take<limb>(sn);
                limb *sq_r = (nn_cur <= 2) ? r_buf : e.stack.take<limb>(rn);
                const status sqs = plan::fsqrt_residue(e, sq_s, sq_r, n_cur, nn_cur, plan::root_want::remainder, tu);
                if (!sqs.ok()) return propagate_insuff(sqs, start_room, e);
                if (is_zero_n(sq_r, rn)) {
                    nn_cur = strip(sq_s, sn);
                    std::memcpy(n_cur, sq_s, nn_cur * sizeof(limb));
                    took = true;
                }
                return ok_status();
            }

            // Odd prime p >= 3
            const size_t L = (B_cur + p - 1) / p;
            if (L < 6) return ok_status();
            const uint64_t d64 = core::binvert_limb(p) & ((limb(1) << 62) - 1);
            const uint64_t r0 = pow_mod64(n_cur[0], d64);
            if (L <= 63 && ((r0 >> L) != 0 || r0 < 37ull)) return ok_status();
            if (L == 64) {
                const u128_local n128 = nn_cur == 1 ? u128_local(n_cur[0]) : ((u128_local(n_cur[1]) << 64) | n_cur[0]);
                const u128_local d128 = binvert128(u128_local(p)) & ((u128_local(1) << 126) - 1);
                const u128_local r128 = pow_mod128(n128, d128);
                if ((r128 >> 64) != 0 || uint64_t(r128) < 37ull) return ok_status();
            }
            if (L <= 64) {
                const limb cand = r0;
                bool eq = false;
                const status es = exact_pow_eq(e, eq, &cand, 1, p, n_cur, nn_cur, tu);
                if (!es.ok()) return propagate_insuff(es, start_room, e);
                if (eq) {
                    n_cur[0] = cand, nn_cur = 1, took = true;
                }
                return ok_status();
            }

            // L > 64: fast reject via auxiliary primes q = 2 * j * p + 1 < 2^32
            unsigned checked_q = 0;
            for (uint64_t j = 1; checked_q < 4 && j < 256; ++j) {
                if (p > (0xffffffffull - 1) / (2 * j)) break;
                const uint64_t q = 2 * j * p + 1;
                if (!nt::is_prime(q)) continue;
                const limb rq = mod_1(n_cur, nn_cur, q);
                if (rq == 0) continue;
                ++checked_q;
                if (nt::powmod(rq, (q - 1) / p, q) != 1) return ok_status();
            }

            // 2-adic Newton lifting for y = n_cur^(-1/p) mod B^(m + 1)
            const size_t m = (L + 63) / 64;
            const size_t prec = m + 1;
            frame_scope nt_sc(e.stack);
            limb *y = e.stack.take<limb>(prec);
            limb *r = e.stack.take<limb>(prec);
            limb *t_buf = e.stack.take<limb>(prec);
            limb *e_hi = e.stack.take<limb>(prec);
            limb *corr = e.stack.take<limb>(prec);
            limb *zeros = e.stack.take<limb>(prec);
            std::memset(zeros, 0, prec * sizeof(limb));
            const limb inv_p = core::binvert_limb(p);
            std::memset(y, 0, prec * sizeof(limb));
            y[0] = core::binvert_limb(r0);

            for (size_t s_cur = 1; s_cur < prec;) {
                const size_t next_s = sbn4::algo::min(2 * s_cur, prec);
                const size_t delta = next_s - s_cur;
                frame_scope step_sc(e.stack);
                limb *yp = e.stack.take<limb>(next_s);
                pow_mod_bk(e, yp, y, next_s, p, rule);
                const size_t n_trim = sbn4::algo::min(nn_cur, next_s);
                if (n_trim >= next_s) plan::mullo(e, t_buf, n_cur, next_s, yp, next_s, next_s, false, rule);
                else plan::mullo(e, t_buf, yp, next_s, n_cur, n_trim, next_s, false, rule);
                (void)core::sub_n(e_hi, zeros, t_buf + s_cur, delta);
                if (s_cur >= delta) plan::mullo(e, corr, y, s_cur, e_hi, delta, delta, false, rule);
                else plan::mullo(e, corr, e_hi, delta, y, s_cur, delta, false, rule);
                if (delta == 1) {
                    y[s_cur] = corr[0] * inv_p;
                } else {
                    const limb p_val = p;
                    plan::bdiv_q(e, y + s_cur, corr, &p_val, 1, delta, rule);
                }
                s_cur = next_s;
            }

            plan::binvert(e, r, y, prec, prec, rule);
            if (r[m] != 0 || bitlen_n(r, m) != L) return ok_status();
            bool eq = false;
            const status es = exact_pow_eq(e, eq, r, m, p, n_cur, nn_cur, tu);
            if (!es.ok()) return propagate_insuff(es, start_room, e);
            if (eq) {
                nn_cur = strip(r, m);
                std::memcpy(n_cur, r, nn_cur * sizeof(limb));
                took = true;
            }
            return ok_status();
        };

        if (g_exp > 0) {
            nt::word_factor wf[nt::word_factor_max];
            const unsigned nf = nt::factor_word(u128_local(g_exp), wf);
            for (unsigned fi = 0; fi < nf; ++fi) {
                const uint64_t p = uint64_t(wf[fi].p);
                while (g_exp % p == 0) {
                    bool took = false;
                    st = try_prime_exp(p, took);
                    if (!st.ok()) return st;
                    if (!took) break;
                    total_exp *= p;
                    g_exp /= p;
                }
            }
        } else {
            for (uint64_t p = 2;;) {
                const size_t B_cur = bitlen_n(n_cur, nn_cur);
                if (p > B_cur / 5) break;
                if (nt::is_prime(p)) {
                    for (;;) {
                        bool took = false;
                        st = try_prime_exp(p, took);
                        if (!st.ok()) return st;
                        if (!took) break;
                        total_exp *= p;
                    }
                }
                p = (p == 2) ? 3 : (p + 2);
            }
        }
    }

    if (total_exp < 2) {
        is_pp = false;
        return ok_status();
    }

    is_pp = true;
    if (exp_out) *exp_out = total_exp;
    if (base && bn) {
        const size_t max_base = (nn + 1) / 2 + 1;
        limb *bwork = (nn <= 2) ? small_base_acc : e.stack.take<limb>(max_base);
        std::memcpy(bwork, n_cur, nn_cur * sizeof(limb));
        size_t bwn = nn_cur;
        for (size_t idx = 0; idx < 10; ++idx) {
            uint64_t e_q = small_val[idx] / total_exp;
            while (e_q-- > 0) {
                const limb cy = core::mul_1(bwork, bwork, bwn, small_ps[idx]);
                if (cy) bwork[bwn++] = cy;
            }
        }
        const size_t e2 = v2 / size_t(total_exp);
        if (e2) bwn = lshift_bits(bwork, bwork, bwn, e2);
        bwn = strip(bwork, bwn);
        std::memcpy(base, bwork, bwn * sizeof(limb));
        *bn = bwn;
    }
    return ok_status();
}
