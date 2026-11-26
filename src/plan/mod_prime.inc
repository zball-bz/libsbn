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
    const size_t ew = R.elem_words();
    frame &rf = R.work_frame(e.stack);
    frame_scope scope(rf);
    limb *exp_buf = rf.take<limb>(nn);
    limb *x = rf.take<limb>(ew);
    limb *v0 = rf.take<limb>(ew);
    limb *v1 = rf.take<limb>(ew);
    limb *w = rf.take<limb>(ew);
    limb *t0 = rf.take<limb>(ew);
    limb *pm = rf.take<limb>(ew);
    limb *m1 = rf.take<limb>(ew);
    limb *two = rf.take<limb>(ew);

    // 1) Base-2 SPRP: n - 1 = 2^s * d
    std::memcpy(exp_buf, n, nn * sizeof(limb));
    exp_buf[0] -= 1;   // n >= 2^104 is odd
    const size_t s = ctz_n(exp_buf, nn);
    const size_t dn = rshift_bits(exp_buf, exp_buf, nn, s);
    const size_t dbits = bitlen_n(exp_buf, dn);

    R.add(two, R.one_ptr(), R.one_ptr());
    R.neg(m1, R.one_ptr());
    std::memcpy(x, two, ew * sizeof(limb));   // 2^1 mod n
    for (size_t b = dbits - 1; b-- > 0;) {
        R.sqr(e, x, x);
        if ((exp_buf[b >> 6] >> (b & 63)) & 1ull) R.add(x, x, x);
    }

    bool mr_pass = (cmp_n(x, R.one_ptr(), ew) == 0) || (cmp_n(x, m1, ew) == 0);
    for (size_t u = 1; u < s && !mr_pass; ++u) {
        R.sqr(e, x, x);
        if (cmp_n(x, R.one_ptr(), ew) == 0) return false;
        if (cmp_n(x, m1, ew) == 0) mr_pass = true;
    }
    if (!mr_pass) return false;

    // 2) Extra-strong Lucas (Q = 1): find P = 3, 4, ... with jacobi(P^2 - 4, n) == -1
    // Reject perfect squares lazily when P == 10 (~0.8% of primes/composites, 100% of squares).
    limb P = 3;
    for (;; ++P) {
        if (P == 10) {
            limb s_small[16]{}, r_small[17]{};
            if (nn > 16) {
                const unsigned threads = e.team.t ? e.team.width : 1u;
                plan::sqrt_plan sp_sq{};
                out_st = plan::sqrt_query(nn, plan::root_want::remainder, mul_limits{0, threads}, sp_sq, tu);
                if (!out_st.ok()) return false;
                const size_t sn = (nn + 1) / 2, rn = sn + 1;
                const uint64_t need_sq = take_limbs_bytes(sn) + take_limbs_bytes(rn) + sp_sq.frame_bytes;
                if (e.stack.room() < need_sq) {
                    out_st = insufficient_mem(need_sq, e.stack.room());
                    return false;
                }
            }
            frame_scope sq_sc(e.stack);
            const size_t sn = (nn + 1) / 2, rn = sn + 1;
            limb *sq_s = (nn <= 16) ? s_small : e.stack.take<limb>(sn);
            limb *sq_r = (nn <= 16) ? r_small : e.stack.take<limb>(rn);
            out_st = plan::fsqrt_residue(e, sq_s, sq_r, n, nn, plan::root_want::remainder, tu);
            if (!out_st.ok()) return false;
            if (is_zero_n(sq_r, rn)) return false;
        }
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
    std::memcpy(v0, two, ew * sizeof(limb));
    std::memcpy(v1, pm, ew * sizeof(limb));
    for (size_t b = ebits; b-- > 0;) {
        R.mul(e, w, v0, v1);
        R.sub(w, w, pm);
        if ((exp_buf[b >> 6] >> (b & 63)) & 1ull) {
            R.sqr(e, t0, v1);
            R.sub(v1, t0, two);
            std::memcpy(v0, w, ew * sizeof(limb));
        } else {
            R.sqr(e, t0, v0);
            R.sub(v0, t0, two);
            std::memcpy(v1, w, ew * sizeof(limb));
        }
    }

    R.neg(m1, two);
    R.add(t0, v1, v1);
    R.mul(e, w, pm, v0);
    if (cmp_n(t0, w, ew) == 0 && (cmp_n(v0, two, ew) == 0 || cmp_n(v0, m1, ew) == 0)) return true;

    for (size_t k = 0; k + 1 < t_val; ++k) {
        if (is_zero_n(v0, ew)) return true;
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
    if (nn <= small_mont_max) {
        alignas(64) limb local_rf_buf[256]{};
        frame local_rf(local_rf_buf, sizeof(local_rf_buf));
        core::mont::ctx C{};
        core::mont::init(C, n, nn, /*need_r2=*/false);
        small_mont_ring R{&C, &local_rf};
        res = is_prime_ring(e, R, n, nn, tu, st);
    } else if (nn <= 16) {
        alignas(64) uint8_t local_buf[small_stack_frame_bytes];
        frame local_f(local_buf, sizeof(local_buf));
        const exec local_e{local_f, e.team};
        big_mont bm{};
        st = bm.setup(local_e, n, nn, tu, /*need_r2=*/false, 12 * nn, 0);
        if (!st.ok()) return st;
        big_mont_ring R{&bm};
        res = is_prime_ring(local_e, R, n, nn, tu, st);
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

    static constexpr uint32_t small_ps[10] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31};
    static constexpr uint64_t small_prod = 100280245065ull;   // 3 * 5 * ... * 31
    static constexpr uint64_t pp_reject_prods[7] = {
        16043263382808092801ull,   // 37..79
        1247644544258044721ull,    // 83..127
        239868713978954299ull,     // 131..167
        1709110503185451733ull,    // 173..211
        10035613150904381021ull,   // 223..257
        123742094914546711ull,     // 263..293
        9473323417ull,             // 307..317
    };
    static constexpr uint16_t pp_reject_primes[55] = {
        37,  41,  43,  47,  53,  59,  61,  67,  71,  73,  79,
        83,  89,  97,  101, 103, 107, 109, 113, 127,
        131, 137, 139, 149, 151, 157, 163, 167,
        173, 179, 181, 191, 193, 197, 199, 211,
        223, 227, 229, 233, 239, 241, 251, 257,
        263, 269, 271, 277, 281, 283, 293,
        307, 311, 313, 317,
    };
    static constexpr uint8_t pp_reject_off[8] = {0, 11, 20, 28, 36, 44, 51, 55};

    // Fast single-prime-factor rejection before any query/copy/allocation.
    const limb rem_small = mod_1(n, nn, small_prod);
    const uint64_t g_small = gcd_u64(rem_small, small_prod);
    if (g_small > 1) {
        for (uint32_t q : small_ps) {
            if (rem_small % q == 0 && mod_1(n, nn, uint64_t(q) * q) != 0) {
                is_pp = false;
                return ok_status();
            }
        }
    } else if (v2 == 0) {
        for (size_t b = 0; b < 7; ++b) {
            const limb r_blk = mod_1(n, nn, pp_reject_prods[b]);
            const uint64_t g = gcd_u64(r_blk, pp_reject_prods[b]);
            if (g > 1) {
                for (size_t idx = pp_reject_off[b]; idx < pp_reject_off[b + 1]; ++idx) {
                    const uint64_t q = pp_reject_primes[idx];
                    if (g % q == 0 && mod_1(n, nn, q * q) != 0) {
                        is_pp = false;
                        return ok_status();
                    }
                }
            }
        }
    }

    const size_t start_room = e.stack.room();
    const unsigned threads = e.team.t ? e.team.width : 1u;
    const mul_rule rule{&tu, threads, false};

    limb small_ncur[4]{};
    limb small_base_acc[4]{};
    limb *n_mut = (nn <= 2) ? small_ncur : nullptr;
    bool heavy_ready = (nn <= 2);
    frame_scope scope(e.stack);
    auto ensure_n_mut = [&]() noexcept -> status {
        if (n_mut) return ok_status();
        const uint64_t need_n = take_limbs_bytes(nn + 2);
        if (e.stack.room() < need_n) return insufficient_mem(need_n, start_room);
        n_mut = e.stack.take<limb>(nn + 2);
        return ok_status();
    };
    auto ensure_workspace = [&]() noexcept -> status {
        if (heavy_ready) return ok_status();
        const status nst = ensure_n_mut();
        if (!nst.ok()) return nst;
        plan::sqrt_plan sp_sq{};
        status qst = plan::sqrt_query(nn, plan::root_want::remainder, mul_limits{0, threads}, sp_sq, tu);
        if (!qst.ok()) return qst;
        const size_t max_m = (nn + 2) / 3 + 2;
        mul_plan mp_full{};
        qst = plan::mul_query(nn, nn, false, mul_limits{0, threads}, mp_full, tu);
        if (!qst.ok()) return qst;
        const uint64_t bdiv_b =
            plan::binvert_bytes(max_m, nn, rule) + plan::mullo_need(max_m, max_m, max_m, false, rule).frame;
        const uint64_t pow_b = 5 * take_limbs_bytes(nn + 2) + mp_full.frame_bytes;
        const uint64_t sq_b = take_limbs_bytes((nn + 1) / 2) + take_limbs_bytes((nn + 1) / 2 + 1) + sp_sq.frame_bytes;
        const uint64_t rem_persist = take_limbs_bytes(nn + 2) + 4 * take_limbs_bytes(max_m);
        const uint64_t newton_b = 7 * take_limbs_bytes(max_m) + bdiv_b;
        const uint64_t rem_need = rem_persist + sbn4::algo::max({sq_b, newton_b, pow_b});
        if (e.stack.room() < rem_need) {
            const size_t used = start_room > e.stack.room() ? (start_room - e.stack.room()) : 0;
            return insufficient_mem(used + rem_need, start_room);
        }
        heavy_ready = true;
        return ok_status();
    };

    const limb *n_view = n;
    size_t nn_view = nn;
    uint64_t g_exp = uint64_t(v2);
    uint32_t small_val[10]{};
    if (v2 > 0 || g_small > 1) {
        const status wst = ensure_n_mut();
        if (!wst.ok()) return wst;
        nn_view = rshift_bits(n_mut, n, nn, v2);
        if (g_small > 1) {
            for (size_t idx = 0; idx < 10; ++idx) {
                const uint32_t q = small_ps[idx];
                if (rem_small % q != 0) continue;
                uint32_t vq = 0;
                while (mod_1(n_mut, nn_view, q) == 0) {
                    divrem_1(n_mut, n_mut, nn_view, q);
                    nn_view = strip(n_mut, nn_view);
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
        n_view = n_mut;
    }

    static constexpr uint64_t aux_prods[4] = {
        13892345347612523203ull,   // {1103, 1427, 8867, 22679, 43891}
        1046001775976221ull,       // {2311, 2731, 3571, 46411}
        6933347006212695311ull,    // {3527, 3923, 5003, 9029, 11093}
        303379259ull,              // {14947, 20297}
    };
    struct aux_q_entry { uint16_t q; uint8_t bucket; };
    static constexpr aux_q_entry aux_qs[16] = {
        {1103, 0}, {1427, 0}, {8867, 0}, {22679, 0}, {43891, 0},
        {2311, 1}, {2731, 1}, {3571, 1}, {46411, 1},
        {3527, 2}, {3923, 2}, {5003, 2}, {9029, 2}, {11093, 2},
        {14947, 3}, {20297, 3},
    };
    uint64_t aux_rem[4]{};
    bool aux_valid[4]{};

    uint64_t n0_pow2[62]{};
    bool n0_pow2_valid = false;
    auto build_n0_pow2 = [&]() noexcept {
        uint64_t a = n_view[0];
        for (unsigned b = 0; b < 62; ++b) {
            n0_pow2[b] = a;
            a *= a;
        }
        n0_pow2_valid = true;
    };

    uint64_t total_exp = 1;
    status st = ok_status();
    if (nn_view == 1 && n_view[0] == 1) {
        total_exp = g_exp;
    } else {
        auto try_prime_exp = [&](uint64_t p, bool &took) noexcept -> status {
            took = false;
            const size_t B_cur = bitlen_n(n_view, nn_view);
            if (p == 2) {
                if ((n_view[0] & 7ull) != 1ull) return ok_status();
                const limb r45045 = mod_1(n_view, nn_view, 45045ull);
                if (!((sq_mask_63 >> (r45045 % 63)) & 1ull)) return ok_status();
                if (!((sq_mask_65 >> (r45045 % 65)) & 1ull)) return ok_status();
                if (!((sq_mask_11 >> (r45045 % 11)) & 1ull)) return ok_status();
                const status wst = ensure_workspace();
                if (!wst.ok()) return wst;
                limb s_buf[4]{}, r_buf[4]{};
                frame_scope sq_sc(e.stack);
                const size_t sn = (nn_view + 1) / 2, rn = sn + 1;
                limb *sq_s = (nn_view <= 2) ? s_buf : e.stack.take<limb>(sn);
                limb *sq_r = (nn_view <= 2) ? r_buf : e.stack.take<limb>(rn);
                const status sqs = plan::fsqrt_residue(e, sq_s, sq_r, n_view, nn_view, plan::root_want::remainder, tu);
                if (!sqs.ok()) return propagate_insuff(sqs, start_room, e);
                if (is_zero_n(sq_r, rn)) {
                    nn_view = strip(sq_s, sn);
                    std::memcpy(n_mut, sq_s, nn_view * sizeof(limb));
                    n_view = n_mut;
                    n0_pow2_valid = false;
                    aux_valid[0] = aux_valid[1] = aux_valid[2] = aux_valid[3] = false;
                    took = true;
                }
                return ok_status();
            }

            // Odd prime p >= 3
            const size_t L = (B_cur + p - 1) / p;
            if (L < 6) return ok_status();
            if (!n0_pow2_valid) build_n0_pow2();
            const uint64_t d64 = core::binvert_limb(p) & ((limb(1) << 62) - 1);
            uint64_t r0 = 1;
            const unsigned early_bits = (L <= 60) ? unsigned(L + 2) : 62u;
            for (unsigned b = 0; b < early_bits; ++b) {
                if ((d64 >> b) & 1ull) r0 *= n0_pow2[b];
            }
            if (L <= 60) {
                const uint64_t mask = (limb(1) << (L + 4)) - 1;
                const uint64_t r_part = r0 & mask;
                if ((r_part >> L) != 0 || r_part < 37ull) return ok_status();
                for (unsigned b = early_bits; b < 62; ++b) {
                    if ((d64 >> b) & 1ull) r0 *= n0_pow2[b];
                }
            }
            if (L <= 63 && ((r0 >> L) != 0 || r0 < 37ull)) return ok_status();
            if (L == 64) {
                const u128_local n128 =
                    nn_view == 1 ? u128_local(n_view[0]) : ((u128_local(n_view[1]) << 64) | n_view[0]);
                const u128_local d128 = binvert128(u128_local(p)) & ((u128_local(1) << 126) - 1);
                const u128_local r128 = pow_mod128(n128, d128);
                if ((r128 >> 64) != 0 || uint64_t(r128) < 37ull) return ok_status();
            }
            if (L <= 64) {
                const status wst = ensure_workspace();
                if (!wst.ok()) return wst;
                const limb cand = r0;
                bool eq = false;
                const status es = exact_pow_eq(e, eq, &cand, 1, p, n_view, nn_view, tu);
                if (!es.ok()) return propagate_insuff(es, start_room, e);
                if (eq) {
                    n_mut[0] = cand, nn_view = 1, n_view = n_mut;
                    n0_pow2_valid = false;
                    aux_valid[0] = aux_valid[1] = aux_valid[2] = aux_valid[3] = false;
                    took = true;
                }
                return ok_status();
            }

            // L > 64: fast reject via precomputed auxiliary-prime buckets (p <= 61) or direct search
            if (p <= 61) {
                const size_t q_begin = (p <= 31) ? 0 : 9;
                const size_t q_end = (p <= 31) ? 9 : 16;
                for (size_t qi = q_begin; qi < q_end; ++qi) {
                    const uint64_t q = aux_qs[qi].q;
                    if ((q - 1) % (2 * p) != 0) continue;
                    const uint8_t b = aux_qs[qi].bucket;
                    if (!aux_valid[b]) {
                        aux_rem[b] = mod_1(n_view, nn_view, aux_prods[b]);
                        aux_valid[b] = true;
                    }
                    const limb rq = aux_rem[b] % q;
                    if (rq == 0) continue;
                    if (nt::powmod(rq, (q - 1) / p, q) != 1) return ok_status();
                }
            } else {
                unsigned checked_q = 0;
                for (uint64_t j = 1; checked_q < 4 && j < 256; ++j) {
                    if (p > (0xffffffffull - 1) / (2 * j)) break;
                    const uint64_t q = 2 * j * p + 1;
                    if (!nt::is_prime(q)) continue;
                    const limb rq = mod_1(n_view, nn_view, q);
                    if (rq == 0) continue;
                    ++checked_q;
                    if (nt::powmod(rq, (q - 1) / p, q) != 1) return ok_status();
                }
            }

            // 2-adic Newton lifting for y = n_view^(-1/p) mod B^(m + 1)
            const status wst = ensure_workspace();
            if (!wst.ok()) return wst;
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
                const size_t n_trim = sbn4::algo::min(nn_view, next_s);
                if (n_trim >= next_s) plan::mullo(e, t_buf, n_view, next_s, yp, next_s, next_s, false, rule);
                else plan::mullo(e, t_buf, yp, next_s, n_view, n_trim, next_s, false, rule);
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
            const status es = exact_pow_eq(e, eq, r, m, p, n_view, nn_view, tu);
            if (!es.ok()) return propagate_insuff(es, start_room, e);
            if (eq) {
                nn_view = strip(r, m);
                std::memcpy(n_mut, r, nn_view * sizeof(limb));
                n_view = n_mut;
                n0_pow2_valid = false;
                aux_valid[0] = aux_valid[1] = aux_valid[2] = aux_valid[3] = false;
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
            static constexpr uint16_t small_exp_primes[96] = {
                2,   3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,
                59,  61,  67,  71,  73,  79,  83,  89,  97,  101, 103, 107, 109, 113, 127, 131,
                137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223,
                227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311,
                313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409,
                419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 509,
            };
            size_t pi = 0;
            for (;;) {
                const uint64_t p = pi < 96 ? small_exp_primes[pi] : (small_exp_primes[95] + 2 * (pi - 95));
                if (p > bitlen_n(n_view, nn_view) / 5) break;
                if (pi < 96 || nt::is_prime(p)) {
                    for (;;) {
                        bool took = false;
                        st = try_prime_exp(p, took);
                        if (!st.ok()) return st;
                        if (!took) break;
                        total_exp *= p;
                    }
                }
                ++pi;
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
        if (nn > 2 && e.stack.room() < take_limbs_bytes(max_base)) {
            const size_t used = start_room > e.stack.room() ? (start_room - e.stack.room()) : 0;
            return insufficient_mem(used + take_limbs_bytes(max_base), start_room);
        }
        limb *bwork = (nn <= 2) ? small_base_acc : e.stack.take<limb>(max_base);
        std::memcpy(bwork, n_view, nn_view * sizeof(limb));
        size_t bwn = nn_view;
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
