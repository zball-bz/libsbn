// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of partitions/pn.cpp's translation unit (p(n) by the Hardy-Ramanujan-Rademacher series; partitions/pn.hpp,
// docs/design/partitions.md, docs/proofs/partitions.md), included there at its place inside the file's anonymous
// namespace (not a header of its own: it uses what the file and the parts before it define). Phase B, one large term in
// fixed point (proofs 4b), and the mid terms' bound (proofs 6c). Before it: partitions/pn_shared.inc; after it:
// partitions/pn_small.inc.

// ---------------------------------------------------------------------------------------------------------------
// Phase B: one large term in fixed point (proofs 4b)

// acc_limbs: the accumulators' (phase B's, or a rank's for a mid term); hb (a mid bound's meter): the shapes to take
template <bool M> bool big_term(ctx<M> &c, const shared &S, const pn_plan &p, uint64_t k, const nt::hrr_value &hv,
                                limb *pos, limb *neg, uint64_t acc_limbs, const bigshape *hb = nullptr) noexcept {
    const bigshape h = hb ? *hb : big_shape(S.v, p.T, k, hv.twos, hv.r3, hv.r2, hv.count);
    const unsigned width = c.threads;
    plan::mul_limits ml;
    ml.threads = width;
    const auto m0 = c.save();
    limb *Z = c.take(h.nef);
    {
        const auto m1 = c.save();
        limb *E = c.take(h.nef), *W = c.take(h.fw), *Wt = c.take(h.fw + 1);
        {
            const auto m2 = c.save();
            const int64_t lE = h.lE - 1;
            if (k <= p.root_max && k == 1) {
                if constexpr (!M) align_copy(E, h.nef, h.ehi, S.E1);
            } else if (k <= p.root_max) {
                // E = exp(C)^(1/k): exp(C)'s error enters divided by k exp(C) / E_k (proofs 4.(b))
                const int64_t lk = 64 - __builtin_clzll(k);
                const int64_t gap = int64_t(std::floor(S.v.Cd / ln2 * (1.0 - 1.0 / double(k)))) - 1 + lk - 1;
                const int64_t lt = lE - 1 + gap;
                // E1's exponent: its top, or one less (the top limb stripped); the root's limbs follow it
                int64_t kr = 0;
                fx E1t{nullptr, 0, 0};
                if constexpr (M) {
                    const int64_t e1 = exp_need_max(S.v.Cd, p.leps_e1) + ((p.leps_e1 - 2) >> 6);   // its top bound
                    for (int64_t d = 0; d < 2; ++d) kr = sbn4::algo::max(kr, fp::root_need(fx{nullptr, e1 - d, 1}, k, lE));
                } else {
                    E1t = trunc(S.E1, lt);
                    kr = fp::root_need(E1t, k, lE);
                }
                limb *zE = c.take(size_t(c.mid ? class_up(kr) : kr) + 1);
                if constexpr (M) {
                    if (c.mid) c.sub(c.mid->sub_max);
                    else
                        for (int64_t kk = sbn4::algo::max<int64_t>(kr - 1, 1); kk <= kr; ++kk) {
                            plan::fp_root_plan rp;
                            if (!plan::fp_root_query(kk, k, ml, rp).ok()) return false;
                            c.sub(rp.frame_bytes);
                        }
                } else if (c.mid) {   // (at its class limbs, on the rank)
                    plan::fp_root_plan rp;
                    must(plan::fp_root_query(class_up(fp::root_need(E1t, k, lE)), k, plan::mul_limits{0, 1}, rp));
                    const fxr r = plan::fp_root_execute(rp, c.e, zE, E1t);
                    align_copy(E, h.nef, h.ehi, fx{zE, r.e, r.ns});
                } else {
                    fxr r;
                    must(fp::root(c.e, r, zE, E1t, k, lE));
                    align_copy(E, h.nef, h.ehi, fx{zE, r.e, r.ns});
                }
            } else {
                // x = C / k (one integer limb, fx fraction limbs), E = exp(x)
                limb *X = c.take(h.fx + 1);
                SBN4_REQUIRE(h.fx <= S.fc, "pn: x's window within C's limbs");
                if constexpr (!M) div_word(X, S.C + (S.fc - h.fx), h.fx + 1, k);
                const int64_t kx = exp_need_max(S.v.Cd / double(k), lE);
                limb *zE = c.take(size_t(c.mid ? class_up(kx) : kx) + 1);
                if constexpr (M) {
                    if (c.mid) {
                        c.sub(c.mid->sub_max);
                    } else {
                        limb t = limb(std::floor(S.v.Cd / double(k)));
                        uint64_t f = 0;
                        int64_t seen[3] = {-1, -1, -1};   // (x's top limb t - 1 .. t + 1: their limbs, each once)
                        for (limb d = 0; d < 3; ++d) {
                            limb tt = t + d - 1;
                            if (!tt) continue;
                            const int64_t kk = fp::exp_need(fx{&tt, 1, 1}, lE);
                            if (kk != seen[0] && kk != seen[1]) f = sbn4::algo::max(f, exp_frame(kk, width));
                            seen[d] = kk;
                        }
                        c.sub(f);
                    }
                } else if (c.mid) {   // (at its class limbs, on the rank)
                    const fx xv = view(X, h.fx + 1, 1);
                    plan::fp_exp_plan ep;
                    must(plan::fp_exp_query(class_up(fp::exp_need(xv, lE)), false, plan::mul_limits{0, 1}, ep));
                    const fxr r = plan::fp_exp_execute(ep, c.e, zE, xv);
                    align_copy(E, h.nef, h.ehi, fx{zE, r.e, r.ns});
                } else {
                    fxr r;
                    must(fp::exp(c.e, r, zE, view(X, h.fx + 1, 1), lE));
                    align_copy(E, h.nef, h.ehi, fx{zE, r.e, r.ns});
                }
            }
            c.rewind(m2);
        }
        // W = 1 - k (1 / C) (fw fraction limbs)
        if constexpr (!M) {
            SBN4_REQUIRE(h.fw <= S.fci, "pn: w's window within 1 / C's limbs");
            const limb carry = core::mul_1(Wt, S.Ci + (S.fci - h.fw), h.fw, k);
            SBN4_REQUIRE(!carry, "pn: k / C < 1");
            (void)carry;
            for (size_t i = 0; i < h.fw; ++i) W[i] = ~Wt[i];
            core::add_1(W, h.fw, 1);   // B^fw - Wt (0 < Wt < B^fw)
        }
        // V = E W: the top nef limbs (scale B^(ehi - nef))
        limb *pv = c.take(h.nef + h.fw);
        c.mul(pv, E, h.nef, W, h.fw);
        const limb *V = pv + h.fw;
        if (hv.count) {
            // P = prod cos (fc fraction limbs)
            limb *P = c.take(h.fc), *cb = c.take(h.fc), *pp = c.take(2 * h.fc);
            for (unsigned i = 0; i < hv.count; ++i) {
                const uint64_t a = hv.angle[i].num, b = hv.angle[i].den;
                // (b <= 12 k <= 12 N < 2^40 for n <= pn_n_max: the fp trig only below cospi's switch, fc < 1024)
                SBN4_REQUIRE(b < (uint64_t(1) << 40), "pn: an angle's denominator below 2^40");
                if (int64_t(h.fc) >= cospi_min_limbs(b)) {
                    cospi_run<M>(c, cb, h.fc, S.pi_fx(), a, b);
                } else {
                    // theta = pi a / b (or pi (b - 2a) / 2b for the sine), fc + 1 fraction limbs; the fp cosine
                    const bool use_cos = 4 * a <= b;
                    const limb nw = use_cos ? a : b - 2 * a, dw = use_cos ? b : 2 * b;
                    const auto mt = c.save();
                    const size_t w = h.fc + 2;
                    limb *t1 = c.take(w + 1), *th = c.take(w + 1);
                    const int64_t lc = -64 * int64_t(h.fc) - 4;
                    // theta < 1: e = 0 and its top limb nonzero (theta >= pi / 2b > 2^-42)
                    const int64_t kc = -((lc - 2) >> 6);
                    limb *zc = c.take(size_t(c.mid ? class_up(kc) : kc) + 1);
                    if constexpr (M) {
                        if (c.mid) {
                            if (class_up(kc) > plan::fp_inline_max) c.sub(c.mid->sub_max);
                        } else if (kc > plan::fp_inline_max) {
                            plan::fp_trig_plan tp;
                            if (!plan::fp_trig_query(kc, use_cos ? plan::fp_trig_fn::cos : plan::fp_trig_fn::sin, ml, tp).ok())
                                return false;
                            c.sub(tp.frame_bytes);
                        }
                    } else {
                        SBN4_REQUIRE(w - 1 <= S.fpk, "pn: theta's window within pi's kept limbs");
                        const limb carry = core::mul_1(t1, S.pi + (S.fpk - (w - 1)), w, nw);
                        t1[w] = carry;
                        div_word(th, t1, w + 1, dw);
                        const fx thf = view(th, w + 1, 2);
                        fxr r;
                        if (c.mid) {   // (at its class limbs, on the rank)
                            const plan::fp_trig_fn fn = use_cos ? plan::fp_trig_fn::cos : plan::fp_trig_fn::sin;
                            plan::fp_trig_plan tp;
                            must(plan::fp_trig_query(class_up(use_cos ? fp::cos_need(thf, lc) : fp::sin_need(thf, lc)), fn,
                                                     plan::mul_limits{0, 1}, tp));
                            r = plan::fp_trig_execute(tp, c.e, zc, thf);
                        } else {
                            must(use_cos ? fp::cos(c.e, r, zc, thf, lc) : fp::sin(c.e, r, zc, thf, lc));
                        }
                        align_copy(cb, h.fc, 0, fx{zc, r.e, r.ns});
                    }
                    c.rewind(mt);
                }
                if (i) {
                    c.mul(pp, P, h.fc, cb, h.fc);
                    if constexpr (!M) std::memcpy(P, pp + h.fc, h.fc * 8);
                } else if constexpr (!M) {
                    std::memcpy(P, cb, h.fc * 8);
                }
            }
            // Z = P V: the top nef limbs (P < 1)
            limb *pz = c.take(h.fc + h.nef);
            c.mul(pz, P, h.fc, V, h.nef);
            if constexpr (!M) std::memcpy(Z, pz + h.fc, h.nef * 8);
        } else if constexpr (!M) {
            std::memcpy(Z, V, h.nef * 8);
        }
        c.rewind(m1);
    }
    // t' = q R Z, t = sign 2^(twos - r2 - 1) t'
    {
        const auto m3 = c.save();
        const size_t f = h.fq, w = f + 1;
        limb *q = c.take(w);
        if constexpr (!M) {
            limb rem[2] = {0, 0};
            static const limb four = 4;
            core::div_short(q, rem, &four, 1, f, S.m24, S.m24[1] ? 2 : 1);   // floor(4 B^f / m), f + 1 limbs
        }
        const limb *qr = q;
        if (hv.r3 || hv.r2) {
            limb *pr = c.take(2 * w);
            SBN4_REQUIRE(f <= S.fr, "pn: q R's window within sqrt 3's limbs");
            const limb *r3 = S.R3 + (S.fr - f), *r2 = S.R2 + (S.fr - f);
            const limb *R = hv.r3 ? r3 : r2;
            if (hv.r3 && hv.r2) {
                limb *r6 = c.take(2 * w);
                c.mul(r6, r3, w, r2, w);
                R = r6 + f;   // sqrt 6: one integer limb, f fraction limbs
            }
            c.mul(pr, q, w, R, w);
            qr = pr + f;   // q R < 1: f + 1 limbs at scale B^-f
        }
        limb *pt = c.take(w + h.nef);
        c.mul(pt, qr, w, Z, h.nef);
        limb *r = c.take(w + h.nef + 2);
        if constexpr (!M) {
            const int64_t sh = 64 * (h.ehi - int64_t(h.nef) - int64_t(f)) + p.e + int64_t(hv.twos) - int64_t(hv.r2) - 1;
            const uint64_t rn = round_shift(r, pt, int64_t(w + h.nef), sh);
            acc_add(hv.sign < 0 ? neg : pos, acc_limbs, r, rn);
        }
        c.rewind(m3);
    }
    c.rewind(m0);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// The mid terms' bound (proofs 6c): k = kbt + 1 .. kb on the ranks

// the shapes of every mid term at most: k = kbt + 1's (each shape decreases in k), the largest twos (16), any r3 and r2,
// fifteen angles, k's bit length 64 in fw; lE the least (the finest exp and root)
bigshape mid_shape(const numbers &v, const pn_plan &p) noexcept {
    bigshape h = big_shape(v, p.T, p.kbt + 1, 16, 1, 0, 15);
    for (unsigned r3 = 0; r3 < 2; ++r3)
        for (unsigned r2 = 0; r2 < 2; ++r2) {
            const bigshape b = big_shape(v, p.T, p.kbt + 1, 16, r3, r2, 15);
            h.L = sbn4::algo::max(h.L, b.L), h.rho = sbn4::algo::max(h.rho, b.rho), h.lE = sbn4::algo::min(h.lE, b.lE);
            h.ehi = sbn4::algo::max(h.ehi, b.ehi), h.fx = sbn4::algo::max(h.fx, b.fx), h.nef = sbn4::algo::max(h.nef, b.nef);
            h.fw = sbn4::algo::max(h.fw, b.fw), h.fc = sbn4::algo::max(h.fc, b.fc), h.fq = sbn4::algo::max(h.fq, b.fq);
        }
    h.fw = sbn4::algo::max(h.fw, cdiv64(h.rho + 4 + 64) + 1);
    return h;
}
// the mid terms' slot: their products' operands at most (E W, P V, q R, its Z; cospi's x, T, U, s at fc + 6 limbs)
plan::slot mid_slot(const pn_plan &p) noexcept {
    const bigshape h = mid_shape(numbers_of((u128(p.n_hi) << 64) | p.n_lo), p);
    const size_t L = sbn4::algo::max({h.nef, h.fw, h.fc + 6, h.fq + 1});
    return plan::slot_of(L, L, mid_rule());
}
// the largest frame of a class plan a mid term may take: exp, roots (sqrt, cbrt, Newton's) and cos, sin at every class
// from fp_inline_max + 1 up to the bound shape's limbs
uint64_t mid_sub_max(const pn_plan &p, const bigshape &h, const numbers &v) noexcept {
    const plan::mul_limits ml{0, 1};
    const int64_t lE = h.lE - 1;
    const uint64_t k_exp = sbn4::algo::max<uint64_t>(p.kbt + 1, p.root_max + 1), k_root = sbn4::algo::max<uint64_t>(p.kbt + 1, 2);
    const int64_t kx = k_exp <= p.kb ? exp_need_max(v.Cd / double(k_exp), lE) : 0;
    int64_t kr = 0;
    if (k_root <= p.root_max) {
        const int64_t e1 = exp_need_max(v.Cd, p.leps_e1) + ((p.leps_e1 - 2) >> 6);
        for (int64_t d = 0; d < 2; ++d) kr = sbn4::algo::max(kr, fp::root_need(fx{nullptr, e1 - d, 1}, k_root, lE));
    }
    // (the fp trig runs below cospi's largest switch alone: fc < 1024)
    const int64_t kc = -((-64 * sbn4::algo::min<int64_t>(int64_t(h.fc), 1023) - 4 - 2) >> 6);
    const int64_t top = class_up(sbn4::algo::max({kx, kr, kc}));
    uint64_t m = 0;
    auto at = [&](const status &s, uint64_t f) { m = sbn4::algo::max(m, s.ok() ? f : UINT64_MAX / 8); };
    for (int64_t K = class_up(plan::fp_inline_max + 1); K <= top; K = class_up(K + 1)) {
        if (K <= class_up(kx)) {
            plan::fp_exp_plan ep;
            at(plan::fp_exp_query(K, false, ml, ep), ep.frame_bytes);
        }
        if (K <= class_up(kr))
            for (uint64_t n : {uint64_t(2), uint64_t(3), uint64_t(4), uint64_t(p.root_max)}) {
                plan::fp_root_plan rp;
                if (n <= p.root_max) at(plan::fp_root_query(K, n, ml, rp), rp.frame_bytes);
            }
        if (K <= class_up(kc))
            for (plan::fp_trig_fn fn : {plan::fp_trig_fn::cos, plan::fp_trig_fn::sin}) {
                plan::fp_trig_plan tp;
                at(plan::fp_trig_query(K, fn, ml, tp), tp.frame_bytes);
            }
    }
    return m;
}
// a rank's frame for the mid terms: the meter of the bound shape on each branch they take (k = 1's copy of exp(C), the
// root of exp(C), exp(C / k)) with the optional takes all taken (sqrt 3 and sqrt 2, angles) and every angle's kind
// (cospi at the largest b of each switch's band, the trig path): their products by the slot, the calls by sub_max
uint64_t mid_frame(const pn_plan &p, const shared &S) noexcept {
    if (p.kbt >= p.kb) return 0;
    const bigshape h = mid_shape(S.v, p);
    mid_mode mm;
    mm.S = mid_slot(p);
    mm.sub_max = mid_sub_max(p, h, S.v);
    nt::hrr_value hv{};
    hv.sign = 1, hv.twos = 16, hv.r3 = 1, hv.r2 = 1;
    const uint64_t bs[4] = {31, 1023, 65535, (uint64_t(1) << 39) + 1};   // (the largest b of cospi's bands)
    hv.count = 4;
    for (unsigned i = 0; i < 4; ++i) hv.angle[i].num = 1, hv.angle[i].den = bs[i];
    // the fp trig's path (fc < 1024, the angle past cospi's switch there): the bound shape with fc at most 1023
    bigshape ht = h;
    ht.fc = sbn4::algo::min<size_t>(h.fc, 1023);
    nt::hrr_value hvt = hv;
    hvt.count = 1, hvt.angle[0].den = 65537;
    uint64_t peak = 0;
    for (uint64_t k : {p.kbt + 1, sbn4::algo::max<uint64_t>(p.kbt + 1, 2), sbn4::algo::max<uint64_t>(p.kbt + 1, p.root_max + 1)}) {
        if (k > p.kb) continue;
        for (int trig = 0; trig < 2; ++trig) {
            ctx<true> c{1};
            c.mid = &mm;
            if (!big_term<true>(c, S, p, k, trig ? hvt : hv, nullptr, nullptr, p.rank_acc_limbs, trig ? &ht : &h) || c.failed)
                return UINT64_MAX / 8;
            peak = sbn4::algo::max(peak, c.peak);
        }
    }
    return peak;
}
