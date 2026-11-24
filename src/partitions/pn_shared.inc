// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of partitions/pn.cpp's translation unit (p(n) by the Hardy-Ramanujan-Rademacher series; partitions/pn.hpp,
// docs/design/partitions.md, docs/proofs/partitions.md), included there at its place inside the file's anonymous
// namespace (not a header of its own: it uses what the file and the parts before it define). The shared values (phase
// A, fixed point: proofs 3). Before it: the plan's numbers and the integers in partitions/pn.cpp; after it:
// partitions/pn_big.inc.

// ---------------------------------------------------------------------------------------------------------------
// The shared values (phase A, fixed point: proofs 3)

struct shared {
    numbers v;
    u128 n;
    limb m24[2];   // 24 n - 1
    int64_t e, T;
    limb *C, *Ci, *pi, *R3, *R2, *Gs[2][2];   // 1 + fc, fci, 1 + fpk, 1 + fr, 1 + fr, fqs limbs
    size_t fc, fci, fpk, fr, fqs;
    fx E1{nullptr, 0, 0};
    fx mfx() const noexcept { return fx{m24, m24[1] ? 2 : 1, uint64_t(m24[1] ? 2 : 1)}; }
    // (a metering pass has no values: the views are shapes then)
    fx C_fx() const noexcept { return C ? view(C, 1 + fc, 1) : fx{nullptr, 1, uint64_t(1 + fc)}; }
    fx Ci_fx() const noexcept { return Ci ? view(Ci, fci, 0) : fx{nullptr, 0, uint64_t(fci)}; }
    fx pi_fx() const noexcept { return pi ? view(pi, 1 + fpk, 1) : fx{nullptr, 1, uint64_t(1 + fpk)}; }
};

// exp's result limbs for x = C / k (x.e = 1) at leps: the largest over x's top limb floor(Cd / k) - 1 .. + 1
int64_t exp_need_max(double xd, int64_t leps) noexcept {
    int64_t k = 0;
    const double t0 = std::floor(xd);
    for (double t = t0 - 1; t <= t0 + 1; t += 1) {
        if (t < 1) continue;
        limb tw = limb(t);
        k = sbn4::algo::max(k, fp::exp_need(fx{&tw, 1, 1}, leps));
    }
    return k;
}
uint64_t exp_frame(int64_t k, unsigned threads) noexcept {
    if (k <= plan::fp_inline_max) return 0;
    plan::mul_limits ml;
    ml.threads = threads;
    plan::fp_exp_plan ep;
    return plan::fp_exp_query(k, false, ml, ep).ok() ? ep.frame_bytes : UINT64_MAX / 4;
}

// A mid term's exp, root and trig calls run at class limbs (docs/proofs/partitions.md 6c): k itself to 64 limbs, above
// it the smallest of sixteen steps per octave, ceil(2^o 2^(j / 16)) (j = 0 .. 16), at or above k; more limbs give a
// finer grid, so each call stays within its bound, and the plans of the classes bound every mid term's frame
constexpr uint64_t class_steps[16] = {4294967296u, 4482910208u, 4679089987u, 4883835055u, 5097496064u, 5320434964u,
                                      5553042631u, 5795719296u, 6048888998u, 6312996151u, 6588531124u, 6876018893u,
                                      7176021029u, 7489140010u, 7816017866u, 8157338131u};   // ceil(2^32 2^(j / 16))
int64_t class_up(int64_t k) noexcept {
    if (k <= 64) return k;
    const int o = 63 - __builtin_clzll(uint64_t(k));
    for (const uint64_t m : class_steps) {
        const int64_t c = int64_t(((u128(m) << o) + 0xffffffffu) >> 32);
        if (c >= k) return c;
    }
    return int64_t(1) << (o + 1);
}

template <bool M> bool phase_a(ctx<M> &c, shared &S, const pn_plan &p, unsigned width) noexcept {
    // the kept values (rewound only at the run's end): C and pi's kept part first, exp(C) right after them (only they and
    // its result live through its frame, the run's largest), then the rest
    S.C = c.take(1 + S.fc);
    S.pi = c.take(1 + S.fpk);
    plan::mul_limits ml;
    ml.threads = width;
    // C = pi sqrt(24 n - 1) / 6 (one integer limb, fc fraction limbs), pi's kept part
    {
        const auto m = c.save();
        series::series_limits sl;
        sl.threads = width;
        series::series_switches sw;
        // pi's plan (62 KB): in the frame for the run, on the machine stack for the meter (the query's)
        series::constant_plan *cpp = reinterpret_cast<series::constant_plan *>(c.take(sizeof(series::constant_plan) / 8 + 1));
        series::constant_plan meter_plan;
        series::constant_plan &cp = M ? meter_plan : *cpp;
        if constexpr (M) (void)cpp;
        if (!series::constant_query(series::constant_id::pi, -64 * int64_t(S.fc + 2), sl, sw, cp).ok()) return false;
        limb *zp = c.take(size_t(cp.limbs));
        fx pi{zp, 0, 0};
        if constexpr (M) c.sub(cp.frame_bytes);
        else {
            const fxr r = series::constant_execute(cp, c.e, zp);
            pi = fx{zp, r.e, r.ns};
        }
        const fx mf = S.mfx();
        const int64_t ls = -64 * int64_t(S.fc + 2) - 8, ks = fp::sqrt_need(mf, ls);
        limb *zs = c.take(size_t(ks) + 1);
        fx s{zs, 0, 0};
        if constexpr (M) {
            if (ks > plan::fp_inline_max) {
                plan::fp_plan fq;
                if (!plan::fp_sqrt_query(ks, fp::len(mf.ns), ml, fq).ok()) return false;
                c.sub(fq.frame_bytes);
            }
        } else {
            fxr r;
            must(fp::sqrt(c.e, r, zs, mf, ls));
            s = fx{zs, r.e, r.ns};
        }
        const size_t w = S.fc + 2;   // one integer limb, fc + 1 fraction limbs
        limb *pf = c.take(w), *sf = c.take(w), *pr = c.take(2 * w), *q6 = c.take(2 * w);
        if constexpr (!M) {
            align_copy(pf, w, 1, pi);
            align_copy(sf, w, 1, s);
        }
        c.mul(pr, pf, w, sf, w);
        if constexpr (!M) {
            div_word(q6, pr, 2 * w, 6);
            std::memcpy(S.C, q6 + (S.fc + 2), (1 + S.fc) * 8);   // weights B^(-fc) .. B^0 of B^(-2(fc+1)) units
            std::memcpy(S.pi, pf + (S.fc + 1 - S.fpk), (1 + S.fpk) * 8);
        }
        c.rewind(m);
    }
    // exp(C) for the roots (its plan within what the takes leave of the query's limit: the exp's ladder)
    if (p.root_max) {
        const int64_t kE = exp_need_max(S.v.Cd, p.leps_e1);
        limb *zE = c.take(size_t(kE) + 1);
        if constexpr (M) {
            limb t = limb(std::floor(S.v.Cd));
            uint64_t f = 0;
            for (const int64_t kk : {kE, fp::exp_need(fx{&t, 1, 1}, p.leps_e1)}) {
                if (kk <= plan::fp_inline_max) continue;
                plan::fp_exp_plan ep;
                const status st = plan::fp_exp_query(kk, false, plan::mul_limits{c.left(), width}, ep);
                if (st.ok()) f = sbn4::algo::max(f, ep.frame_bytes);
                else if (st.c == code::insufficient) f = sbn4::algo::max(f, st.needed);
                else return false;
            }
            c.sub(f);
            S.E1 = fx{nullptr, int64_t(kE), uint64_t(kE)};   // the shape: e at most kE limbs above the grid
        } else {
            fxr r;
            must(fp::exp(c.e, r, zE, S.C_fx(), p.leps_e1));
            S.E1 = fx{zE, r.e, r.ns};
        }
    }
    S.Ci = c.take(S.fci);
    S.R3 = c.take(1 + S.fr);
    S.R2 = c.take(1 + S.fr);
    for (auto &row : S.Gs)
        for (auto &g : row) g = c.take(S.fqs);
    // 1 / C (fci fraction limbs)
    {
        const auto m = c.save();
        limb top = 81;   // a shape for the meter: C's top limb is floor(C) >= 81
        const fx cf = M ? fx{&top, 1, uint64_t(1 + S.fc)} : S.C_fx();
        const int64_t li = -64 * int64_t(S.fci) - 8, ki = fp::inv_need(cf, li);
        limb *zi = c.take(size_t(ki) + 1);
        if constexpr (M) {
            if (ki > plan::fp_inline_max) {
                plan::fp_plan fq;
                if (!plan::fp_inv_query(ki, int64_t(1 + S.fc), ml, fq).ok()) return false;
                c.sub(fq.frame_bytes);
            }
        } else {
            fxr r;
            must(fp::inv(c.e, r, zi, cf, li));
            align_copy(S.Ci, S.fci, 0, fx{zi, r.e, r.ns});
        }
        c.rewind(m);
    }
    // sqrt 3, sqrt 2 (one integer limb, fr fraction limbs)
    for (int j = 0; j < 2; ++j) {
        const auto m = c.save();
        static const limb three = 3, two = 2;
        const fx a{j ? &two : &three, 1, 1};
        const int64_t lr = -64 * int64_t(S.fr) - 8, kr = fp::sqrt_need(a, lr);
        limb *zr = c.take(size_t(kr) + 1);
        if constexpr (M) {
            if (kr > plan::fp_inline_max) {
                plan::fp_plan fq;
                if (!plan::fp_sqrt_query(kr, 1, ml, fq).ok()) return false;
                c.sub(fq.frame_bytes);
            }
        } else {
            fxr r;
            must(fp::sqrt(c.e, r, zr, a, lr));
            align_copy(j ? S.R2 : S.R3, 1 + S.fr, 1, fx{zr, r.e, r.ns});
        }
        c.rewind(m);
    }
    // phase C's prefactors q R (q = 4 / (24 n - 1); R = 1, sqrt 3, sqrt 2, sqrt 6), fqs fraction limbs
    {
        const auto m = c.save();
        const size_t f = S.fqs, w = f + 1;
        limb *q = c.take(w), *r6 = c.take(2 * w), *pr = c.take(2 * w);
        SBN4_REQUIRE(f <= S.fr, "pn: the prefactors' window within sqrt 3's limbs");
        const limb *r3 = S.R3 + (S.fr - f), *r2 = S.R2 + (S.fr - f);   // top 1 + f limbs
        if constexpr (!M) {
            limb rem[2] = {0, 0};
            static const limb four = 4;
            core::div_short(q, rem, &four, 1, f, S.m24, S.m24[1] ? 2 : 1);   // floor(4 B^f / m): f + 1 limbs
            std::memcpy(S.Gs[0][0], q, f * 8);
        }
        c.mul(r6, r3, w, r2, w);   // sqrt 6 at [f, 2f + 1)
        c.mul(pr, q, w, r3, w);
        if constexpr (!M) std::memcpy(S.Gs[1][0], pr + f, f * 8);
        c.mul(pr, q, w, r2, w);
        if constexpr (!M) std::memcpy(S.Gs[0][1], pr + f, f * 8);
        c.mul(pr, q, w, r6 + f, w);
        if constexpr (!M) std::memcpy(S.Gs[1][1], pr + f, f * 8);
        c.rewind(m);
    }
    return true;
}
