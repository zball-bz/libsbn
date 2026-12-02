// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS factor base construction (rational & algebraic primes, free relations, quadratic characters,
// and exact Hensel bad-ideal branching trees). Zero heap allocation, zero TLS (contract 01).
#include "factor/gnfs/fb.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "nt/prime_sieve.hpp"
#include "nt/word.hpp"
#include <cmath>
#include <cstring>

namespace sbn4::factor::gnfs {

namespace {

// Evaluate f(x) and f'(x) modulo p (0 <= r < p).
void eval_f_fp_mod_p(const uint64_t *cm, uint32_t deg, uint64_t r, uint64_t p, uint64_t &val,
                     uint64_t &deriv) noexcept {
    val = cm[deg];
    deriv = 0;
    for (uint32_t i = deg; i-- > 0;) {
        deriv = uint64_t((nt::u128(deriv) * r + val) % p);
        val = uint64_t((nt::u128(val) * r + cm[i]) % p);
    }
}

// Integer polynomial shift h(t) -> h(r + p * u) / p^v (exact in sbig for recursive Hensel bad-ideal splitting).
void shift_and_scale_poly(const sbig *h, uint32_t deg, uint64_t r, uint32_t p, sbig *h_out) noexcept {
    // 1. Taylor shift h(t + r) via synthetic Horner
    for (uint32_t i = 0; i <= deg; ++i) h_out[i] = h[i];
    sbig prod;
    for (uint32_t k = 0; k < deg; ++k) {
        for (uint32_t i = deg; i-- > k;) {
            sbig_mul_u64(prod, h_out[i + 1], r);
            sbig_add(h_out[i], h_out[i], prod);
        }
    }
    // 2. Substitute t -> p * u: h_out[i] *= p^i (use sbig_mul_u64 iteratively to avoid uint64_t overflow for large p)
    for (uint32_t i = 1; i <= deg; ++i) {
        for (uint32_t k = 0; k < i; ++k) sbig_mul_u64(h_out[i], h_out[i], p);
    }
    // 3. Divide out common power of p from all coefficients
    sbig p_sb;
    p_sb.set_u64(p);
    for (;;) {
        bool all_div = true;
        bool any_nz = false;
        for (uint32_t i = 0; i <= deg; ++i) {
            if (!h_out[i].is_zero()) any_nz = true;
            if (sbig_mod_u64(h_out[i], p) != 0) {
                all_div = false;
                break;
            }
        }
        if (!any_nz || !all_div) break;
        for (uint32_t i = 0; i <= deg; ++i) {
            if (h_out[i].is_zero()) continue;
            const bool neg = h_out[i].neg;
            sbig q, rem;
            sbig_divmod_abs(q, rem, h_out[i], p_sb);
            q.neg = neg && !q.is_zero();
            h_out[i] = q;
        }
    }
}

// Recursively build exact Hensel bad-ideal tree for a repeated root `r_local` of `h(u) mod p`.
// `base_res` is the accumulated residue mod `p^(depth-1)`; `p_pow_prev = p^(depth-1)`.
uint32_t build_bad_tree_rec(gnfs_fb &fb, const sbig *h, uint32_t deg, uint32_t p, uint64_t base_res,
                            uint64_t p_pow_prev, uint64_t r_local, uint8_t depth, uint32_t parent_idx,
                            uint8_t &max_depth_out) noexcept {
    if (fb.bad_node_count >= kMaxBadNodes) return UINT32_MAX;
    const uint32_t my_idx = fb.bad_node_count++;
    bad_hensel_node &nd = fb.bad_nodes[my_idx];
    nd = {};
    nd.residue = base_res + r_local * p_pow_prev;
    nd.parent = parent_idx;
    nd.first_child = UINT32_MAX;
    nd.next_sibling = UINT32_MAX;
    nd.col_var = UINT32_MAX;
    nd.col_const = UINT32_MAX;
    nd.depth = depth;
    if (depth > max_depth_out) max_depth_out = depth;

    // Check multiplicity of r_local in h(u) mod p
    uint64_t hm[kMaxDegree + 1];
    for (uint32_t i = 0; i <= deg; ++i) hm[i] = sbig_mod_u64(h[i], p);
    uint64_t val = 0, deriv = 0;
    eval_f_fp_mod_p(hm, deg, r_local, p, val, deriv);
    if (val == 0 && deriv != 0) {
        // Unique simple root in Q_p inside this congruence class!
        nd.is_simple = 1;
        nd.col_var = fb.bad_col_count++;
        nd.col_const = fb.bad_col_count++;
        return my_idx;
    }

    if (depth >= kMaxBadDepth || p_pow_prev > (UINT64_MAX / uint64_t(p)) / uint64_t(p)) {
        // Ultra-rare deep ramification or large bad prime fallback: treat as constant-shift leaf
        nd.col_const = fb.bad_col_count++;
        return my_idx;
    }

    // Shift & scale: h_next(u) = h(r_local + p*u) / p^v
    sbig h_next[kMaxDegree + 1];
    shift_and_scale_poly(h, deg, r_local, p, h_next);
    uint64_t hnm[kMaxDegree + 1];
    for (uint32_t i = 0; i <= deg; ++i) hnm[i] = sbig_mod_u64(h_next[i], p);
    uint64_t next_roots[kMaxDegree];
    const uint32_t nr = poly_roots_mod_u64(hnm, deg, p, next_roots);

    // Every non-matching residue at this depth has constant valuations -> gets one catch-all const column.
    nd.is_dead_else = 1;
    nd.col_const = fb.bad_col_count++;

    const uint64_t p_pow_next = p_pow_prev * uint64_t(p);
    uint32_t prev_child = UINT32_MAX;
    for (uint32_t j = 0; j < nr; ++j) {
        const uint32_t cidx = build_bad_tree_rec(fb, h_next, deg, p, nd.residue, p_pow_next, next_roots[j],
                                                 uint8_t(depth + 1u), my_idx, max_depth_out);
        if (cidx == UINT32_MAX) break;
        if (prev_child == UINT32_MAX)
            fb.bad_nodes[my_idx].first_child = cidx;
        else
            fb.bad_nodes[prev_child].next_sibling = cidx;
        prev_child = cidx;
    }
    return my_idx;
}

// Find bad_prime_root entry for (p, r0) if present.
const bad_prime_root *find_bad_root(const gnfs_fb &fb, uint64_t p, uint64_t r0) noexcept {
    for (uint32_t i = 0; i < fb.bad_root_count; ++i) {
        if (fb.bad_roots[i].p == p && fb.bad_roots[i].r0 == r0) return &fb.bad_roots[i];
    }
    return nullptr;
}

}  // namespace

void gnfs_fb_bytes(uint32_t lim0, uint32_t lim1, uint32_t deg, size_t &persist_bytes, size_t &scratch_bytes) noexcept {
    const uint64_t pi0 = nt::prime_count_upper(lim0 > 16u ? lim0 : 16u) + 64u;
    const uint64_t pi1 = nt::prime_count_upper(lim1 > 16u ? lim1 : 16u) + 64u;
    // Expected algebraic roots per prime <= lim1 is ~1.0; worst case <= 1.25 * pi1 + small margin
    const size_t alg_cap = size_t(pi1 * 13ull / 10ull + 1024u * deg);
    const size_t free_cap = size_t((pi0 < pi1 ? pi0 : pi1) / (deg > 1 ? deg : 1) + 4096u);

    persist_bytes = size_t(pi0) * sizeof(fb_entry) + alg_cap * sizeof(fb_entry) + free_cap * sizeof(free_relation) +
                    size_t(kMaxBadNodes) * sizeof(bad_hensel_node) + 65536u;

    const uint64_t lim_max = lim0 > lim1 ? lim0 : lim1;
    const uint64_t pi_max = nt::prime_count_upper(lim_max > 16u ? lim_max : 16u) + 64u;
    nt::prime_sieve_plan sp{};
    nt::prime_limits lims{};
    lims.threads = 1;
    (void)nt::prime_sieve_query(2, lim_max + 1u, lims, sp);
    scratch_bytes = size_t(pi_max) * sizeof(uint64_t) + size_t(sp.frame_bytes) + 131072u;
}

status gnfs_fb_build(const exec &e, const gnfs_poly &P, uint32_t lim0, uint32_t lim1, uint32_t small_bound,
                     float log_scale0, float log_scale1, frame &persist, frame &scratch, gnfs_fb &out) noexcept {
    out = {};
    out.lim0 = lim0;
    out.lim1 = lim1;
    out.log_scale0 = log_scale0;
    out.log_scale1 = log_scale1;

    const uint64_t lim_max = lim0 > lim1 ? lim0 : lim1;
    if (lim_max < 2u || P.deg < 2u || P.deg > kMaxDegree) return status{code::unsupported, subject::domain, 0, 0, 1};

    frame_scope sc(scratch);

    // 1. Generate all primes in [2, lim_max] via nt::prime_sieve
    nt::prime_sieve_plan sp{};
    nt::prime_limits plims{};
    plims.threads = 1;
    const status qs = nt::prime_sieve_query(2, lim_max + 1u, plims, sp);
    if (!qs.ok()) return qs;

    const uint64_t pi_max = nt::prime_count_upper(lim_max > 16u ? lim_max : 16u) + 64u;
    if (scratch.room() < size_t(pi_max) * sizeof(uint64_t) + size_t(sp.frame_bytes) + 4096u)
        return status{code::insufficient, subject::memory_bytes, 0,
                      size_t(pi_max) * sizeof(uint64_t) + size_t(sp.frame_bytes) + 4096u, scratch.room()};

    uint64_t *primes = scratch.take<uint64_t>(size_t(pi_max));
    const exec sieve_exec{scratch, {}};
    const uint64_t n_primes = nt::prime_sieve_generate(sp, sieve_exec, primes, pi_max);
    SBN4_INVARIANT(n_primes <= pi_max, "gnfs_fb_build: prime count exceeded upper bound");

    // Count primes <= lim0 and <= lim1
    uint64_t n_p0 = 0, n_p1 = 0;
    while (n_p0 < n_primes && primes[n_p0] <= lim0) ++n_p0;
    while (n_p1 < n_primes && primes[n_p1] <= lim1) ++n_p1;

    // 2. Allocate persistent FB arrays
    const size_t alg_cap = size_t(n_p1 * 13ull / 10ull + 1024u * P.deg);
    const size_t free_cap = size_t((n_p0 < n_p1 ? n_p0 : n_p1) + 64u);  // safe cap (shrunk after counting? no, flat)
    // Tighten free_cap using actual density ~1/d!
    const size_t free_alloc = size_t((n_p0 < n_p1 ? n_p0 : n_p1) / (P.deg > 1 ? P.deg : 1) + 4096u);
    (void)free_cap;

    const size_t need_persist = size_t(n_p0) * sizeof(fb_entry) + alg_cap * sizeof(fb_entry) +
                                free_alloc * sizeof(free_relation) + size_t(kMaxBadNodes) * sizeof(bad_hensel_node) +
                                4096u;
    if (persist.room() < need_persist)
        return status{code::insufficient, subject::memory_bytes, 0, need_persist, persist.room()};

    out.rat = persist.take<fb_entry>(size_t(n_p0));
    out.alg = persist.take<fb_entry>(alg_cap);
    out.free_rels = persist.take<free_relation>(free_alloc);
    out.bad_nodes = persist.take<bad_hensel_node>(kMaxBadNodes);

    // 3. Build Rational Factor Base (side 0)
    uint32_t rcnt = 0;
    uint32_t rsmall = 0;
    for (uint64_t i = 0; i < n_p0; ++i) {
        const uint32_t p = uint32_t(primes[i]);
        const uint64_t g1m = sbig_mod_u64(P.g1, p);
        const uint64_t g0m = sbig_mod_u64(P.g0, p);
        uint32_t root = p;  // projective if p | g1
        if (g1m != 0) root = uint32_t((g0m * nt::invmod(g1m, p)) % p);
        const int lp = int(std::lround(std::log2(double(p)) * double(log_scale0)));
        const uint8_t logp = uint8_t(lp < 1 ? 1 : (lp > 255 ? 255 : lp));
        out.rat[rcnt++] = {p, root, logp, 0, 0};
        if (p < small_bound) rsmall = rcnt;
    }
    out.rat_count = rcnt;
    out.rat_small_end = rsmall;

    // 4. Build Algebraic Factor Base (side 1) + Free Relations + Exact Bad-Ideal Hensel Trees
    // Reversed polynomial rev_f(y) = c[0]*y^d + ... + c[d] for projective bad primes (p | gcd(c_d, c_{d-1})).
    sbig rev_f[kMaxDegree + 1];
    for (uint32_t i = 0; i <= P.deg; ++i) rev_f[i] = P.c[P.deg - i];

    // Parallel root computation across e.team for large FB (n_p1 >= 4096), serial for small FB!
    // Each prime produces at most (deg + 1) roots (deg affine + 1 projective).
    struct prime_alg_out {
        uint32_t roots[kMaxDegree + 1];
        uint8_t n_roots;
        uint8_t has_proj;
        uint8_t bad_mask;  // bit j = root j is bad; bit 7 = proj is bad
        uint8_t is_free;
    };

    const bool use_parallel = (e.team.t != nullptr && e.team.width > 1 && n_p1 >= 4096u &&
                               scratch.room() >= size_t(n_p1) * sizeof(prime_alg_out) + 4096u);

    auto process_prime = [&](uint32_t p, prime_alg_out &res) noexcept {
        res.n_roots = 0;
        res.has_proj = 0;
        res.bad_mask = 0;
        res.is_free = 0;

        uint64_t cm[kMaxDegree + 1];
        for (uint32_t k = 0; k <= P.deg; ++k) cm[k] = sbig_mod_u64(P.c[k], p);

        uint64_t r64[kMaxDegree];
        const uint32_t nr = poly_roots_mod_u64(cm, P.deg, p, r64);
        bool any_bad = false;
        for (uint32_t j = 0; j < nr; ++j) {
            res.roots[j] = uint32_t(r64[j]);
            uint64_t val = 0, deriv = 0;
            eval_f_fp_mod_p(cm, P.deg, r64[j], p, val, deriv);
            if (deriv == 0) {
                res.bad_mask |= uint8_t(1u << j);
                any_bad = true;
            }
        }
        res.n_roots = uint8_t(nr);

        if (cm[P.deg] == 0) {
            res.has_proj = 1;
            if (cm[P.deg - 1] == 0) {
                res.bad_mask |= 0x80u;
                any_bad = true;
            }
        }

        // Free relation condition: p <= min(lim0, lim1), p !| c_d, p !| g1, not bad, splits into `deg` simple roots!
        if (!any_bad && !res.has_proj && nr == P.deg && p <= lim0 && sbig_mod_u64(P.g1, p) != 0) {
            res.is_free = 1;
        }
    };

    uint32_t acnt = 0;
    uint32_t asmall = 0;
    uint32_t fcnt = 0;

    auto commit_prime = [&](uint32_t p, const prime_alg_out &res) noexcept {
        const int lp = int(std::lround(std::log2(double(p)) * double(log_scale1)));
        const uint8_t logp = uint8_t(lp < 1 ? 1 : (lp > 255 ? 255 : lp));

        for (uint8_t j = 0; j < res.n_roots; ++j) {
            const uint8_t is_bad = (res.bad_mask >> j) & 1u;
            if (acnt < alg_cap) out.alg[acnt++] = {p, res.roots[j], logp, is_bad, 0};
            if (is_bad && out.bad_root_count < kMaxBadPrimes) {
                uint8_t md = 0;
                const uint32_t rnode = build_bad_tree_rec(out, P.c, P.deg, p, 0, 1, res.roots[j], 1, UINT32_MAX, md);
                if (rnode != UINT32_MAX) out.bad_roots[out.bad_root_count++] = {p, res.roots[j], rnode, md, {}};
            }
        }
        if (res.has_proj) {
            const uint8_t is_bad = (res.bad_mask >> 7) & 1u;
            if (acnt < alg_cap) out.alg[acnt++] = {p, p, logp, is_bad, 0};
            if (is_bad && out.bad_root_count < kMaxBadPrimes) {
                uint8_t md = 0;
                const uint32_t rnode = build_bad_tree_rec(out, rev_f, P.deg, p, 0, 1, 0, 1, UINT32_MAX, md);
                if (rnode != UINT32_MAX) out.bad_roots[out.bad_root_count++] = {p, p, rnode, md, {}};
            }
        }
        if (p < small_bound) asmall = acnt;
        if (res.is_free && fcnt < free_alloc) {
            free_relation &fr = out.free_rels[fcnt++];
            fr.p = p;
            for (uint32_t j = 0; j < P.deg; ++j) fr.roots[j] = res.roots[j];
        }
    };

    if (use_parallel) {
        prime_alg_out *buf = scratch.take<prime_alg_out>(size_t(n_p1));
        struct ctx_t {
            const uint64_t *primes;
            uint64_t n_p1;
            const gnfs_poly *P;
            uint32_t lim0;
            prime_alg_out *buf;
        } ctx{primes, n_p1, &P, lim0, buf};

        team_run(
            e.team,
            [](void *vp, unsigned rank, unsigned width) {
                auto *c = static_cast<ctx_t *>(vp);
                const uint64_t beg = (c->n_p1 * rank) / width;
                const uint64_t end = (c->n_p1 * (rank + 1u)) / width;
                const gnfs_poly &PP = *c->P;
                for (uint64_t i = beg; i < end; ++i) {
                    const uint32_t p = uint32_t(c->primes[i]);
                    prime_alg_out &res = c->buf[i];
                    res.n_roots = 0;
                    res.has_proj = 0;
                    res.bad_mask = 0;
                    res.is_free = 0;
                    uint64_t cm[kMaxDegree + 1];
                    for (uint32_t k = 0; k <= PP.deg; ++k) cm[k] = sbig_mod_u64(PP.c[k], p);
                    uint64_t r64[kMaxDegree];
                    const uint32_t nr = poly_roots_mod_u64(cm, PP.deg, p, r64);
                    bool any_bad = false;
                    for (uint32_t j = 0; j < nr; ++j) {
                        res.roots[j] = uint32_t(r64[j]);
                        uint64_t val = 0, deriv = 0;
                        eval_f_fp_mod_p(cm, PP.deg, r64[j], p, val, deriv);
                        if (deriv == 0) {
                            res.bad_mask |= uint8_t(1u << j);
                            any_bad = true;
                        }
                    }
                    res.n_roots = uint8_t(nr);
                    if (cm[PP.deg] == 0) {
                        res.has_proj = 1;
                        if (cm[PP.deg - 1] == 0) {
                            res.bad_mask |= 0x80u;
                            any_bad = true;
                        }
                    }
                    if (!any_bad && !res.has_proj && nr == PP.deg && p <= c->lim0 && sbig_mod_u64(PP.g1, p) != 0)
                        res.is_free = 1;
                }
            },
            &ctx);

        for (uint64_t i = 0; i < n_p1; ++i) commit_prime(uint32_t(primes[i]), buf[i]);
    } else {
        prime_alg_out tmp{};
        for (uint64_t i = 0; i < n_p1; ++i) {
            const uint32_t p = uint32_t(primes[i]);
            process_prime(p, tmp);
            commit_prime(p, tmp);
        }
    }

    out.alg_count = acnt;
    out.alg_small_end = asmall;
    out.free_count = fcnt;

    // 5. Build kNumQC (= 40) Quadratic Character Ideals (q_i > 2^32, simple degree-1 algebraic ideals)
    uint64_t q_cand = (1ull << 32) + 15ull;  // odd >= 2^32 + 15
    uint32_t qcnt = 0;
    while (qcnt < kNumQC) {
        if (nt::is_prime(q_cand)) {
            uint64_t cm[kMaxDegree + 1];
            for (uint32_t k = 0; k <= P.deg; ++k) cm[k] = sbig_mod_u64(P.c[k], q_cand);
            if (cm[P.deg] != 0) {
                uint64_t roots[kMaxDegree];
                const uint32_t nr = poly_roots_mod_u64(cm, P.deg, q_cand, roots);
                for (uint32_t j = 0; j < nr && qcnt < kNumQC; ++j) {
                    uint64_t val = 0, deriv = 0;
                    eval_f_fp_mod_p(cm, P.deg, roots[j], q_cand, val, deriv);
                    if (deriv != 0) {
                        const uint64_t cd_m = cm[P.deg];
                        const uint64_t shat = uint64_t((nt::u128(cd_m) * roots[j]) % q_cand);
                        out.qc[qcnt++] = {q_cand, shat, cd_m};
                    }
                }
            }
        }
        q_cand += 2ull;
    }
    out.qc_count = qcnt;
    return ok_status();
}

int gnfs_classify_alg_prime(const gnfs_fb &fb, const gnfs_poly &P, uint64_t p, uint32_t exp, int64_t a, uint64_t b,
                            uint64_t cols_out[2]) noexcept {
    if (exp == 0) return 0;

    // Determine projective vs affine root of (a, b) mod p
    const uint64_t b_mod = b % p;
    const bool is_proj = (b_mod == 0);
    uint64_t r0 = p;
    if (!is_proj) {
        const uint64_t a_mod = nt::smod(a, p);
        const uint64_t binv = nt::invmod_u64(b_mod, p);
        if (binv == 0) return -1;
        r0 = uint64_t((nt::u128(a_mod) * binv) % p);
    }

    // Check if (p, r0) is a precomputed bad-ideal Hensel tree root (p <= lim1)
    if (p <= fb.lim1 && fb.bad_root_count > 0) {
        const bad_prime_root *br = find_bad_root(fb, p, r0);
        if (br != nullptr) {
            // Compute u = a/b mod p^max_depth (affine) or u = b/a mod p^max_depth (projective)
            uint64_t pk = 1;
            for (uint8_t d = 0; d < br->max_depth; ++d) pk *= p;
            uint64_t u_full = 0;
            if (!is_proj) {
                const uint64_t am = nt::smod(a, pk);
                const uint64_t bm = b % pk;
                const uint64_t bi = nt::invmod_u64(bm, pk);
                if (bi == 0) return -1;
                u_full = uint64_t((nt::u128(am) * bi) % pk);
            } else {
                const uint64_t am = nt::smod(a, pk);
                const uint64_t bm = b % pk;
                const uint64_t ai = nt::invmod_u64(am, pk);
                if (ai == 0) return -1;
                u_full = uint64_t((nt::u128(bm) * ai) % pk);
            }

            // Walk down the exact Hensel tree matching u_full mod p^depth
            uint32_t cur = br->root_node;
            uint64_t cur_mod = p;
            for (;;) {
                const bad_hensel_node &nd = fb.bad_nodes[cur];
                if (nd.is_simple) {
                    int n = 0;
                    if ((exp & 1u) && nd.col_var != UINT32_MAX) cols_out[n++] = make_bad_col(nd.col_var);
                    if (nd.col_const != UINT32_MAX) cols_out[n++] = make_bad_col(nd.col_const);
                    return n;
                }
                if (nd.first_child == UINT32_MAX) {
                    if (nd.is_dead_else) {
                        // Exact inert/constant-valuation branch (0 lifted roots in Q_p): emit constant bad-ideal col!
                        if (nd.col_const != UINT32_MAX) {
                            cols_out[0] = make_bad_col(nd.col_const);
                            return 1;
                        }
                        return 0;
                    }
                    // Depth-capped unsplit repeated root: reject relation to guarantee 100% exactness
                    return -1;
                }
                const uint64_t next_mod = cur_mod * p;
                const uint64_t u_next = u_full % next_mod;
                uint32_t matched = UINT32_MAX;
                for (uint32_t ch = nd.first_child; ch != UINT32_MAX; ch = fb.bad_nodes[ch].next_sibling) {
                    if (fb.bad_nodes[ch].residue == u_next) {
                        matched = ch;
                        break;
                    }
                }
                if (matched == UINT32_MAX) {
                    // Landed in dead/non-root branch -> constant valuation vector!
                    if (nd.col_const != UINT32_MAX) {
                        cols_out[0] = make_bad_col(nd.col_const);
                        return 1;
                    }
                    return 0;
                }
                cur = matched;
                cur_mod = next_mod;
            }
        }
    }

    // Large prime (p > lim1): verify not ramified!
    if (p > fb.lim1) {
        if (p >= (1ull << 31)) return -1;
        if (is_proj) {
            if (sbig_mod_u64(P.c[P.deg - 1], p) == 0) return -1;
        } else {
            uint64_t cm[kMaxDegree + 1];
            for (uint32_t k = 0; k <= P.deg; ++k) cm[k] = sbig_mod_u64(P.c[k], p);
            uint64_t val = 0, deriv = 0;
            eval_f_fp_mod_p(cm, P.deg, r0, p, val, deriv);
            if (val != 0 || deriv == 0) return -1;
        }
    }

    // Standard unramified prime ideal: emit ONLY if odd exponent!
    if ((exp & 1u) == 0) return 0;
    cols_out[0] = is_proj ? make_alg_proj_ideal(p) : make_alg_affine_ideal(p, r0);
    return 1;
}

bool gnfs_compute_qc_normal(const gnfs_fb &fb, int64_t a, uint64_t b, uint64_t &qc_mask) noexcept {
    uint64_t mask = 0;
    for (uint32_t i = 0; i < fb.qc_count; ++i) {
        const qc_entry &e = fb.qc[i];
        const uint64_t q = e.q;
        const uint64_t am = nt::smod(a, q);
        const uint64_t bm = b % q;
        const uint64_t t1 = uint64_t((nt::u128(e.cd_mod_q) * am) % q);
        const uint64_t t2 = uint64_t((nt::u128(bm) * e.s_hat) % q);
        const uint64_t v = t1 >= t2 ? (t1 - t2) : (t1 + q - t2);
        if (v == 0) return false;
        if (nt::jacobi(v, q) < 0) mask |= (1ull << i);
    }
    qc_mask = mask;
    return true;
}

uint64_t gnfs_compute_qc_free(const gnfs_fb &fb, uint64_t p) noexcept {
    uint64_t mask = 0;
    for (uint32_t i = 0; i < fb.qc_count; ++i) {
        const uint64_t q = fb.qc[i].q;
        if (nt::jacobi(p % q, q) < 0) mask |= (1ull << i);
    }
    return mask;
}

}  // namespace sbn4::factor::gnfs
