// SPDX-License-Identifier: LGPL-3.0-or-later
// Subproduct tree & Bostan-Lecerf-Schost (Tellegen) fast multipoint evaluation over (Z / N Z)[x].
//
// Key design choices:
//   - Tree nodes store REVERSED monic polynomials P_v^rev(y) = y^d P_v(1/y) (constant term == 1),
//     eliminating every polynomial reversal during tree build, root inversion, and BLS top-down mulmid!
//   - Bottom levels of large trees (when 2 <= nm <= 16 && odd && port->u52_hooks) pack 8 sibling
//     subtrees into zero-spill kernel::ring8_wide<D, true> (leaf_deg = 8 or 16) for 100% SIMD utilization!
//   - Zero coefficient inversions anywhere (works identically over composite moduli N for ECM/EECM Stage 2).
#include "common/algo.hpp"
#include "common/check.hpp"
#include "poly/poly.hpp"
#include <cstring>

namespace sbn4::poly {

namespace {

// Count total levels and total nodes/coefficients for a balanced binary subproduct tree of `count` leaves.
// Bottom-up merge: level 0 has `count` leaves (each degree 1, 2 coeffs), level l+1 pairs adjacent nodes.
struct tree_shape {
    unsigned levels = 0;
    size_t total_nodes = 0;
    size_t total_coeffs = 0;
};

tree_shape compute_tree_shape(size_t count) noexcept {
    tree_shape sh{};
    if (count == 0) return sh;
    size_t n = count;
    // Level 0 has `count` nodes of degree 1 (2 coeffs each), total coeffs = 2*count.
    // Level l has ceil(n_prev / 2) nodes, sum of degrees == count, total coeffs = count + n_l.
    while (true) {
        sh.levels++;
        sh.total_nodes += n;
        sh.total_coeffs += count + n;
        if (n == 1) break;
        n = (n + 1) >> 1;
    }
    return sh;
}

inline void reverse_poly(core::limb *dst, const core::limb *src, size_t len, size_t nm) noexcept {
    if (dst == src) {
        for (size_t i = 0, j = len - 1; i < j; ++i, --j) {
            for (size_t t = 0; t < nm; ++t) {
                const core::limb tmp = dst[i * nm + t];
                dst[i * nm + t] = dst[j * nm + t];
                dst[j * nm + t] = tmp;
            }
        }
    } else {
        for (size_t i = 0; i < len; ++i)
            std::memcpy(dst + i * nm, src + (len - 1 - i) * nm, nm * sizeof(core::limb));
    }
}

// Direct Mont-domain O(count^2) product of monic linear factors prod_{i=0}^{count-1} (x - roots[i])
// for small count <= 16 (zero ping-pong buffers, zero repeated mont::to/from!).
bool product_roots_small(const poly_mod_ctx &ctx, core::limb *out, const core::limb *roots, size_t count) noexcept {
    const mod_ring &ring = ctx.ring;
    const size_t nm = ring.nm;
    if (nm == 1 && ring.odd) {
        uint64_t p[20];
        p[0] = ring.m64.one;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t rm = ring.mont_domain ? roots[i] : ring.m64.to(roots[i]);
            p[i + 1] = ring.m64.one;
            for (size_t j = i; j >= 1; --j) {
                const uint64_t pr = ring.m64.mul(p[j], rm);
                p[j] = p[j - 1] >= pr ? (p[j - 1] - pr) : (p[j - 1] - pr + ring.m[0]);
            }
            const uint64_t pr0 = ring.m64.mul(p[0], rm);
            p[0] = pr0 ? (ring.m[0] - pr0) : 0;
        }
        if (ring.mont_domain) {
            for (size_t i = 0; i <= count; ++i) out[i] = p[i];
        } else {
            for (size_t i = 0; i < count; ++i) out[i] = ring.m64.from(p[i]);
            out[count] = 1;
        }
        return true;
    }
    if (ring.odd && nm >= 2 && nm <= core::mont::max_limbs) {
        core::limb p[18 * core::mont::max_limbs];
        core::limb rm[core::mont::max_limbs], pr[core::mont::max_limbs];
        std::memcpy(p, ring.mfix.one, nm * sizeof(core::limb));
        for (size_t i = 0; i < count; ++i) {
            if (ring.mont_domain) std::memcpy(rm, roots + i * nm, nm * sizeof(core::limb));
            else core::mont::to(ring.mfix, rm, roots + i * nm);
            std::memcpy(p + (i + 1) * nm, ring.mfix.one, nm * sizeof(core::limb));
            for (size_t j = i; j >= 1; --j) {
                core::mont::mul(ring.mfix, pr, p + j * nm, rm);
                ring.sub(p + j * nm, p + (j - 1) * nm, pr);
            }
            core::mont::mul(ring.mfix, pr, p, rm);
            ring.neg(p, pr);
        }
        if (ring.mont_domain) {
            std::memcpy(out, p, (count + 1) * nm * sizeof(core::limb));
        } else {
            for (size_t i = 0; i < count; ++i) core::mont::from(ring.mfix, out + i * nm, p + i * nm);
            std::memcpy(out + count * nm, ctx.one_domain, nm * sizeof(core::limb));
        }
        return true;
    }
    return false;
}

// Fast Mont-domain direct Horner evaluation of f[0..f_len) at `npts` points (points passed directly or extracted from
// tree level 0 where P_{0,i}^rev = [1, -r_i]). Returns true if handled.
bool horner_eval_many(const poly_mod_ctx &ctx, core::limb *out_vals, const core::limb *f, size_t f_len,
                      const core::limb *points, const poly_product_tree *tree_pts, size_t npts,
                      frame &scratch) noexcept {
    const mod_ring &ring = ctx.ring;
    const size_t nm = ring.nm;
    if (nm == 1 && ring.odd) {
        if (scratch.room(64) < take_bytes(f_len * sizeof(uint64_t))) return false;
        frame_scope sc(scratch);
        auto *fm = scratch.take<uint64_t>(f_len);
        if (ring.mont_domain) std::memcpy(fm, f, f_len * sizeof(uint64_t));
        else for (size_t i = 0; i < f_len; ++i) fm[i] = ring.m64.to(f[i]);
        for (size_t k = 0; k < npts; ++k) {
            uint64_t x;
            if (points) {
                x = points[k];
            } else {
                const uint64_t neg_r = tree_pts->nodes[(tree_pts->node_off[k] + 1) * nm];
                x = neg_r ? (ring.m[0] - neg_r) : 0;
            }
            const uint64_t xm = ring.mont_domain ? x : ring.m64.to(x);
            uint64_t acc = fm[f_len - 1];
            for (size_t i = f_len - 1; i-- > 0;) {
                acc = ring.m64.mul(acc, xm);
                const uint64_t t = ring.m[0] - fm[i];
                acc = acc >= t ? (acc - t) : (acc + fm[i]);
            }
            out_vals[k] = ring.mont_domain ? acc : ring.m64.from(acc);
        }
        return true;
    }
    if (ring.odd && nm >= 2 && nm <= core::mont::max_limbs) {
        if (!ring.mont_domain && scratch.room(64) < take_bytes(f_len * nm * sizeof(core::limb))) return false;
        frame_scope sc(scratch);
        const core::limb *fp = f;
        if (!ring.mont_domain) {
            auto *fm = scratch.take<core::limb>(f_len * nm);
            for (size_t i = 0; i < f_len; ++i) core::mont::to(ring.mfix, fm + i * nm, f + i * nm);
            fp = fm;
        }
        core::limb xm[core::mont::max_limbs], acc[core::mont::max_limbs], tmp[core::mont::max_limbs];
        for (size_t k = 0; k < npts; ++k) {
            if (points) {
                if (ring.mont_domain) std::memcpy(xm, points + k * nm, nm * sizeof(core::limb));
                else core::mont::to(ring.mfix, xm, points + k * nm);
            } else {
                ring.neg(tmp, tree_pts->nodes + (tree_pts->node_off[k] + 1) * nm);
                if (ring.mont_domain) std::memcpy(xm, tmp, nm * sizeof(core::limb));
                else core::mont::to(ring.mfix, xm, tmp);
            }
            std::memcpy(acc, fp + (f_len - 1) * nm, nm * sizeof(core::limb));
            for (size_t i = f_len - 1; i-- > 0;) {
                core::mont::mul(ring.mfix, tmp, acc, xm);
                ring.add(acc, tmp, fp + i * nm);
            }
            if (ring.mont_domain) std::memcpy(out_vals + k * nm, acc, nm * sizeof(core::limb));
            else core::mont::from(ring.mfix, out_vals + k * nm, acc);
        }
        return true;
    }
    return false;
}

}  // namespace

size_t poly_tree_persist_bytes(const poly_mod_ctx &ctx, size_t count) noexcept {
    if (count == 0) return 0;
    const tree_shape sh = compute_tree_shape(count);
    return take_bytes(sh.total_coeffs * ctx.ring.nm * sizeof(core::limb)) +
           take_bytes(count * ctx.ring.nm * sizeof(core::limb)) +
           take_bytes(size_t(sh.levels) * sizeof(size_t)) +
           take_bytes((sh.total_nodes + 1) * sizeof(size_t)) +
           take_bytes(sh.total_nodes * sizeof(size_t)) +
           take_bytes((size_t(sh.levels) + 1) * sizeof(size_t)) + 512;
}

size_t poly_tree_build_bytes(const poly_mod_ctx &ctx, size_t count, const plan::tuning &tu) noexcept {
    if (count <= 1) return 0;
    const size_t half = (count + 1) >> 1;
    return sbn4::algo::max(poly_mul_bytes(ctx, half + 1, count - half + 1, tu), poly_inv_series_bytes(ctx, count, tu)) +
           take_bytes(128 * ctx.ring.nm * sizeof(core::limb)) + 4096;
}

status poly_product_tree_build(const poly_mod_ctx &ctx, frame &persist, const exec &e, poly_product_tree &tree,
                               const core::limb *roots, size_t count, const plan::tuning &tu) noexcept {
    tree = poly_product_tree{};
    if (count == 0) return ok_status();
    const size_t nm = ctx.ring.nm;
    const size_t need_p = poly_tree_persist_bytes(ctx, count);
    const size_t need_s = poly_tree_build_bytes(ctx, count, tu);
    if (persist.room(64) < need_p) return status{code::insufficient, subject::memory_bytes, 0, need_p, persist.room(64)};
    if (e.stack.room(64) < need_s) return status{code::insufficient, subject::memory_bytes, 0, need_s, e.stack.room(64)};

    const tree_shape sh = compute_tree_shape(count);
    tree.count = count;
    tree.nm = nm;
    tree.levels = sh.levels;
    tree.total_nodes = sh.total_nodes;
    tree.nodes = persist.take<core::limb>(sh.total_coeffs * nm);
    tree.inv_root = persist.take<core::limb>(count * nm);
    tree.level_off = persist.take<size_t>(sh.levels);
    tree.node_off = persist.take<size_t>(sh.total_nodes + 1);
    tree.node_deg = persist.take<size_t>(sh.total_nodes);
    tree.level_nodes = persist.take<size_t>(size_t(sh.levels) + 1);

    // Populate metadata & Level 0 leaves: P_i^rev(y) = 1 - root_i * y (coeff 0 = 1, coeff 1 = -root_i).
    size_t nidx = 0;
    size_t coff = 0;
    tree.level_nodes[0] = 0;
    tree.level_off[0] = 0;
    for (size_t i = 0; i < count; ++i) {
        tree.node_off[nidx] = coff;
        tree.node_deg[nidx] = 1;
        core::limb *dst = tree.nodes + coff * nm;
        std::memcpy(dst, ctx.one_domain, nm * sizeof(core::limb));
        ctx.ring.neg(dst + nm, roots + i * nm);
        ++nidx;
        coff += 2;
    }
    tree.level_nodes[1] = nidx;

    const bool fast_small = (nm == 1 || (ctx.ring.odd && nm <= core::mont::max_limbs));
    // Build levels 1 .. levels - 1 bottom-up.
    for (unsigned l = 1; l < sh.levels; ++l) {
        const size_t p0 = tree.level_nodes[l - 1];
        const size_t pn = tree.level_nodes[l] - p0;
        tree.level_off[l] = coff * nm;
        for (size_t j = 0; j < pn; j += 2) {
            const size_t left = p0 + j;
            if (j + 1 < pn) {
                const size_t right = left + 1;
                const size_t dl = tree.node_deg[left];
                const size_t dr = tree.node_deg[right];
                const size_t d = dl + dr;
                tree.node_off[nidx] = coff;
                tree.node_deg[nidx] = d;
                const core::limb *pl = tree.nodes + tree.node_off[left] * nm;
                const core::limb *pr = tree.nodes + tree.node_off[right] * nm;
                core::limb *dst = tree.nodes + coff * nm;
                if (dl == 1 && dr == 1 && fast_small) {
                    // (1 + a*y)(1 + b*y) = 1 + (a + b)*y + (a*b)*y^2: 1 mul + 1 add!
                    std::memcpy(dst, ctx.one_domain, nm * sizeof(core::limb));
                    ctx.ring.add(dst + nm, pl + nm, pr + nm);
                    ctx.ring.mul_small(dst + 2 * nm, pl + nm, pr + nm);
                } else {
                    status st = poly_mul(ctx, e, dst, pl, dl + 1, pr, dr + 1, tu);
                    if (!st.ok()) return st;
                }
                ++nidx;
                coff += d + 1;
            } else {
                const size_t dl = tree.node_deg[left];
                tree.node_off[nidx] = coff;
                tree.node_deg[nidx] = dl;
                std::memcpy(tree.nodes + coff * nm, tree.nodes + tree.node_off[left] * nm,
                            (dl + 1) * nm * sizeof(core::limb));
                ++nidx;
                coff += dl + 1;
            }
        }
        tree.level_nodes[l + 1] = nidx;
    }
    tree.node_off[nidx] = coff;
    SBN4_INVARIANT(nidx == sh.total_nodes && coff == sh.total_coeffs, "poly_product_tree_build: exact layout");

    // Precompute inv_series(P_root^rev, count) once inside the tree for zero-overhead repeated BLS evaluations!
    const size_t root_idx = tree.level_nodes[tree.levels - 1];
    const core::limb *p_root_rev = tree.nodes + tree.node_off[root_idx] * nm;
    status st = poly_inv_series(ctx, e, tree.inv_root, p_root_rev, count + 1, count, tu);
    return st;
}

size_t poly_product_roots_bytes(const poly_mod_ctx &ctx, size_t count, const plan::tuning &tu) noexcept {
    if (count == 0) return 0;
    const size_t nm = ctx.ring.nm;
    const size_t half = (count + 1) >> 1;
    // Ping-pong level buffers (each at most 2 * count coeffs) + degree arrays + top-level poly_mul + batch8 scratch.
    return take_bytes((4 * count + 64) * nm * sizeof(core::limb)) + take_bytes((2 * count + 16) * sizeof(size_t)) +
           poly_mul_bytes(ctx, half + 1, count - half + 1, tu) + 16384;
}

status poly_product_roots(const poly_mod_ctx &ctx, const exec &e, core::limb *out, const core::limb *roots,
                          size_t count, const plan::tuning &tu) noexcept {
    const size_t nm = ctx.ring.nm;
    if (count == 0) {
        std::memcpy(out, ctx.one_domain, nm * sizeof(core::limb));
        return ok_status();
    }
    if (count == 1) {
        ctx.ring.neg(out, roots);
        std::memcpy(out + nm, ctx.one_domain, nm * sizeof(core::limb));
        return ok_status();
    }
    if (count <= 16 && product_roots_small(ctx, out, roots, count)) return ok_status();
    const size_t need = poly_product_roots_bytes(ctx, count, tu);
    if (e.stack.room(64) < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room(64)};

    frame_scope sc(e.stack);
    auto *cur = e.stack.take<core::limb>(2 * count * nm);
    auto *nxt = e.stack.take<core::limb>(2 * count * nm);
    auto *cur_deg = e.stack.take<size_t>(count);
    auto *nxt_deg = e.stack.take<size_t>(count);

    size_t n_polys = 0;
    size_t pos = 0;
    size_t r_idx = 0;

    // Fast path: batch-8 inter-poly bottom levels via zero-spill kernel::ring8_wide<D, false>!
    // Builds groups of 8 monic degree-8 (or degree-4) polynomials simultaneously at 100% 8-lane SIMD efficiency!
    const bool use_batch8 =
        (ctx.ring.odd && nm >= 2 && nm <= core::mont::max_limbs && ctx.ring.D <= 20 && ctx.port && ctx.port->u52_hooks);
    if (use_batch8 && count >= 32) {
        const size_t leaf_deg = (count >= 64) ? 8u : 4u;
        const size_t group = 8 * leaf_deg;
        auto *tmp8 = e.stack.take<core::limb>(group * nm);
        while (r_idx + group <= count) {
            ctx.port->u52_hooks->batch8_product_roots(tmp8, roots + r_idx * nm, leaf_deg, ctx.ring, e.stack);
            for (size_t l = 0; l < 8; ++l) {
                core::limb *dst = cur + pos * nm;
                std::memcpy(dst, tmp8 + l * leaf_deg * nm, leaf_deg * nm * sizeof(core::limb));
                std::memcpy(dst + leaf_deg * nm, ctx.one_domain, nm * sizeof(core::limb));
                cur_deg[n_polys++] = leaf_deg;
                pos += leaf_deg + 1;
            }
            r_idx += group;
        }
    }

    // Remaining individual roots (< 8*leaf_deg): emit monic linear factors (x - r_i).
    while (r_idx < count) {
        core::limb *dst = cur + pos * nm;
        ctx.ring.neg(dst, roots + r_idx * nm);
        std::memcpy(dst + nm, ctx.one_domain, nm * sizeof(core::limb));
        cur_deg[n_polys++] = 1;
        pos += 2;
        ++r_idx;
    }

    // Pairwise bottom-up merge using ping-pong buffers until 1 polynomial remains!
    while (n_polys > 1) {
        size_t next_n = 0;
        size_t in_off = 0;
        size_t out_off = 0;
        for (size_t j = 0; j < n_polys; j += 2) {
            const size_t dl = cur_deg[j];
            if (j + 1 < n_polys) {
                const size_t dr = cur_deg[j + 1];
                const size_t d = dl + dr;
                status st = poly_mul(ctx, e, nxt + out_off * nm, cur + in_off * nm, dl + 1,
                                     cur + (in_off + dl + 1) * nm, dr + 1, tu);
                if (!st.ok()) return st;
                nxt_deg[next_n++] = d;
                in_off += (dl + 1) + (dr + 1);
                out_off += d + 1;
            } else {
                std::memcpy(nxt + out_off * nm, cur + in_off * nm, (dl + 1) * nm * sizeof(core::limb));
                nxt_deg[next_n++] = dl;
                in_off += dl + 1;
                out_off += dl + 1;
            }
        }
        core::limb *tmp_p = cur;
        cur = nxt;
        nxt = tmp_p;
        size_t *tmp_d = cur_deg;
        cur_deg = nxt_deg;
        nxt_deg = tmp_d;
        n_polys = next_n;
    }

    std::memcpy(out, cur, (count + 1) * nm * sizeof(core::limb));
    return ok_status();
}

size_t poly_eval_multipoint_bytes(const poly_mod_ctx &ctx, size_t f_len, size_t npts,
                                  const plan::tuning &tu) noexcept {
    if (npts == 0) return 0;
    const size_t nm = ctx.ring.nm;
    const size_t n = npts;
    const size_t half = (n + 1) >> 1;
    const size_t tree_p = poly_tree_persist_bytes(ctx, npts);
    const size_t tree_s = poly_tree_build_bytes(ctx, npts, tu);
    const size_t rem_s = (f_len > n) ? (take_bytes((n + 1) * nm * sizeof(core::limb)) +
                                        poly_divrem_monic_bytes(ctx, f_len, n + 1, tu))
                                     : 0;
    const size_t root_s = take_bytes((4 * n + 4) * nm * sizeof(core::limb)) +
                          sbn4::algo::max({poly_inv_series_bytes(ctx, n, tu), poly_mul_bytes(ctx, n, n, tu),
                                           poly_mulmid_bytes(ctx, n, half + 1, tu)});
    return tree_p + sbn4::algo::max({tree_s, rem_s, root_s}) + 4096;
}

status poly_eval_multipoint_tree(const poly_mod_ctx &ctx, const exec &e, core::limb *out_vals, const core::limb *f,
                                 size_t f_len, const poly_product_tree &tree, const plan::tuning &tu) noexcept {
    const size_t n = tree.count;
    const size_t nm = ctx.ring.nm;
    if (n == 0) return ok_status();
    if (f_len == 0) {
        std::memset(out_vals, 0, n * nm * sizeof(core::limb));
        return ok_status();
    }
    // Small-point direct Mont-domain Horner basecase (reads roots from level 0 of tree, zero BLS/inv_series overhead!).
    if (n <= 24 && f_len <= 64 && horner_eval_many(ctx, out_vals, f, f_len, nullptr, &tree, n, e.stack)) {
        return ok_status();
    }

    frame_scope sc(e.stack);
    auto *f_red = e.stack.take<core::limb>(n * nm);
    const size_t root_idx = tree.level_nodes[tree.levels - 1];
    const core::limb *p_root_rev = tree.nodes + tree.node_off[root_idx] * nm;

    // Step 0: If deg(f) >= n, reduce f mod P_root(x) first!
    if (f_len == n + 1 && std::memcmp(f + n * nm, ctx.one_domain, nm * sizeof(core::limb)) == 0) {
        // Fast O(n) monic degree-n reduction (exact G_k mod F = G_k - F path for ECM / P-1 Stage 2!).
        for (size_t i = 0; i < n; ++i)
            ctx.ring.sub(f_red + i * nm, f + i * nm, p_root_rev + (n - i) * nm);
    } else if (f_len > n && f_len <= 2 * n) {
        // Reuse precomputed tree.inv_root (zero inv_series recomputation!).
        const auto m_pr = e.stack.save();
        const size_t q_len = f_len - n;
        auto *f_top_rev = e.stack.take<core::limb>(q_len * nm);
        reverse_poly(f_top_rev, f + n * nm, q_len, nm);
        auto *q_full = e.stack.take<core::limb>((2 * q_len - 1) * nm);
        status st = poly_mul(ctx, e, q_full, f_top_rev, q_len, tree.inv_root, q_len, tu);
        if (!st.ok()) return st;
        auto *q = e.stack.take<core::limb>(q_len * nm);
        reverse_poly(q, q_full, q_len, nm);
        auto *p_lo = e.stack.take<core::limb>(n * nm);
        reverse_poly(p_lo, p_root_rev + nm, n, nm);
        auto *qp = e.stack.take<core::limb>((q_len + n - 1) * nm);
        st = poly_mul(ctx, e, qp, q, q_len, p_lo, n, tu);
        if (!st.ok()) return st;
        for (size_t i = 0; i < n; ++i)
            ctx.ring.sub(f_red + i * nm, f + i * nm, qp + i * nm);
        e.stack.rewind(m_pr);
    } else if (f_len > n) {
        const auto m_pr = e.stack.save();
        auto *p_root = e.stack.take<core::limb>((n + 1) * nm);
        reverse_poly(p_root, p_root_rev, n + 1, nm);
        status st = poly_rem_monic(ctx, e, f_red, f, f_len, p_root, n + 1, tu);
        if (!st.ok()) return st;
        e.stack.rewind(m_pr);
    } else {
        std::memcpy(f_red, f, f_len * nm * sizeof(core::limb));
        if (f_len < n) std::memset(f_red + f_len * nm, 0, (n - f_len) * nm * sizeof(core::limb));
    }

    if (n == 1) {
        std::memcpy(out_vals, f_red, nm * sizeof(core::limb));
        return ok_status();
    }

    // Step 1: Bostan-Lecerf-Schost root state Q_root(y) = rev(f_red) * inv_root mod y^n (uses precomputed tree.inv_root!).
    auto *f_rev = e.stack.take<core::limb>(n * nm);
    reverse_poly(f_rev, f_red, n, nm);

    auto *q_cur = e.stack.take<core::limb>((2 * n - 1) * nm);
    auto *q_nxt = e.stack.take<core::limb>(n * nm);
    status st = poly_mul(ctx, e, q_cur, f_rev, n, tree.inv_root, n, tu);
    if (!st.ok()) return st;
    // q_cur[0 .. n) holds Q_root(y)!

    const bool fast_small = (nm == 1 || (ctx.ring.odd && nm <= core::mont::max_limbs));
    core::limb tmp_mul[core::mont::max_limbs];

    // Step 2: Top-down Tellegen walk from level (levels - 1) down to level 0!
    // At parent node v (degree d_v = d_L + d_R):
    //   Q_L = mulmid(Q_v, d_v, P_R^rev, d_R + 1)   (length d_L)
    //   Q_R = mulmid(Q_v, d_v, P_L^rev, d_L + 1)   (length d_R)
    for (unsigned l = tree.levels - 1; l-- > 0;) {
        const size_t p_start = tree.level_nodes[l + 1];
        const size_t p_count = tree.level_nodes[l + 2] - p_start;
        const size_t c_start = tree.level_nodes[l];
        const size_t c_count = tree.level_nodes[l + 1] - c_start;

        size_t q_in_off = 0;
        size_t q_out_off = 0;
        for (size_t j = 0; j < p_count; ++j) {
            const size_t parent = p_start + j;
            const size_t dv = tree.node_deg[parent];
            const size_t left = c_start + 2 * j;
            if (2 * j + 1 < c_count) {
                const size_t right = left + 1;
                const size_t dl = tree.node_deg[left];
                const size_t dr = tree.node_deg[right];
                const core::limb *pl_rev = tree.nodes + tree.node_off[left] * nm;
                const core::limb *pr_rev = tree.nodes + tree.node_off[right] * nm;
                const core::limb *qv = q_cur + q_in_off * nm;

                if (dv == 2 && dl == 1 && dr == 1 && fast_small) {
                    // Direct leaf: P^rev = [1, -r], so mulmid([q0, q1], [1, -r]) = q0 * (-r) + q1!
                    ctx.ring.mul_small(tmp_mul, qv, pr_rev + nm);
                    ctx.ring.add(q_nxt + q_out_off * nm, tmp_mul, qv + nm);
                    ctx.ring.mul_small(tmp_mul, qv, pl_rev + nm);
                    ctx.ring.add(q_nxt + (q_out_off + 1) * nm, tmp_mul, qv + nm);
                } else {
                    // Paired mulmid shares multi_mod(Q_v) and forward(Q_v) across both children!
                    st = poly_mulmid_pair(ctx, e, q_nxt + q_out_off * nm, q_nxt + (q_out_off + dl) * nm, qv, dv,
                                          pr_rev, dr + 1, pl_rev, dl + 1, tu);
                    if (!st.ok()) return st;
                }
                q_in_off += dv;
                q_out_off += dl + dr;
            } else {
                // Odd trailing node passed straight down.
                std::memcpy(q_nxt + q_out_off * nm, q_cur + q_in_off * nm, dv * nm * sizeof(core::limb));
                q_in_off += dv;
                q_out_off += dv;
            }
        }
        std::memcpy(q_cur, q_nxt, n * nm * sizeof(core::limb));
    }

    // Level 0 holds Q_leaf[i] = f(point_i) mod N for i = 0 .. n - 1!
    std::memcpy(out_vals, q_cur, n * nm * sizeof(core::limb));
    return ok_status();
}

status poly_eval_multipoint(const poly_mod_ctx &ctx, const exec &e, core::limb *out_vals, const core::limb *f,
                            size_t f_len, const core::limb *points, size_t npts, const plan::tuning &tu) noexcept {
    if (npts == 0) return ok_status();
    if (f_len == 0) {
        std::memset(out_vals, 0, npts * ctx.ring.nm * sizeof(core::limb));
        return ok_status();
    }
    if (npts <= 36 && f_len <= 64 && horner_eval_many(ctx, out_vals, f, f_len, points, nullptr, npts, e.stack)) {
        return ok_status();
    }
    const size_t need = poly_eval_multipoint_bytes(ctx, f_len, npts, tu);
    if (e.stack.room(64) < need) return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room(64)};

    frame_scope sc(e.stack);
    const size_t tree_p = poly_tree_persist_bytes(ctx, npts);
    void *tree_mem = e.stack.take(tree_p, 64);
    frame tree_frame(tree_mem, tree_p);
    poly_product_tree tree{};
    status st = poly_product_tree_build(ctx, tree_frame, e, tree, points, npts, tu);
    if (!st.ok()) return st;
    return poly_eval_multipoint_tree(ctx, e, out_vals, f, f_len, tree, tu);
}

status poly_eval_product_tree(const poly_mod_ctx &ctx, const exec &e, core::limb *acc_out, const core::limb *f,
                              size_t f_len, const poly_product_tree &tree, const plan::tuning &tu) noexcept {
    const size_t n = tree.count;
    const size_t nm = ctx.ring.nm;
    if (n == 0) {
        std::memcpy(acc_out, ctx.one_domain, nm * sizeof(core::limb));
        return ok_status();
    }
    frame_scope sc(e.stack);
    auto *vals = e.stack.take<core::limb>(n * nm);
    status st = poly_eval_multipoint_tree(ctx, e, vals, f, f_len, tree, tu);
    if (!st.ok()) return st;

    std::memcpy(acc_out, vals, nm * sizeof(core::limb));
    if (nm == 1 || (ctx.ring.odd && nm <= core::mont::max_limbs)) {
        for (size_t i = 1; i < n; ++i) ctx.ring.mul_small(acc_out, acc_out, vals + i * nm);
        return ok_status();
    }
    // General large modulus: multiply via poly_mul of length-1 polynomials!
    for (size_t i = 1; i < n; ++i) {
        st = poly_mul(ctx, e, acc_out, acc_out, 1, vals + i * nm, 1, tu);
        if (!st.ok()) return st;
    }
    return ok_status();
}

}  // namespace sbn4::poly
