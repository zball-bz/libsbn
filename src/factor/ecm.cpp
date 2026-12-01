// SPDX-License-Identifier: LGPL-3.0-or-later
// Top-level General EECM/ECM orchestrator (ecm_bytes, ecm_run):
//   - Compiles shared Stage 1 w-NAF schedule & Stage 2 wheel once on the caller.
//   - Dispatches independent 8-curve AVX-512 IFMA batches (bits <= 1038) or single arbitrary-precision scalar curves
//     (> 1038 bits) across sbn4::team workers with disjoint frame slices and atomic early-stop.
// Zero heap allocation, zero TLS; all buffers live in caller-provided frames.
#include "factor/ecm.hpp"
#include "factor/ecm_internal.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/gcd.hpp"
#include "plan/mod.hpp"
#include "poly/poly.hpp"
#include <atomic>
#include <cstring>

namespace sbn4::factor {

namespace {

inline size_t align_up64(size_t n) noexcept { return (n + 63u) & ~size_t(63u); }

inline size_t strip_limbs(const core::limb *a, size_t n) noexcept {
    while (n && a[n - 1] == 0) --n;
    return n;
}

inline uint64_t resolve_B2(const ecm_params &p) noexcept {
    if (p.stage2 == stage2_policy::none) return 0;
    uint64_t B2 = p.B2;
    if (B2 == 0) B2 = (p.B1 <= UINT64_MAX / 100u) ? (p.B1 * 100u) : UINT64_MAX;
    return (B2 > p.B1) ? B2 : 0;
}

status ecm_worker_scratch_bytes(size_t nm, size_t bits, uint64_t B1, uint64_t B2, uint8_t w,
                                const detail::stage2_wheel_spec &ws, bool use_avx512_8, size_t &out_bytes,
                                const plan::tuning &tu) noexcept {
    out_bytes = 0;
    const size_t limb_bytes = nm * sizeof(core::limb);
    const size_t nodd = size_t(1) << (w - 2);

    // Base headroom for invmod / batch_inv_one / gcd_one inside curve generation and Stage 1/2 checks.
    size_t base_op = 65536u + 64u * limb_bytes;
    if (nm > 16) base_op += nm * 64u * sizeof(core::limb);

    size_t work = 0;
    if (use_avx512_8) {
        const size_t D = sbn4::algo::max(size_t(2), (bits + 2 + 51) / 52);
        const size_t val_bytes = D * 64u;   // sizeof(ring8_wide<D, true>::value)

        // Batch I/O buffers: d, x1, y1, mont_u, mont_w, mont_a24 (6 * 8 * nm limbs).
        const size_t io_bufs = align_up64(6u * 8u * limb_bytes + 512u);

        // Curve generation scratch (8 curves on auxiliary elliptic curve + batch_inv).
        const size_t gen_bytes = align_up64(48u * 8u * limb_bytes + base_op);

        // Stage 1 w-NAF tables + vertical batch_inv prefix products.
        const size_t s1_bytes = align_up64((nodd * 11u + 8u) * val_bytes + 24u * limb_bytes + base_op);

        // Stage 2A (8-lane SIMD BSGS) or Stage 2B (src/poly/ multipoint eval).
        size_t s2_bytes = 0;
        if (B2 > B1) {
            if (!ws.use_poly) {
                constexpr size_t G_BLK = 64;
                const size_t mask_words = (ws.d_F + 63u) / 64u;
                const uint64_t blk_span = (G_BLK + 1u) * ws.D;
                const uint64_t hi_s = (B2 < UINT64_MAX - 2u) ? (B2 + 1u) : B2;
                const uint64_t lo_s = (hi_s > blk_span) ? (hi_s - blk_span) : 1u;
                nt::prime_sieve_plan sp{};
                nt::prime_limits lim{};
                lim.threads = 1;
                status st = nt::prime_sieve_query(lo_s, hi_s, lim, sp);
                if (!st.ok()) return st;
                const size_t prime_cap = size_t(sbn4::algo::min(blk_span, blk_span / 2u + 256u));
                s2_bytes = align_up64((4u * ws.d_F + 4u * G_BLK + sbn4::algo::max(ws.d_F, G_BLK) + 16u) * val_bytes +
                                      size_t(ws.D / 2u) * sizeof(uint16_t) + G_BLK * mask_words * sizeof(uint64_t) +
                                      size_t(sp.frame_bytes) + prime_cap * sizeof(uint64_t) + base_op);
            } else {
                size_t poly_b = 0;
                status st = detail::stage2_poly_bytes(nm, ws.d_F, poly_b, tu);
                if (!st.ok()) return st;
                s2_bytes = align_up64(poly_b + (8u * ws.d_F + 32u) * limb_bytes + base_op);
            }
        }
        work = io_bufs + sbn4::algo::max(gen_bytes, sbn4::algo::max(s1_bytes, s2_bytes)) + 4096u;
    } else {
        // Arbitrary-precision scalar path (> 1038 bits).
        const size_t io_bufs = align_up64(6u * limb_bytes + 512u);
        const size_t gen_bytes = align_up64(48u * limb_bytes + base_op);
        const size_t s1_bytes = align_up64((nodd * 12u + 32u) * limb_bytes + base_op);
        size_t s2_bytes = 0;
        if (B2 > B1) {
            if (ws.use_poly) {
                size_t poly_b = 0;
                status st = detail::stage2_poly_bytes(nm, ws.d_F, poly_b, tu);
                if (!st.ok()) return st;
                s2_bytes = align_up64(poly_b + (8u * ws.d_F + 32u) * limb_bytes + base_op);
            } else {
                size_t ctx_p = 0, ctx_s = 0;
                status st = poly::poly_ctx_bytes(nm, 64, ctx_p, ctx_s);
                if (!st.ok()) return st;
                s2_bytes = align_up64(ctx_p + ctx_s + (6u * ws.d_F + 256u) * limb_bytes + base_op);
            }
        }
        work = io_bufs + sbn4::algo::max(gen_bytes, sbn4::algo::max(s1_bytes, s2_bytes)) + 4096u;
    }

    out_bytes = align_up64(work);
    return ok_status();
}

struct alignas(64) ecm_worker_slot {
    frame scratch{};
    core::limb *factor_buf = nullptr;
    size_t factor_limbs = 0;
    uint32_t curves_run = 0;
    uint8_t stage = 0;
    bool found = false;
    status st{};
};

struct ecm_team_ctx {
    const core::limb *n = nullptr;
    size_t nm = 0;
    size_t bits = 0;
    uint64_t B1 = 0;
    uint64_t B2 = 0;
    uint64_t seed = 1;
    uint32_t curves_total = 0;
    size_t nbatches = 0;
    bool use_avx512_8 = false;
    const detail::stage1_wnaf_schedule *sched = nullptr;
    detail::stage2_wheel_spec ws{};
    const uint32_t *babies = nullptr;
    const plan::tuning *tu = nullptr;
    std::atomic<size_t> next_batch{0};
    std::atomic<bool> stop_flag{false};
    ecm_worker_slot *slots = nullptr;
};

void ecm_worker_entry(void *p, unsigned rank, unsigned) noexcept {
    auto &ctx = *static_cast<ecm_team_ctx *>(p);
    ecm_worker_slot &slot = ctx.slots[rank];
    const exec we{slot.scratch, {}};
    const size_t nm = ctx.nm;

    while (!ctx.stop_flag.load(std::memory_order_relaxed)) {
        const size_t b = ctx.next_batch.fetch_add(1, std::memory_order_relaxed);
        if (b >= ctx.nbatches) break;

        frame_scope sc(slot.scratch);
        if (ctx.use_avx512_8) {
            const uint64_t batch_seed = ctx.seed + uint64_t(b) * 8u;
            auto *d_arr = slot.scratch.take<core::limb>(8 * nm);
            auto *x1_arr = slot.scratch.take<core::limb>(8 * nm);
            auto *y1_arr = slot.scratch.take<core::limb>(8 * nm);

            bool fnd = false;
            size_t fl = 0;
            status st = detail::ecm_gen_curves_t2x8(we, ctx.n, nm, batch_seed, 8, d_arr, x1_arr, y1_arr,
                                                    slot.factor_buf, fl, fnd, *ctx.tu);
            if (!st.ok()) {
                slot.st = st;
                ctx.stop_flag.store(true, std::memory_order_release);
                return;
            }
            if (fnd) {
                slot.found = true;
                slot.factor_limbs = fl;
                slot.stage = 1;
                slot.curves_run += 8;
                ctx.stop_flag.store(true, std::memory_order_release);
                return;
            }

            const bool has_s2 = (ctx.B2 > ctx.B1 && ctx.ws.d_F > 0 && ctx.ws.j_hi >= ctx.ws.j_lo);
            const bool run_bsgs = has_s2 && !ctx.ws.use_poly;
            const bool run_poly = has_s2 && ctx.ws.use_poly;

            core::limb *mont_u = run_poly ? slot.scratch.take<core::limb>(8 * nm) : nullptr;
            core::limb *mont_w = run_poly ? slot.scratch.take<core::limb>(8 * nm) : nullptr;
            core::limb *mont_a24 = run_poly ? slot.scratch.take<core::limb>(8 * nm) : nullptr;

            detail::ecm_batch8_io io{};
            io.n = ctx.n;
            io.nm = nm;
            io.bits = ctx.bits;
            io.d_arr = d_arr;
            io.x1_arr = x1_arr;
            io.y1_arr = y1_arr;
            io.sched = ctx.sched;
            io.run_bsgs = run_bsgs;
            io.need_mont_out = run_poly;
            io.B1 = ctx.B1;
            io.B2 = ctx.B2;
            io.D_wheel = ctx.ws.D;
            io.babies = ctx.babies;
            io.d_F = ctx.ws.d_F;
            io.j_lo = ctx.ws.j_lo;
            io.j_hi = ctx.ws.j_hi;
            io.stop_flag = &ctx.stop_flag;
            io.mont_u_arr = mont_u;
            io.mont_w_arr = mont_w;
            io.mont_a24_arr = mont_a24;
            io.factor_out = slot.factor_buf;

            st = detail::ecm_edwards8_batch_avx512(we, io, *ctx.tu);
            if (!st.ok()) {
                slot.st = st;
                ctx.stop_flag.store(true, std::memory_order_release);
                return;
            }
            if (io.found) {
                slot.found = true;
                slot.factor_limbs = io.factor_limbs;
                slot.stage = io.stage;
                slot.curves_run += 8;
                ctx.stop_flag.store(true, std::memory_order_release);
                return;
            }

            if (run_poly) {
                for (unsigned l = 0; l < 8; ++l) {
                    if (ctx.stop_flag.load(std::memory_order_relaxed)) break;
                    bool f2 = false;
                    size_t fl2 = 0;
                    st = detail::ecm_stage2_poly_one(we, ctx.n, nm, mont_u + size_t(l) * nm, mont_w + size_t(l) * nm,
                                                     mont_a24 + size_t(l) * nm, ctx.ws, ctx.babies, slot.factor_buf,
                                                     fl2, f2, *ctx.tu);
                    if (!st.ok()) {
                        slot.st = st;
                        ctx.stop_flag.store(true, std::memory_order_release);
                        return;
                    }
                    if (f2) {
                        slot.found = true;
                        slot.factor_limbs = fl2;
                        slot.stage = 2;
                        slot.curves_run += l + 1;
                        ctx.stop_flag.store(true, std::memory_order_release);
                        return;
                    }
                }
            }
            slot.curves_run += 8;
        } else {
            // Arbitrary-precision single curve (> 1038 bits).
            const uint64_t curve_seed = ctx.seed + uint64_t(b);
            auto *d_std = slot.scratch.take<core::limb>(nm);
            auto *x1_std = slot.scratch.take<core::limb>(nm);
            auto *y1_std = slot.scratch.take<core::limb>(nm);

            bool fnd = false;
            size_t fl = 0;
            status st = detail::ecm_gen_curves_t2x8(we, ctx.n, nm, curve_seed, 1, d_std, x1_std, y1_std,
                                                    slot.factor_buf, fl, fnd, *ctx.tu);
            if (!st.ok()) {
                slot.st = st;
                ctx.stop_flag.store(true, std::memory_order_release);
                return;
            }
            if (fnd) {
                slot.found = true;
                slot.factor_limbs = fl;
                slot.stage = 1;
                slot.curves_run += 1;
                ctx.stop_flag.store(true, std::memory_order_release);
                return;
            }

            uint8_t stg = 0;
            st = detail::ecm_scalar_one(we, ctx.n, nm, d_std, x1_std, y1_std, *ctx.sched, ctx.ws, ctx.babies, ctx.B1,
                                        ctx.B2, &ctx.stop_flag, slot.factor_buf, fl, fnd, stg, *ctx.tu);
            if (!st.ok()) {
                slot.st = st;
                ctx.stop_flag.store(true, std::memory_order_release);
                return;
            }
            slot.curves_run += 1;
            if (fnd) {
                slot.found = true;
                slot.factor_limbs = fl;
                slot.stage = stg;
                ctx.stop_flag.store(true, std::memory_order_release);
                return;
            }
        }
    }
}

}  // namespace

status ecm_bytes(size_t nm, const ecm_params &p, size_t &scratch_bytes, unsigned threads,
                 const plan::tuning &tu) noexcept {
    scratch_bytes = 0;
    if (nm == 0) return status{code::unsupported, subject::domain, 0, 0, 1};
    if (p.B1 < 2) return status{code::unsupported, subject::domain, 0, p.B1, 2};
    if (threads == 0) threads = 1;
    if (threads > team_max_width) threads = team_max_width;

    const uint64_t B2 = resolve_B2(p);
    const uint8_t w = detail::choose_wnaf_w(p.B1, p.wnaf_w);
    // Conservative bit count for nm limbs; note nm <= 16 (<= 1024b) always uses AVX-512 8-lane path, while nm == 17
    // could be <= 1038b OR > 1038b -> take max of both paths when nm == 17!
    const bool may_avx = (nm <= 17);
    const bool may_scalar = (nm >= 17);

    size_t sched_p = 0, sched_s = 0;
    detail::stage1_wnaf_bytes(p.B1, w, sched_p, sched_s);

    size_t worker_b = 0;
    size_t babies_bytes = 0;
    if (may_avx) {
        const size_t bits_avx = sbn4::algo::min(nm * 64u, size_t(1038));
        const detail::stage2_wheel_spec ws = detail::choose_stage2_wheel(p.B1, B2, nm, p.stage2, true);
        size_t wb = 0;
        status st = ecm_worker_scratch_bytes(nm, bits_avx, p.B1, B2, w, ws, true, wb, tu);
        if (!st.ok()) return st;
        worker_b = sbn4::algo::max(worker_b, wb);
        babies_bytes = sbn4::algo::max(babies_bytes, align_up64(ws.d_F * sizeof(uint32_t) + 64u));
    }
    if (may_scalar) {
        const detail::stage2_wheel_spec ws = detail::choose_stage2_wheel(p.B1, B2, nm, p.stage2, false);
        size_t wb = 0;
        status st = ecm_worker_scratch_bytes(nm, nm * 64u, p.B1, B2, w, ws, false, wb, tu);
        if (!st.ok()) return st;
        worker_b = sbn4::algo::max(worker_b, wb);
        babies_bytes = sbn4::algo::max(babies_bytes, align_up64(ws.d_F * sizeof(uint32_t) + 64u));
    }

    const size_t slot_bytes = align_up64(size_t(threads) * (sizeof(ecm_worker_slot) + align_up64(nm * sizeof(core::limb)) + 128u));
    const size_t shared_persist = align_up64(sched_p) + babies_bytes + slot_bytes + 4096u;
    const size_t peak_work = sbn4::algo::max(align_up64(sched_s), size_t(threads) * worker_b);
    scratch_bytes = align_up64(shared_persist + peak_work + 16384u);
    return ok_status();
}

status ecm_run(const exec &e, const core::limb *n, size_t nm, const ecm_params &p, core::limb *factor_out,
               factor_result &res, const plan::tuning &tu) noexcept {
    res = factor_result{};
    if (!n || !factor_out) return status{code::unsupported, subject::domain, 0, 0, 1};
    const size_t sn = strip_limbs(n, nm);
    if (sn == 0 || (sn == 1 && n[0] < 2)) return status{code::unsupported, subject::domain, 0, 0, 2};
    if (p.B1 < 2) return status{code::unsupported, subject::domain, 0, p.B1, 2};
    if (p.curves == 0) return ok_status();

    // Trivial prime 2 / even composite check (Montgomery rings require odd N >= 3).
    if (!(n[0] & 1u)) {
        if (sn == 1 && n[0] == 2) return ok_status();
        factor_out[0] = 2;
        res.found = true;
        res.factor_limbs = 1;
        res.stage = 1;
        return ok_status();
    }

    const size_t bits = (sn - 1u) * 64u + size_t(64 - __builtin_clzll(n[sn - 1]));
    const bool use_avx512_8 = (bits <= 1038u);
    const uint64_t B2 = resolve_B2(p);
    const uint8_t w = detail::choose_wnaf_w(p.B1, p.wnaf_w);
    const detail::stage2_wheel_spec ws = detail::choose_stage2_wheel(p.B1, B2, sn, p.stage2, use_avx512_8);

    const size_t nbatches = use_avx512_8 ? size_t((uint64_t(p.curves) + 7u) / 8u) : size_t(p.curves);
    const unsigned team_w = (e.team.t && e.team.width > 1) ? e.team.width : 1u;
    const unsigned nworkers = unsigned(sbn4::algo::min(size_t(team_w), nbatches));

    size_t sched_p = 0, sched_s = 0;
    detail::stage1_wnaf_bytes(p.B1, w, sched_p, sched_s);
    size_t worker_b = 0;
    status st = ecm_worker_scratch_bytes(sn, bits, p.B1, B2, w, ws, use_avx512_8, worker_b, tu);
    if (!st.ok()) return st;

    frame_scope sc(e.stack);

    // 1. Build shared Stage 1 w-NAF schedule once on caller.
    if (e.stack.room(64) < align_up64(sched_p) + align_up64(sched_s)) {
        return status{code::insufficient, subject::memory_bytes, 0, align_up64(sched_p) + align_up64(sched_s),
                      e.stack.room(64)};
    }
    void *sched_mem = e.stack.take(align_up64(sched_p), 64);
    frame sched_fr(sched_mem, align_up64(sched_p));
    detail::stage1_wnaf_schedule sched{};
    const exec ser_e{e.stack, {}};
    st = detail::stage1_wnaf_build(sched, sched_fr, ser_e, p.B1, w, 16384, tu);
    if (!st.ok()) return st;

    // 2. Populate Stage 2 coprime baby offsets S_D once.
    uint32_t *babies = nullptr;
    if (B2 > p.B1 && ws.d_F > 0) {
        babies = e.stack.take<uint32_t>(ws.d_F);
        detail::fill_wheel_babies(ws.D, babies, ws.d_F);
    }

    // 3. Carve per-worker slots + disjoint scratch frames.
    auto *slots = e.stack.take<ecm_worker_slot>(nworkers);
    for (unsigned r = 0; r < nworkers; ++r) {
        slots[r] = ecm_worker_slot{};
        slots[r].factor_buf = e.stack.take<core::limb>(sn);
    }

    const size_t avail = e.stack.room(64);
    const size_t need_workers = size_t(nworkers) * worker_b;
    if (avail < need_workers)
        return status{code::insufficient, subject::memory_bytes, 0, need_workers, avail};
    const size_t slice_bytes = (avail / nworkers) & ~size_t(63u);
    for (unsigned r = 0; r < nworkers; ++r) slots[r].scratch = e.stack.sub(slice_bytes);

    ecm_team_ctx tctx{};
    tctx.n = n;
    tctx.nm = sn;
    tctx.bits = bits;
    tctx.B1 = p.B1;
    tctx.B2 = B2;
    tctx.seed = (p.seed == 0) ? 1u : p.seed;
    tctx.curves_total = p.curves;
    tctx.nbatches = nbatches;
    tctx.use_avx512_8 = use_avx512_8;
    tctx.sched = &sched;
    tctx.ws = ws;
    tctx.babies = babies;
    tctx.tu = &tu;
    tctx.slots = slots;

    if (nworkers > 1 && e.team.t) {
        team_run(team_part(e.team, 0, nworkers), ecm_worker_entry, &tctx);
    } else {
        ecm_worker_entry(&tctx, 0, 1);
    }

    // 4. Collect results deterministically (lowest rank winning on tie).
    status first_err{};
    for (unsigned r = 0; r < nworkers; ++r) {
        res.curves_run += slots[r].curves_run;
        if (!slots[r].st.ok() && first_err.ok()) first_err = slots[r].st;
    }
    for (unsigned r = 0; r < nworkers; ++r) {
        if (slots[r].found) {
            std::memcpy(factor_out, slots[r].factor_buf, slots[r].factor_limbs * sizeof(core::limb));
            res.found = true;
            res.factor_limbs = slots[r].factor_limbs;
            res.stage = slots[r].stage;
            return ok_status();
        }
    }
    return first_err;
}

}  // namespace sbn4::factor
