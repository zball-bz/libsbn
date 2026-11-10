// SPDX-License-Identifier: LGPL-3.0-or-later
// exp and expm1 above the S tier (docs/design/functions.md 4.2, 7 step 3; docs/proofs/fp-exp.md sections 10-20; the
// public sbn4::fp::exp, expm1 in api/fp.hpp): the S kernel (core/fp/exp.cpp) to core::fp::exp_max_limbs (expm1: every
// argument to core::fp::expm1_s_every, 383; from 384 to exp_max_limbs the plan quotes dioph and its run takes the S kernel
// for the arguments in its tier, core::fp::expm1_s_tier), above it
//   dioph  (k + 3 <= core::fp::gen::plog_limbs): the reduction mod log 2 and the multi-prime reduction by the
//          relation table (logs of the primes 2 .. 41: owner 2026-11-04, "Prime-log tables to 4096"): exp(x) = 2^(q +
//          c_0) (P / Q) exp(t'), t' < 2^-100 or so; exp(t') by J bit-burst chunks (binary splitting of exp(u / B^s))
//          and the sinh series of the rest (rectangular splitting) with one square root;
//   burst  (above, to 2^22; no tables there): exp(x) = e^n exp(f), n = floor(|x|) (n <= 15 in the top chunk, else e's
//          series and powers), exp(f) by bit-burst chunks from f's top word (32-bit halves), the sinh series of the rest;
//          an expm1 plan above the prime logs runs dioph where exp on its grid is within them;
//   basis  (above the prime logs, within a basis the caller built: series/exp_basis.hpp) the reduction by the basis's
//          primes (Babai) and the chunks from the residual's depth
// every integer product on one product slot of (W + 4) x (W + 4) limbs (plan/slot.hpp), the square root and the
// division on their fp routes. Contract 05: the query is pure and quotes exactly; execution never fails.
#pragma once
#include "common/plan_shape.hpp"
#include "core/fp/kernel.hpp"
#include "plan/fp.hpp"

namespace sbn4::plan {

// lean: burst on its live buffers only, the chunks one after the other with the products on the team, to the end (no
// series): the budget ladder's step after burst (exp, not expm1)
enum class fp_exp_method : uint8_t { s_kernel = 0, dioph = 1, burst = 2, basis = 3, lean = 4 };

// ---- exp's basis (owner 2026-11-05: "增加基对象的接口吧。最好可以生成存放、使用任意n素数的基"; docs/proofs/fp-exp.md
// 21-23): the logs of the first n primes and the lattice levels of the reduction by them, built by
// series/exp_basis.hpp into one flat block the caller holds; any copy of its bytes (kept, or written out and read
// back) is the same basis. A call with a basis takes it where exp's limbs are above fp_exp_dioph_max() and within the
// basis's k: exp(x) = 2^(q + c_0) (P / Q) exp(t'), c by Babai's nearest plane over the levels (P Q within
// fp_exp_basis_wcap bits), exp(t') by bit-burst chunks from t''s depth and the sinh series.
inline constexpr unsigned fp_exp_basis_primes_max = 64;
inline constexpr int64_t fp_exp_basis_wcap = int64_t(1) << 20;   // P Q's bits at most (docs/proofs/fp-exp.md 22)
inline constexpr uint64_t fp_exp_basis_magic = 0x3142584550344e42ull;   // "BN4PEXB1"
inline constexpr uint32_t fp_exp_basis_version = 1;
inline constexpr int64_t fp_exp_basis_step = 8;   // the levels' sigma: 8, 16, 24, ...
struct fp_exp_basis_head {   // the block's first 128 bytes
    uint64_t magic;
    uint32_t version, n;     // the first n primes
    int64_t k;               // exp's limbs it serves at most
    int64_t L;               // the logs' fraction limbs (at least k + 5)
    uint32_t levels, reserved0;
    int64_t wmax;            // the weight (bits of P Q) the levels were built to reach
    uint64_t bytes;          // the block's size
    uint64_t check;          // fp_exp_basis_hash of the words after the head
    uint64_t reserved[8];
};
static_assert(sizeof(fp_exp_basis_head) == 128 && std::is_trivially_copyable_v<fp_exp_basis_head>);
// After the head, in 8-byte words: primes[n]; omega[n] (the lattice's weights: 8 for 2, round(16 log2 p) above);
// the logs: n rows of L + 1 limbs, row j within 2^-10 B^(L - k - 4) of log p_j B^L (its top limb the integer part);
// the levels, each fp_exp_basis_level_words(n) words: sigma (level i: fp_exp_basis_step (i + 1); 0: the build could
// not reduce it, the levels end there), U (n x n int32, row-major, padded to words: an LLL-reduced basis of
// coefficient vectors), Q (n x (n + 1) doubles: b*_i / |b*_i|^2 of the vectors (omega c, 2^sigma sum_j c_j log p_j)),
// vl (n doubles: U_i's last coordinate 2^sigma sum_j U_ij log p_j)
uint64_t fp_exp_basis_level_words(unsigned n) noexcept;
uint64_t fp_exp_basis_bytes(unsigned n, int64_t L, uint32_t levels) noexcept;
// The hash of a block's words after its head (bytes: the block's size, a multiple of 8)
uint64_t fp_exp_basis_hash(const void *data, uint64_t bytes) noexcept;
// A checked view of a block
struct fp_exp_basis {
    const fp_exp_basis_head *head = nullptr;
    const uint64_t *primes = nullptr;
    const int64_t *omega = nullptr;
    const fp::limb *logs = nullptr;    // row j at logs + j (L + 1)
    const uint64_t *levels = nullptr;  // level i at levels + i fp_exp_basis_level_words(n)
};
// The view of the block at data (8-byte aligned): ok; integrity if its head, size or hash does not hold (out untouched)
status fp_exp_basis_open(const void *data, uint64_t bytes, fp_exp_basis &out) noexcept;

struct fp_exp_plan {
    int64_t k;               // the result's limbs: fp::exp_need, resp. fp::expm1_need (0: zero)
    uint64_t frame_bytes;    // value-stack bytes execution takes: an exact upper bound
    int64_t bk;              // the basis's exp limbs the plan was quoted with (0: none; a run takes the basis where
                             // its exp limbs are within it)
    uint32_t threads;        // the widest team the products may use
    uint8_t method;          // fp_exp_method
    uint8_t m1;              // expm1
    uint8_t J;               // the bit-burst chunks before the series at the plan's W (dioph: a run at a smaller W
                             // takes that W's; burst: from f's top limb; basis: from depth 0)
    uint8_t nb;              // the basis's primes (0: none)
    uint8_t ntt_lean;        // lean: the L tier's linear products in prime groups of at most this many (mul_rule::
                             // ntt_lean; 0: every prime at once); the later steps of the ladder (2026-11-07)
    uint8_t tie_k;           // burst on a team: the chunks' plan's room step (0.85^tie_k of its unbounded frame, the
                             // least frame within 3 % of the fastest predicted; 0: unbounded; docs/design/fp-team-tree.md 3g)
    uint8_t reserved[6];
};
static_assert(sizeof(fp_exp_plan) == 40 && std::is_trivially_copyable_v<fp_exp_plan> &&
              std::has_unique_object_representations_v<fp_exp_plan>);
SBN4_PLAN_SHAPE(fp_exp_plan, plan_bytes_composite);

// The largest k of the dioph method (W + 1 working limbs and two more of x within the prime logs' limbs)
int64_t fp_exp_dioph_max() noexcept;
// The largest k a plan takes (unsupported above): exp's 2^30 (2026-11-08; beyond 2^22 limbs as burst or its lean
// steps, the basis and dioph below), expm1's where exp on its grid (4 k / 3 + 3 limbs) is within 2^22
int64_t fp_exp_kmax(bool m1) noexcept;
// The largest k of an exp basis (exp_basis_query): 2^22
int64_t fp_exp_basis_kmax() noexcept;

// The query (pure, no allocation): ok; insufficient (subject::memory_bytes, needed = the quote) below the limits'
// memory; unsupported (subject::size_limit) above the methods' range. k > 0. With a basis (an open view) the plan
// takes it where its exp limbs are within it (plan.bk, plan.nb).
status fp_exp_query(int64_t k, bool m1, const mul_limits &, fp_exp_plan &, const tuning &tu = default_tuning(),
                    const fp_exp_basis *basis = nullptr) noexcept;
// z (k limbs) = exp(x), resp. exp(x) - 1, within 2^leps for every leps with need(x, leps) = plan.k (the grid L2 =
// top(x) - k); e.stack plan.frame_bytes of room (rewound), e.team plan.threads ranks (none for 1); a plan with a basis
// (plan.bk) a basis of at least plan.bk limbs (of any n, not only the query's basis). Never fails.
fp::fxr fp_exp_execute(const fp_exp_plan &, const exec &e, fp::limb *z, const fp::fx &x,
                       const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;
// One call: the query in the frame's room and the team's width, then the run; fails only as the query does (z and out
// untouched).
status fp_exp_fresh(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps, bool m1,
                    const tuning &tu = default_tuning(), const fp_exp_basis *basis = nullptr) noexcept;

// The calls (api/fp.hpp's fp::exp, fp::expm1): the S kernel inline to fp_inline_max, the S kernel or the plan above
// (fp_exp_fresh). z: fp::exp_need(x, leps), resp. fp::expm1_need(x, leps) limbs, disjoint from x (a need past
// fp_exp_kmax is refused before z is touched, unsupported: no room and no disjointness then; e^x of x >= 2^64 needs
// about 2^60 limbs)
namespace fexp_detail {
// e^x (expm1: e^x - 1) beyond the format (owner 2026-11-07, as pow's 510): the top above fp::max_exponent where the
// need is within the limbs (past them the limbs' limit, 501 / 502, as before); refused before z or out is written
inline status beyond_format(const fp::fx &x, int64_t leps, bool m1) noexcept {
    const int64_t top = m1 ? fp::expm1_top(x) : fp::exp_top(x), k = m1 ? fp::expm1_need(x, leps) : fp::exp_need(x, leps);
    if (top <= fp::max_exponent || k > fp_exp_kmax(m1)) return ok_status();
    return status{code::unsupported, subject::size_limit, spec::limit_fp_exp_format.id, uint64_t(top), uint64_t(fp::max_exponent)};
}
}  // namespace fexp_detail
[[nodiscard]] inline status fp_exp_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp exp: input and leps");
    if (const status f = fexp_detail::beyond_format(x, leps, false); !f.ok()) return f;
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::exp_need(x, leps) <= fp_exp_kmax(false) ? fp::exp_need(x, leps) : 0, x), "fp exp: z disjoint from the input");
    if (fp::exp_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_exp(z, &x, leps);
        return ok_status();
    }
    return fp_exp_fresh(e, out, z, x, leps, false, tu);
}
[[nodiscard]] inline status fp_expm1_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                          const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp expm1: input and leps");
    if (const status f = fexp_detail::beyond_format(x, leps, true); !f.ok()) return f;
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::expm1_need(x, leps) <= fp_exp_kmax(true) ? fp::expm1_need(x, leps) : 0, x), "fp expm1: z disjoint from the input");
    if (fp::exp_need(x, leps) <= fp_inline_max && fp::expm1_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_expm1(z, &x, leps);
        return ok_status();
    }
    return fp_exp_fresh(e, out, z, x, leps, true, tu);
}
// The same with a basis (api/fp.hpp's fp::exp, fp::expm1 with one; the S kernel's range does not read it)
[[nodiscard]] inline status fp_exp_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                        const fp_exp_basis &basis, const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp exp: input and leps");
    if (const status f = fexp_detail::beyond_format(x, leps, false); !f.ok()) return f;
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::exp_need(x, leps) <= fp_exp_kmax(false) ? fp::exp_need(x, leps) : 0, x), "fp exp: z disjoint from the input");
    SBN4_REQUIRE(basis.head, "fp exp: an open basis");
    if (fp::exp_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_exp(z, &x, leps);
        return ok_status();
    }
    return fp_exp_fresh(e, out, z, x, leps, false, tu, &basis);
}
[[nodiscard]] inline status fp_expm1_call(const exec &e, fp::fxr &out, fp::limb *z, const fp::fx &x, int64_t leps,
                                          const fp_exp_basis &basis, const tuning &tu = default_tuning()) noexcept {
    SBN4_REQUIRE(fp::detail::valid(x) && leps <= fp::max_leps && leps >= -fp::max_leps, "fp expm1: input and leps");
    if (const status f = fexp_detail::beyond_format(x, leps, true); !f.ok()) return f;
    SBN4_REQUIRE(fp::detail::disjoint(z, fp::expm1_need(x, leps) <= fp_exp_kmax(true) ? fp::expm1_need(x, leps) : 0, x), "fp expm1: z disjoint from the input");
    SBN4_REQUIRE(basis.head, "fp expm1: an open basis");
    if (fp::exp_need(x, leps) <= fp_inline_max && fp::expm1_need(x, leps) <= fp_inline_max) {
        out = sbn4_fp_expm1(z, &x, leps);
        return ok_status();
    }
    return fp_exp_fresh(e, out, z, x, leps, true, tu, &basis);
}

}  // namespace sbn4::plan
