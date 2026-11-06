// SPDX-License-Identifier: LGPL-3.0-or-later
// fpbench: the fp kernels' timer (bh NDJSON, harness v4-fpbench-1), v4 (sbn4::fp, this library) and, when its archive is
// linked, libsbn v3-u52 (sbn3f_*) in the same process: the paired comparison of the port (docs/design/fp-port.md step 5).
// The measurement is the research copy's d6bench (libsbn_v3-u52 experiments/results/libsbn_bench_2026-10-17/build/fp/tools,
// FPALL / DASH3), its rows and pools unchanged, its competitors left out:
//   pools "<op>.same": P = 32 slots of k-limb operands with k result limbs (add / sub: two k-limb operands on one grid, L1
//     below both; mul / sqr: the top-k high product; div / inv: slot 0's divisor top limb all ones; sqrt / rsqrt: odd and
//     even exponents), plus MUTSETS sets (default 4096) of fresh (top, next) limbs written into the slots before every
//     round (v4-fpbench-2, 2026-10-26: d6bench's 64 sets repeat every 64 rounds, which the branch predictor learns
//     within a few batches, so a row's hot time depended on how many rounds it ran, e.g. v4 fdiv k = 1 42 cycles in 4
//     batches and 14 in 20, MPFR fmul k = 1 33 and 15; with 4096 the two agree within a few per cent) (the operand-
//     dependent branches are not learned);
//   hot: back-to-back calls over the 32 slots, one sizing round (reps = max(1, ceil(TMIN / its cycles))), WARM untimed
//     batches, the best of BEST batches of reps rounds; APERF core cycles (rdpru, lfence around) per call;
//   cold: per (op, k) ROUNDS rounds over the 32 slots, a new set before each round; for each slot every row once in a shuffled
//     order, before every call the eviction (128 KB of chained jumps and a 96 KB read, in one 2 MB huge page), then only the
//     call timed; the median of the 32 x ROUNDS samples. The empty call (series "nop", no op) is a row too.
// Output: NDJSON (bh's default format): series v4 / v3 (and v4b7, v4b13: exp / expm1 / log / log1p with a basis of 7 or
// 13 primes, lib libsbn/basis7, libsbn/basis13; v4b13, v4b32: sin / cos / tan / atan / asin / acos / atan2 with a trig
// basis of 13 or 32 Gaussian primes, lib libsbn/basis13, libsbn/basis32), labels op (fadd fsub fmul fsqr fdiv fsqrt inv
// rsqrt fcbrt fexp fexpm1 flog flog1p fsin fcos fatan ftan fasin facos fatan2: y, x both in [1/2, 1); fsinh fcosh ftanh
// fasinh fatanh: x in [1/2, 1), facosh: x in [1, 2); their exp-basis rows v4b13 above 4101 limbs; froot7: x^(1/7), x in
// [2^63, 2^64) (the exp / log route, n >= 4); fpow: x^y, x, y in [1/2, 1) (exp(y log x))), lib libsbn, ver
// and code from the environment (V4_VER V4_CODE V3_VER V3_CODE); points that are not timed carry a skip reason.
//   usage: fpbench time [k ...] (default: the fp grid, 96 k from 1 to 512) | fpbench check [k ...] (v4 against v3, bit for
//          bit, on the pools: the port's receipt); env OPS, MODES (hot,cold), BEST (3), WARM (1), TMIN (50000), ROUNDS (2),
//          BH_SEED (the shuffle; unset: off).
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "region/region.hpp"
#include "series/exp_basis.hpp"
#include "series/trig_basis.hpp"
#if FPB_COMP
#include "fpcomp.h"
#endif
#include "fpb_ext.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <vector>
#include <x86intrin.h>

using namespace sbn4::fp;
using Fn = fxr (*)(limb *, const fx *, int64_t);
using Fn2 = fxr (*)(limb *, const fx *, const fx *, int64_t);

// libsbn v3-u52 (the same fx / fxr layout): FPB_V3 = 1 when its archive is linked (config/bench.json), else the weak
// declarations stay null and the v3 rows are left out (an archive does not resolve a weak reference).
#if FPB_V3
#define FPB_V3REF
#else
#define FPB_V3REF [[gnu::weak]]
#endif
extern "C" {
FPB_V3REF fxr sbn3f_add(limb *, const fx *, const fx *, int64_t) noexcept;
FPB_V3REF fxr sbn3f_sub(limb *, const fx *, const fx *, int64_t) noexcept;
FPB_V3REF fxr sbn3f_mul(limb *, const fx *, const fx *, int64_t) noexcept;
FPB_V3REF fxr sbn3f_sqr(limb *, const fx *, int64_t) noexcept;
FPB_V3REF fxr sbn3f_div(limb *, const fx *, const fx *, int64_t) noexcept;
FPB_V3REF fxr sbn3f_inv(limb *, const fx *, int64_t) noexcept;
FPB_V3REF fxr sbn3f_sqrt(limb *, const fx *, int64_t) noexcept;
FPB_V3REF fxr sbn3f_rsqrt(limb *, const fx *, int64_t) noexcept;
fxr fpb_nop(limb *, const fx *, int64_t) noexcept;
fxr fpb_nop2(limb *, const fx *, const fx *, int64_t) noexcept;
// An adapter's rows (fpb_ext.h): null when none is linked.
[[gnu::weak]] const fpb_ext_row *fpb_ext_rows(int *count);
[[gnu::weak]] bool fpb_ext_prepare(int op, int64_t k, const fx *a, const fx *b, const int64_t *leps, int slots, char *why,
                                   size_t why_bytes);
}
asm(".text\n.p2align 6\n.globl fpb_nop\n.globl fpb_nop2\nfpb_nop:\nfpb_nop2:\n\txorl %eax, %eax\n\txorl %edx, %edx\n\tret\n");

namespace {

constexpr int PMAX = 32;
int P = 32;   // the pool's slots at the current point: 32 to k = 512, fewer above (make)
enum Op { INV, DIV, SQRT, RSQRT, ADD, SUB, MUL, SQR, CBRT, EXP, EXPM1, LOG, LOG1P, SIN, COS, ATAN, TAN, ASIN, ACOS, ATAN2, SINH,
          COSH, TANH, ASINH, ACOSH, ATANH, ROOT7, POW };   // d6bench's values (they seed the pools); CBRT.. v4's own
const char *op_name[] = {"inv", "div", "sqrt", "rsqrt", "add", "sub", "mul", "sqr", "cbrt", "exp", "expm1", "log", "log1p", "sin",
                         "cos", "atan", "tan", "asin", "acos", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
                         "root7", "pow"};
const char *method[] = {"inv", "fdiv", "fsqrt", "rsqrt", "fadd", "fsub", "fmul", "fsqr", "fcbrt", "fexp", "fexpm1", "flog", "flog1p",
                        "fsin", "fcos", "fatan", "ftan", "fasin", "facos", "fatan2", "fsinh", "fcosh", "ftanh", "fasinh", "facosh",
                        "fatanh", "froot7", "fpow"};   // bh's fp methods
const Op op_order[] = {ADD, SUB, MUL, SQR, DIV, SQRT, INV, RSQRT, CBRT, EXP, EXPM1, LOG, LOG1P, SIN, COS, ATAN, TAN, ASIN, ACOS, ATAN2,
                       SINH, COSH, TANH, ASINH, ACOSH, ATANH, ROOT7, POW};
bool trig_op(Op op) { return op >= SIN && op <= ATAN2; }   // (the trig basis's; the hyperbolic ones take exp's)
bool binop(Op op) { return op == DIV || op == ADD || op == SUB || op == MUL || op == ATAN2 || op == POW; }
int which_of(Op op) { return op == INV ? 1 : binop(op) ? 2 : 0; }   // fresh bits: 0 a, 1 b, 2 a and b (b from set s + 32)

// The exec entries (api/fp.hpp) on the process's region and team: the v4 rows above the inline range, where the
// operation's measured route decides (the S kernel inline below it, which the rows call directly).
sbn4::region g_reg;
unsigned g_width = 1;
fxr v4_mul_x(limb *z, const fx *a, const fx *b, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::mul(g_reg.exec(), r, z, *a, *b, leps).ok()) std::abort();
    return r;
}
fxr v4_sqr_x(limb *z, const fx *a, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::sqr(g_reg.exec(), r, z, *a, leps).ok()) std::abort();
    return r;
}
fxr v4_inv_x(limb *z, const fx *b, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::inv(g_reg.exec(), r, z, *b, leps).ok()) std::abort();
    return r;
}
fxr v4_rsqrt_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::rsqrt(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_div_x(limb *z, const fx *a, const fx *b, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::div(g_reg.exec(), r, z, *a, *b, leps).ok()) std::abort();
    return r;
}
fxr v4_sqrt_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::sqrt(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_cbrt_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::cbrt(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_exp_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::exp(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_expm1_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::expm1(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
// exp, expm1 with a basis of 7 or 13 primes (series v4b7, v4b13; lib libsbn/basis7, libsbn/basis13): built for the
// point's k before its rows run (outside the timer; series/exp_basis.hpp), taken above the prime logs (4101 limbs)
struct basis_slot {
    unsigned n;
    int64_t k = 0;
    void *blk = nullptr;
    sbn4::plan::fp_exp_basis v{};
};
basis_slot g_b7{7}, g_b13{13};
void ensure_basis(basis_slot &b, int64_t k) {
    if (b.k == k) return;
    std::free(b.blk);
    sbn4::series::exp_basis_plan p;
    if (!sbn4::series::exp_basis_query(b.n, k, {0, 1}, p).ok()) std::abort();
    b.blk = std::aligned_alloc(64, (p.bytes + 63) & ~uint64_t(63));
    sbn4::series::exp_basis_build(p, g_reg.exec(), b.blk);
    if (!sbn4::plan::fp_exp_basis_open(b.blk, p.bytes, b.v).ok()) std::abort();
    b.k = k;
}
template <basis_slot &B> fxr v4_exp_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::exp(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
template <basis_slot &B> fxr v4_expm1_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::expm1(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
fxr v4_sin_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::sin(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_cos_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::cos(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_tan_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::tan(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_atan_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::atan(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_log_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::log(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_log1p_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::log1p(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
template <basis_slot &B> fxr v4_log_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::log(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
template <basis_slot &B> fxr v4_log1p_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::log1p(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
// sin, cos, tan, atan with a trig basis of 13 or 32 Gaussian primes (series v4b13, v4b32; lib libsbn/basis13,
// libsbn/basis32): built for the point's k before its rows run (outside the timer; series/trig_basis.hpp), taken above
// the S tier (504 limbs)
struct trig_slot {
    unsigned n;
    int64_t k = 0;
    void *blk = nullptr;
    sbn4::plan::fp_trig_basis v{};
};
trig_slot g_tb13{13}, g_tb32{32};
void ensure_trig_basis(trig_slot &b, int64_t k) {
    if (b.k == k) return;
    std::free(b.blk);
    sbn4::series::trig_basis_plan p;
    if (!sbn4::series::trig_basis_query(b.n, k, {0, 1}, p).ok()) std::abort();
    b.blk = std::aligned_alloc(64, (p.bytes + 63) & ~uint64_t(63));
    sbn4::series::trig_basis_build(p, g_reg.exec(), b.blk);
    if (!sbn4::plan::fp_trig_basis_open(b.blk, p.bytes, b.v).ok()) std::abort();
    b.k = k;
}
template <trig_slot &B> fxr v4_sin_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::sin(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
template <trig_slot &B> fxr v4_cos_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::cos(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
template <trig_slot &B> fxr v4_tan_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::tan(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
template <trig_slot &B> fxr v4_atan_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::atan(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
template <trig_slot &B> fxr v4_asin_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::asin(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
template <trig_slot &B> fxr v4_acos_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::acos(g_reg.exec(), r, z, *x, leps, B.v).ok()) std::abort();
    return r;
}
template <trig_slot &B> fxr v4_atan2_b_x(limb *z, const fx *y, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::atan2(g_reg.exec(), r, z, *y, *x, leps, B.v).ok()) std::abort();
    return r;
}
fxr v4_asin_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::asin(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_acos_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::acos(g_reg.exec(), r, z, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_atan2_x(limb *z, const fx *y, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::atan2(g_reg.exec(), r, z, *y, *x, leps).ok()) std::abort();
    return r;
}
fxr v4_root7_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::root(g_reg.exec(), r, z, *x, 7, leps).ok()) std::abort();
    return r;
}
fxr v4_pow_x(limb *z, const fx *x, const fx *y, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::fp::pow(g_reg.exec(), r, z, *x, *y, leps).ok()) std::abort();
    return r;
}
template <sbn4::plan::fp_hyp_fn F> fxr v4_hyp_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::plan::fp_hyp_call(g_reg.exec(), r, z, *x, leps, F).ok()) std::abort();
    return r;
}
template <sbn4::plan::fp_hyp_fn F, basis_slot &B> fxr v4_hyp_b_x(limb *z, const fx *x, int64_t leps) noexcept {
    fxr r{};
    if (!sbn4::plan::fp_hyp_call(g_reg.exec(), r, z, *x, leps, F, sbn4::plan::default_tuning(), &B.v).ok()) std::abort();
    return r;
}
bool basis_row(const char *s) { return !strncmp(s, "v4b", 3); }

// A row: the kernel (f / f2) to k = xfrom - 1, the exec entry (xf / xf2) from xfrom (0: none), to kmax; lib >= 0: a
// competitor (fpcomp.h, made per point), its own copies of the operands and its own fresh bits.
struct Row { const char *s; Op op; Fn f; Fn2 f2; int64_t kmax; Fn xf = nullptr; Fn2 xf2 = nullptr; int64_t xfrom = 0; int lib = -1; };

// The competitors (built with FPB_COMP): their series names, fpcomp's library ids in that order; up to CKMAX limbs.
const char *comp_series[] = {"mpfr", "arf", "nfloat", "mpf", "arb", "mp_real"};
int64_t g_comp_kmax = 512;
#if FPB_COMP
int cop_of(Op op) {
    static const int cop[] = {COMP_INV, COMP_DIV, COMP_SQRT, COMP_RSQRT, COMP_ADD, COMP_SUB, COMP_MUL, COMP_SQR, COMP_CBRT, COMP_EXP, COMP_EXPM1, COMP_LOG, COMP_LOG1P,
                              COMP_SIN, COMP_COS, COMP_ATAN, COMP_TAN, COMP_ASIN, COMP_ACOS, COMP_ATAN2, COMP_SINH, COMP_COSH,
                              COMP_TANH, COMP_ASINH, COMP_ACOSH, COMP_ATANH, COMP_ROOT7, COMP_POW};
    return cop[op];
}
#endif
[[maybe_unused]] int comp_index(const char *s) {
    for (int i = 0; i < 6; ++i)
        if (!strcmp(s, comp_series[i])) return i;
    return -1;
}
// An external row of this series and operation (fpb_ext.h), else null.
const fpb_ext_row *ext_of(const char *s, int op) {
    int n = 0;
    const fpb_ext_row *x = fpb_ext_rows ? fpb_ext_rows(&n) : nullptr;
    for (int i = 0; i < n; ++i)
        if (x[i].op == op && !strcmp(x[i].series, s)) return &x[i];
    return nullptr;
}
const Row ROWS[] = {
    {"v4", ADD, nullptr, sbn4_fp_add, 1 << 30}, {"v4", SUB, nullptr, sbn4_fp_sub, 1 << 30},
    {"v4", MUL, nullptr, sbn4_fp_mul, int64_t(1) << 22, nullptr, v4_mul_x, sbn4::plan::fp_inline_max + 1},
    {"v4", SQR, sbn4_fp_sqr, nullptr, int64_t(1) << 22, v4_sqr_x, nullptr, sbn4::plan::fp_inline_max + 1},
    {"v4", DIV, nullptr, sbn4_fp_div, int64_t(1) << 22, nullptr, v4_div_x, sbn4::plan::fp_inline_max + 1},
    {"v4", SQRT, sbn4_fp_sqrt, nullptr, int64_t(1) << 22, v4_sqrt_x, nullptr, sbn4::plan::fp_inline_max + 1},
    {"v4", INV, sbn4_fp_inv, nullptr, int64_t(1) << 22, v4_inv_x, nullptr, sbn4::plan::fp_inline_max + 1},
    {"v4", RSQRT, sbn4_fp_rsqrt, nullptr, int64_t(1) << 22, v4_rsqrt_x, nullptr, sbn4::plan::fp_inline_max + 1},
    {"v4", CBRT, sbn4_fp_cbrt, nullptr, int64_t(1) << 22, v4_cbrt_x, nullptr, sbn4::plan::fp_inline_max + 1},
    {"v4", EXP, sbn4_fp_exp, nullptr, sbn4::plan::fp_exp_kmax(false), v4_exp_x, nullptr, sbn4::core::fp::exp_max_limbs + 1},
    {"v4", EXPM1, sbn4_fp_expm1, nullptr, sbn4::plan::fp_exp_kmax(true), v4_expm1_x, nullptr, sbn4::core::fp::exp_max_limbs + 1},
    {"v4b7", EXP, sbn4_fp_exp, nullptr, sbn4::plan::fp_exp_kmax(false), v4_exp_b_x<g_b7>, nullptr, sbn4::core::fp::exp_max_limbs + 1},
    {"v4b13", EXP, sbn4_fp_exp, nullptr, sbn4::plan::fp_exp_kmax(false), v4_exp_b_x<g_b13>, nullptr, sbn4::core::fp::exp_max_limbs + 1},
    {"v4b7", EXPM1, sbn4_fp_expm1, nullptr, sbn4::plan::fp_exp_kmax(true), v4_expm1_b_x<g_b7>, nullptr, sbn4::core::fp::exp_max_limbs + 1},
    {"v4b13", EXPM1, sbn4_fp_expm1, nullptr, sbn4::plan::fp_exp_kmax(true), v4_expm1_b_x<g_b13>, nullptr, sbn4::core::fp::exp_max_limbs + 1},
    {"v4", LOG, sbn4_fp_log, nullptr, sbn4::plan::fp_log_kmax(), v4_log_x, nullptr, sbn4::core::fp::log_max_limbs + 1},
    {"v4", LOG1P, sbn4_fp_log1p, nullptr, sbn4::plan::fp_log_kmax(), v4_log1p_x, nullptr, sbn4::core::fp::log_max_limbs + 1},
    {"v4b7", LOG, sbn4_fp_log, nullptr, sbn4::plan::fp_log_kmax(), v4_log_b_x<g_b7>, nullptr, sbn4::core::fp::log_max_limbs + 1},
    {"v4b13", LOG, sbn4_fp_log, nullptr, sbn4::plan::fp_log_kmax(), v4_log_b_x<g_b13>, nullptr, sbn4::core::fp::log_max_limbs + 1},
    {"v4b7", LOG1P, sbn4_fp_log1p, nullptr, sbn4::plan::fp_log_kmax(), v4_log1p_b_x<g_b7>, nullptr, sbn4::core::fp::log_max_limbs + 1},
    {"v4b13", LOG1P, sbn4_fp_log1p, nullptr, sbn4::plan::fp_log_kmax(), v4_log1p_b_x<g_b13>, nullptr, sbn4::core::fp::log_max_limbs + 1},
    {"v4", SIN, sbn4_fp_sin, nullptr, sbn4::plan::fp_trig_kmax(), v4_sin_x, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4", COS, sbn4_fp_cos, nullptr, sbn4::plan::fp_trig_kmax(), v4_cos_x, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4", ATAN, sbn4_fp_atan, nullptr, sbn4::plan::fp_trig_kmax(), v4_atan_x, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4", TAN, sbn4_fp_tan, nullptr, sbn4::plan::fp_trig_kmax() - 1, v4_tan_x, nullptr, sbn4::core::fp::trig_max_limbs},
    {"v4b13", SIN, sbn4_fp_sin, nullptr, sbn4::plan::fp_trig_kmax(), v4_sin_b_x<g_tb13>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b32", SIN, sbn4_fp_sin, nullptr, sbn4::plan::fp_trig_kmax(), v4_sin_b_x<g_tb32>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b13", COS, sbn4_fp_cos, nullptr, sbn4::plan::fp_trig_kmax(), v4_cos_b_x<g_tb13>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b32", COS, sbn4_fp_cos, nullptr, sbn4::plan::fp_trig_kmax(), v4_cos_b_x<g_tb32>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b13", ATAN, sbn4_fp_atan, nullptr, sbn4::plan::fp_trig_kmax(), v4_atan_b_x<g_tb13>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b32", ATAN, sbn4_fp_atan, nullptr, sbn4::plan::fp_trig_kmax(), v4_atan_b_x<g_tb32>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b13", TAN, sbn4_fp_tan, nullptr, sbn4::plan::fp_trig_kmax() - 1, v4_tan_b_x<g_tb13>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b32", TAN, sbn4_fp_tan, nullptr, sbn4::plan::fp_trig_kmax() - 1, v4_tan_b_x<g_tb32>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4", ASIN, sbn4_fp_asin, nullptr, sbn4::plan::fp_trig_kmax(), v4_asin_x, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4", ACOS, sbn4_fp_acos, nullptr, sbn4::plan::fp_trig_kmax() - 1, v4_acos_x, nullptr, sbn4::core::fp::trig_max_limbs},
    {"v4", ATAN2, nullptr, sbn4_fp_atan2, sbn4::plan::fp_trig_kmax(), nullptr, v4_atan2_x, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b13", ASIN, sbn4_fp_asin, nullptr, sbn4::plan::fp_trig_kmax(), v4_asin_b_x<g_tb13>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b32", ASIN, sbn4_fp_asin, nullptr, sbn4::plan::fp_trig_kmax(), v4_asin_b_x<g_tb32>, nullptr, sbn4::core::fp::trig_max_limbs + 1},
    {"v4b13", ACOS, sbn4_fp_acos, nullptr, sbn4::plan::fp_trig_kmax() - 1, v4_acos_b_x<g_tb13>, nullptr, sbn4::core::fp::trig_max_limbs},
    {"v4b32", ACOS, sbn4_fp_acos, nullptr, sbn4::plan::fp_trig_kmax() - 1, v4_acos_b_x<g_tb32>, nullptr, sbn4::core::fp::trig_max_limbs},
    {"v4b13", ATAN2, nullptr, sbn4_fp_atan2, sbn4::plan::fp_trig_kmax(), nullptr, v4_atan2_b_x<g_tb13>, sbn4::core::fp::trig_max_limbs + 1},
    {"v4", SINH, v4_hyp_x<sbn4::plan::fp_hyp_fn::sinh>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4", COSH, v4_hyp_x<sbn4::plan::fp_hyp_fn::cosh>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4", TANH, v4_hyp_x<sbn4::plan::fp_hyp_fn::tanh>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4", ASINH, v4_hyp_x<sbn4::plan::fp_hyp_fn::asinh>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4", ACOSH, v4_hyp_x<sbn4::plan::fp_hyp_fn::acosh>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4", ATANH, v4_hyp_x<sbn4::plan::fp_hyp_fn::atanh>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4", ROOT7, v4_root7_x, nullptr, sbn4::plan::fp_root_kmax()},
    {"v4", POW, nullptr, v4_pow_x, sbn4::plan::fp_pow_kmax()},
    {"v4b13", SINH, v4_hyp_b_x<sbn4::plan::fp_hyp_fn::sinh, g_b13>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4b13", COSH, v4_hyp_b_x<sbn4::plan::fp_hyp_fn::cosh, g_b13>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4b13", TANH, v4_hyp_b_x<sbn4::plan::fp_hyp_fn::tanh, g_b13>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4b13", ASINH, v4_hyp_b_x<sbn4::plan::fp_hyp_fn::asinh, g_b13>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4b13", ACOSH, v4_hyp_b_x<sbn4::plan::fp_hyp_fn::acosh, g_b13>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4b13", ATANH, v4_hyp_b_x<sbn4::plan::fp_hyp_fn::atanh, g_b13>, nullptr, sbn4::plan::fp_hyp_kmax()},
    {"v4b32", ATAN2, nullptr, sbn4_fp_atan2, sbn4::plan::fp_trig_kmax(), nullptr, v4_atan2_b_x<g_tb32>, sbn4::core::fp::trig_max_limbs + 1},
    {"v3", ADD, nullptr, sbn3f_add, 1 << 30},   {"v3", SUB, nullptr, sbn3f_sub, 1 << 30},
    {"v3", MUL, nullptr, sbn3f_mul, 234},       {"v3", SQR, sbn3f_sqr, nullptr, 234},   // v3-u52's S entries end at 234
    {"v3", DIV, nullptr, sbn3f_div, 512},       {"v3", SQRT, sbn3f_sqrt, nullptr, 512},
    {"v3", INV, sbn3f_inv, nullptr, 512},       {"v3", RSQRT, sbn3f_rsqrt, nullptr, 512}};
bool linked(const Row &r) { return r.f || r.f2; }
Fn fn_at(const Row &r, int64_t k) { return r.xfrom && k >= r.xfrom ? r.xf : r.f; }
Fn2 fn2_at(const Row &r, int64_t k) { return r.xfrom && k >= r.xfrom ? r.xf2 : r.f2; }

// d6bench's generator and pools
uint64_t s0 = 0x9e3779b97f4a7c15, s1 = 0xbf58476d1ce4e5b9;
uint64_t rnd() {
    uint64_t a = s0, b = s1, r = a + b;
    b ^= a;
    s0 = ((a << 55) | (a >> 9)) ^ b ^ (b << 14);
    s1 = (b << 36) | (b >> 28);
    return r;
}
uint64_t g_shuf = 0;
uint64_t shuf_rnd() {
    uint64_t z = (g_shuf += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
template <class T> void shuffle(std::vector<T> &v) {
    if (!g_shuf) return;
    for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[size_t(shuf_rnd() % i)]);
}

struct Pool {
    std::vector<uint64_t> buf;
    uint64_t *z0;
    fx a[PMAX], b[PMAX];
    int64_t leps[PMAX];
    int64_t n, stride;
    std::vector<uint64_t> mut;
    uint64_t *ta[PMAX], *tb[PMAX];
    uint64_t rc = 0;
};
// the fresh-bits sets per pool (a power of two; MUTSETS): a round takes the next, b the one half a period further on
int g_sets = 4096;
void make(Pool &p, Op op, int64_t n) {
    const uint64_t off = g_shuf ? 8 * (shuf_rnd() % 64) : 0;
    s0 = 0x9e3779b97f4a7c15 ^ (uint64_t(n) << 8 | uint64_t(op));
    s1 = 0xbf58476d1ce4e5b9;
    for (int i = 0; i < 8; ++i) (void)rnd();
    p.n = n;
    // above 512 limbs fewer slots (back-to-back calls of microseconds and more) and outputs of 2n limbs
    P = n <= 512 ? PMAX : int(std::max<int64_t>(2, std::min<int64_t>(PMAX, 16384 / n)));
    p.stride = ((n <= 512 ? 4 * n : 2 * n) + 24 + 7) & ~int64_t(7);
    p.buf.assign(size_t(3 * P * p.stride + 8 + 520), 0);
    uint64_t *base = (uint64_t *)((uintptr_t(p.buf.data()) + 63) & ~uintptr_t(63)) + off;
    p.z0 = base + 2 * P * p.stride;
    for (int i = 0; i < P; ++i) {
        uint64_t *A = base + i * p.stride, *B = base + (P + i) * p.stride;
        for (int64_t k = 0; k < n; ++k) A[k] = rnd(), B[k] = rnd();
        A[n - 1] |= uint64_t(1) << 63;
        B[n - 1] |= uint64_t(1) << 63;
        int64_t e = 1;
        if (op == INV || op == DIV) {
            if (i == 0) B[n - 1] = ~uint64_t(0);
            p.leps[i] = 64 * ((op == INV ? 0 : 1) - n) + 2;
        } else if (op == SQRT || op == RSQRT) {
            e = 1 + int64_t(rnd() & 1);
            const int64_t et = op == SQRT ? (e + 1) >> 1 : (2 - e) >> 1;
            p.leps[i] = 64 * (et - n) + 2;
        } else if (op == CBRT) {   // every exponent residue mod 3 (x's top limb at the units, B or B^2: u = 22, 43, 64)
            e = 1 + int64_t(rnd() % 3);
            p.leps[i] = 64 * (1 - n) + 2;   // ceil(e / 3) = 1: n result limbs
        } else if (op == ROOT7) {   // x in [2^63, 2^64): x^(1/7) in [2^9, 2^9.15), n limbs from the units
            p.leps[i] = 64 * (1 - n) + 2;
        } else if (op == POW) {   // x, y in [1/2, 1): x^y in (1/2, 1), n fraction limbs (the exp / log route)
            e = 0;
            p.leps[i] = 64 * -n + 2;
        } else if (op == EXP || op == EXPM1 || op == LOG || op == LOG1P || op >= SIN) {   // x in [1/2,
            // 1): exp(x) in [1.6, 2.8), expm1(x) in [0.6, 1.8): n limbs from the units; log(x) in (-0.7, 0), log1p(x) in
            // [0.4, 0.7), sin, cos, atan, asin, acos, tan in (0, 1.6): n fraction limbs (tan, acos: n + 1 limbs from the units)
            e = 0;   // (atan2(y, x), y and x in [1/2, 1): in (0.46, 1.11), n limbs from the units; cosh in [1.12, 1.55);
                     // acosh: x in [1, 2), acosh in [0, 1.32))
            if (op == ACOSH) A[n - 1] = 1, e = 1;
            p.leps[i] = 64 * ((op == EXP || op == EXPM1 || op == ATAN2 || op == COSH || op == ACOSH ? 1 : 0) - n) + 2;
        } else if (op == ADD || op == SUB) {
            p.leps[i] = 64 * -n;
        } else {
            p.leps[i] = 64 * (2 - n) + 2;
        }
        p.a[i] = {A, e, uint64_t(n)};
        p.b[i] = {B, op == ATAN2 || op == POW ? 0 : 1, uint64_t(n)};
        p.ta[i] = A + n - 1;
        p.tb[i] = B + n - 1;
    }
    p.mut.assign(size_t(g_sets) * size_t(P) * 2, 0);
    for (int s = 0; s < g_sets; ++s)
        for (int i = 0; i < P; ++i) {
            uint64_t t = rnd() | (uint64_t(1) << 63), u = rnd();
            if ((op == INV || op == DIV) && i == 0) t = ~uint64_t(0);
            if (op == ACOSH) t = 1;   // (x stays in [1, 2))
            p.mut[size_t((s * P + i) * 2)] = t;
            p.mut[size_t((s * P + i) * 2 + 1)] = u;
        }
    p.rc = 0;
}
void put_set(uint64_t *const *top, const uint64_t *m, int64_t n) {
    if (n >= 2)
        for (int i = 0; i < P; ++i) top[i][0] = m[2 * i], top[i][-1] = m[2 * i + 1];
    else
        for (int i = 0; i < P; ++i) top[i][0] = m[2 * i];
}
void mutate(Pool &p, int which) {
    const uint64_t s = p.rc++;
    const uint64_t m = uint64_t(g_sets) - 1;
    if (which != 1) put_set(p.ta, p.mut.data() + size_t(s & m) * (2 * P), p.n);
    if (which == 1) put_set(p.tb, p.mut.data() + size_t(s & m) * (2 * P), p.n);
    if (which == 2) put_set(p.tb, p.mut.data() + size_t((s + m / 2 + 1) & m) * (2 * P), p.n);
}

uint64_t g_ram_budget = 0;   // BH_RAM_BUDGET (bytes; 0: none)
char g_hot_mode[16] = "hot";

// timing: APERF core cycles; GHz = TSC GHz x APERF / MPERF over the point
double tsc_ghz;
int g_best = 3, g_warm = 1, g_rounds = 2;
double g_tmin = 50000;
inline uint64_t rdpru(uint32_t c) {
    uint32_t lo, hi;
    asm volatile("rdpru" : "=a"(lo), "=d"(hi) : "c"(c));
    return (uint64_t(hi) << 32) | lo;
}
inline uint64_t clk() {
    _mm_lfence();
    const uint64_t t = rdpru(1);
    _mm_lfence();
    return t;
}
void calib_tsc() {
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    _mm_lfence();
    const uint64_t t0 = __rdtsc();
    do clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    while ((b.tv_sec - a.tv_sec) * 1e9 + double(b.tv_nsec - a.tv_nsec) < 1e8);
    const uint64_t t1 = __rdtsc();
    tsc_ghz = double(t1 - t0) / ((b.tv_sec - a.tv_sec) * 1e9 + double(b.tv_nsec - a.tv_nsec));
}
struct Cal {
    uint64_t a0, m0, w0;
};
Cal cal_begin() { return {rdpru(1), rdpru(0), __rdtsc()}; }
double cal_ghz(const Cal &c) { return tsc_ghz * double(rdpru(1) - c.a0) / double(rdpru(0) - c.m0); }
double cal_secs(const Cal &c) { return double(__rdtsc() - c.w0) / (tsc_ghz * 1e9); }

const char *env_or(const char *k, const char *d) {
    const char *v = getenv(k);
    return v && *v ? v : d;
}
bool want_list(const char *env, const char *name) {
    const char *r = getenv(env);
    if (!r || !*r) return true;
    const size_t k = strlen(name);
    for (const char *q = r; (q = strstr(q, name)); q += k)
        if ((q == r || q[-1] == ',') && (q[k] == 0 || q[k] == ',')) return true;
    return false;
}

// One point: labels of series s, cycles per call, the samples per call.
void emit(const char *s, Op op, const char *mode, int64_t k, double cyc, double ghz, long calls, const std::vector<double> &reps,
          double cost) {
    const bool lib = !strcmp(s, "v4") || !strcmp(s, "v3") || basis_row(s);
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"%s\",\"a\":{", s, mode);
    if (const fpb_ext_row *x = ext_of(s, op))
        std::printf("\"op\":\"%s\",\"lib\":\"%s\",\"ver\":\"%s\",\"code\":\"%s\",\"shape\":\"%s.same\"", method[op], x->lib,
                    x->ver, x->code, op_name[op]);
    else
#if FPB_COMP
    if (const int c = comp_index(s); c >= 0)
        std::printf("\"op\":\"%s\",\"lib\":\"%s\",\"ver\":\"%s\",\"shape\":\"%s.same\"", method[op], comp_lib_label(c),
                    comp_ver_label(c), op_name[op]);
    else
#endif
    if (lib) {
        const bool v4 = s[1] == '4';
        std::printf("\"op\":\"%s\",\"lib\":\"libsbn%s%s\",\"ver\":\"%s\",\"code\":\"%s\",\"shape\":\"%s.same\"", method[op],
                    basis_row(s) ? "/basis" : "", basis_row(s) ? s + 3 : "",
                    env_or(v4 ? "V4_VER" : "V3_VER", v4 ? "v4-fp" : "u52-head"), env_or(v4 ? "V4_CODE" : "V3_CODE", "-"),
                    op_name[op]);
    } else {
        std::printf("\"shape\":\"%s.same\"", op_name[op]);
    }
    std::printf("},\"x\":[%lld],\"cyc\":%.3f,\"ghz\":%.4f,\"clk\":\"aperf\",\"k\":%ld,", (long long)k, cyc, ghz, calls);
    if (lib && s[1] == '4' && op != ADD && op != SUB && op != EXP && op != EXPM1 && op != LOG && op != LOG1P && op < SIN && k > sbn4::plan::fp_inline_max) {   // the route's method, the product
        const sbn4::fp::mulshape sh{k, k, k, false};
        sbn4::plan::fp_plan pl;
        if (op == INV ? sbn4::plan::fp_inv_query(k, k, {0, g_width}, pl).ok()
            : op == RSQRT ? sbn4::plan::fp_rsqrt_query(k, k, {0, g_width}, pl).ok()
            : op == DIV ? sbn4::plan::fp_div_query(k, k, {0, g_width}, pl).ok()
            : op == SQRT ? sbn4::plan::fp_sqrt_query(k, k, {0, g_width}, pl).ok()
            : op == CBRT ? sbn4::plan::fp_cbrt_query(k, k, {0, g_width}, pl).ok()
                          : sbn4::plan::fp_mul_query(sh, op == SQR, {0, g_width}, pl).ok()) {
            using sbn4::plan::fp_method;
            if (op == CBRT) {   // (no route table: fp_describe does not describe its plans)
                std::printf("\"facts\":{\"fp_method\":\"%s\",\"workers\":%u},",
                            pl.method == uint8_t(fp_method::s_kernel) ? "S kernel" : "Newton levels on fp mul and fp div",
                            unsigned(g_width));
                goto done;
            }
            const sbn4::plan::fp_info d = sbn4::plan::fp_describe(pl);
            const char *m = d.method == fp_method::s_kernel ? "S kernel" : d.method == fp_method::full ? "full product"
                          : d.method == fp_method::middle ? "middle product" : d.method == fp_method::newton ? "Newton ladder"
                          : d.method == fp_method::newton_spec ? "Newton ladder, stored spectra"
                          : d.method == fp_method::halley ? "Halley ladder" : d.method == fp_method::km_root ? "Karp-Markstein on the S roots"
                          : d.method == fp_method::km_spec ? "Karp-Markstein, stored spectra"
                          : d.method == fp_method::short_div ? "short division" : d.method == fp_method::short_root ? "x times rsqrt"
                                                                                                         : "Karp-Markstein";
            std::printf("\"facts\":{\"fp_method\":\"%s\",\"algorithm\":\"%s\",\"workers\":%u},", m,
                        sbn4::plan::mul_algorithm_name(d.product.algorithm), unsigned(d.product.width ? d.product.width : 1));
        }
    }
done:
    std::printf("\"reps\":[");
    for (size_t i = 0; i < reps.size(); ++i) std::printf("%s%.2f", i ? "," : "", reps[i]);
    std::printf("],\"cost_s\":%.6f}\n", cost);
}
void emit_skip(const char *s, Op op, const char *mode, int64_t k, const char *why) {
    if (const fpb_ext_row *x = ext_of(s, op)) {
        std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"%s\",\"a\":{\"op\":\"%s\",\"lib\":\"%s\",\"ver\":\"%s\",\"code\":\"%s\","
                    "\"shape\":\"%s.same\"},\"x\":[%lld],\"skip\":\"%s\"}\n",
                    s, mode, method[op], x->lib, x->ver, x->code, op_name[op], (long long)k, why);
        return;
    }
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"%s\",\"a\":{\"op\":\"%s\",\"lib\":\"libsbn%s%s\",\"ver\":\"%s\",\"code\":\"%s\","
                "\"shape\":\"%s.same\"},\"x\":[%lld],\"skip\":\"%s\"}\n",
                s, mode, method[op], basis_row(s) ? "/basis" : "", basis_row(s) ? s + 3 : "",
                env_or(s[1] == '4' ? "V4_VER" : "V3_VER", s[1] == '4' ? "v4-fp" : "u52-head"),
                env_or(s[1] == '4' ? "V4_CODE" : "V3_CODE", "-"), op_name[op], (long long)k, why);
}

// hot: one pool round = mutate + one call per slot (the mode hot-ww on a team of w ranks: g_hot_mode)
template <class F> void hot_row(const char *s, Op op, int64_t k, F &&round) {
    const Cal c = cal_begin();
    uint64_t t0 = clk();
    round();
    const uint64_t t1 = clk() - t0;
    const long reps = std::max(1L, long(std::ceil(g_tmin / double(t1 ? t1 : 1))));
    for (int w = 0; w < g_warm; ++w)
        for (long r = 0; r < reps; ++r) round();
    uint64_t best = ~uint64_t(0);
    std::vector<double> samples;
    for (int b = 0; b < g_best; ++b) {
        t0 = clk();
        for (long r = 0; r < reps; ++r) round();
        const uint64_t t = clk() - t0;
        best = std::min(best, t);
        samples.push_back(double(t) / double(reps * P));
    }
    emit(s, op, g_hot_mode, k, double(best) / double(reps * P), cal_ghz(c), reps * P, samples, cal_secs(c));
}

// cold: the eviction buffers in one 2 MB huge page
void (*g_evcode)(void);
volatile uint8_t *g_evdata;
uint64_t g_sink;
void evict_setup() {
    const size_t H = size_t(2) << 20;
    void *m = mmap(nullptr, 2 * H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        perror("mmap");
        exit(5);
    }
    uint8_t *b = (uint8_t *)((uintptr_t(m) + H - 1) & ~uintptr_t(H - 1));
    madvise(b, H, MADV_HUGEPAGE);
    memset(b, 0xcc, H);
    for (int j = 0; j < 2047; ++j) b[64 * j] = 0xeb, b[64 * j + 1] = 62;   // jmp +62: to the next line
    b[64 * 2047] = 0xc3;
    memset(b + (H >> 1), 0, 96 * 1024);
    if (mprotect(b, H, PROT_READ | PROT_EXEC)) {
        perror("mprotect");
        exit(5);
    }
    g_evcode = (void (*)(void))b;
    g_evdata = b + (H >> 1);
}
[[gnu::noinline]] void evict() {
    g_evcode();
    uint64_t s = 0;
    for (size_t i = 0; i < 96 * 1024; i += 64) s += g_evdata[i];
    g_sink += s;
}
struct CRow {
    const char *s;
    Fn f;
    Fn2 f2;
    int lib = -1;
};
void cold_unit(Pool &p, Op op, std::vector<CRow> rows) {
    const bool bin = binop(op);
    const int which = which_of(op);
    rows.push_back({"nop", bin ? nullptr : fpb_nop, bin ? fpb_nop2 : nullptr});
    const int m = int(rows.size());
    std::vector<std::vector<double>> smp((size_t)m);
    std::vector<int> ord((size_t)m);
    for (int j = 0; j < m; ++j) ord[size_t(j)] = j;
    const Cal c = cal_begin();
    for (int r = 0; r < g_rounds; ++r) {
        mutate(p, which);
#if FPB_COMP
        for (const CRow &w : rows)
            if (w.lib >= 0) comp_mut_apply(w.lib, int(p.rc - 1));
#endif
        for (int i = 0; i < P; ++i) {
            shuffle(ord);
            for (int j : ord) {
                const CRow &w = rows[size_t(j)];
                limb *z = p.z0 + i * p.stride;
                uint64_t t;
                if (bin) {
                    const Fn2 f = w.f2;
                    const fx *a = &p.a[i], *b = &p.b[i];
                    evict();
                    const uint64_t t0 = clk();
                    const fxr r_ = f(z, a, b, p.leps[i]);
                    asm volatile("" ::"r"(r_.e) : "memory");
                    t = clk() - t0;
                } else {
                    const Fn f = w.f;
                    const fx *x = which == 1 ? &p.b[i] : &p.a[i];
                    evict();
                    const uint64_t t0 = clk();
                    const fxr r_ = f(z, x, p.leps[i]);
                    asm volatile("" ::"r"(r_.e) : "memory");
                    t = clk() - t0;
                }
                smp[size_t(j)].push_back(double(t));
            }
        }
    }
    const double ghz = cal_ghz(c), cost = cal_secs(c) / m;
    for (int j = 0; j < m; ++j) {
        std::vector<double> v = smp[size_t(j)];
        std::sort(v.begin(), v.end());
        emit(rows[size_t(j)].s, op, "cold", p.n, v[v.size() / 2], ghz, 1, smp[size_t(j)], cost);
    }
}

void time_op(Pool &p, Op op, int64_t k, bool hot, bool cold) {
    if (k > 512) cold = false;
    make(p, op, k);
    const bool bin = binop(op);
    const int which = which_of(op);
    std::vector<const Row *> rows;
    for (const Row &r : ROWS) {
        if (r.op != op || !linked(r) || !want_list("ROWS", r.s)) continue;
        if (k <= r.kmax && k > 512 && op != ADD && op != SUB && op != EXP && op != EXPM1 && op != LOG && op != LOG1P && op < SIN) {   // pool and frame within the RAM budget
            sbn4::plan::fp_plan pl;
            const sbn4::fp::mulshape sh{k, k, k, false};
            const uint64_t pool = uint64_t(3) * uint64_t(P) * uint64_t(p.stride) * 8, budget = g_ram_budget;
            const bool q = op == INV ? sbn4::plan::fp_inv_query(k, k, {0, g_width}, pl).ok()
                         : op == RSQRT ? sbn4::plan::fp_rsqrt_query(k, k, {0, g_width}, pl).ok()
                         : op == DIV ? sbn4::plan::fp_div_query(k, k, {0, g_width}, pl).ok()
                         : op == SQRT ? sbn4::plan::fp_sqrt_query(k, k, {0, g_width}, pl).ok()
                         : op == CBRT ? sbn4::plan::fp_cbrt_query(k, k, {0, g_width}, pl).ok()
                                       : sbn4::plan::fp_mul_query(sh, op == SQR, {0, g_width}, pl).ok();
            if (!q || (budget && pool + pl.frame_bytes + (uint64_t(64) << 20) > budget)) {
                char why[160];
                std::snprintf(why, sizeof why, "memory: needs %llu bytes (pool %llu, frame %llu), budget %llu",
                              (unsigned long long)(pool + pl.frame_bytes), (unsigned long long)pool,
                              (unsigned long long)pl.frame_bytes, (unsigned long long)budget);
                if (hot) emit_skip(r.s, op, g_hot_mode, k, why);
                continue;
            }
        }
        if (basis_row(r.s) && !trig_op(op) && k <= sbn4::plan::fp_exp_dioph_max()) {   // (below, the row would be v4's)
            if (hot) emit_skip(r.s, op, g_hot_mode, k, "the basis is taken above the prime logs (4101 limbs)");
            if (cold) emit_skip(r.s, op, "cold", k, "the basis is taken above the prime logs (4101 limbs)");
            continue;
        }
        if (basis_row(r.s) && trig_op(op) && k <= sbn4::core::fp::trig_max_limbs) {
            if (hot) emit_skip(r.s, op, g_hot_mode, k, "the trig basis is taken above the S tier (504 limbs)");
            if (cold) emit_skip(r.s, op, "cold", k, "the trig basis is taken above the S tier (504 limbs)");
            continue;
        }
        if (basis_row(r.s) && k <= r.kmax) {   // (outside the timer)
            if (trig_op(op)) ensure_trig_basis(!strcmp(r.s, "v4b32") ? g_tb32 : g_tb13, k);
            else ensure_basis(!strcmp(r.s, "v4b7") ? g_b7 : g_b13, op >= SINH ? sbn4::plan::fp_hyp_basis_k(k + 1) : k);   // (hyp: its pieces at the need + 4; the
                                                                                                // need at most k + 1 here: the pools' tops)
        }
        if (k <= r.kmax) rows.push_back(&r);
        else {
            const std::string why = "not built: " + std::string(r.s) + " " + op_name[op] + " takes k <= " + std::to_string(r.kmax);
            if (hot) emit_skip(r.s, op, g_hot_mode, k, why.c_str());
            if (cold) emit_skip(r.s, op, "cold", k, why.c_str());
        }
    }
    std::vector<Row> ext_rows;   // this point's external rows (fpb_ext.h), prepared outside the timer
    if (fpb_ext_rows) {
        int n = 0;
        const fpb_ext_row *x = fpb_ext_rows(&n);
        for (int i = 0; i < n; ++i)
            if (x[i].op == op && want_list("ROWS", x[i].series) && k <= x[i].kmax)
                ext_rows.push_back(Row{x[i].series, op, x[i].f, x[i].f2, x[i].kmax});
        char why[256] = "";
        if (!ext_rows.empty() && fpb_ext_prepare && !fpb_ext_prepare(int(op), k, p.a, p.b, p.leps, P, why, sizeof why)) {
            for (const Row &r : ext_rows) {
                if (hot) emit_skip(r.s, op, g_hot_mode, k, why);
                if (cold) emit_skip(r.s, op, "cold", k, why);
            }
            ext_rows.clear();
        }
        for (const Row &r : ext_rows) rows.push_back(&r);
    }
#if FPB_COMP
    std::vector<Row> comp_rows;   // this point's competitors (fpcomp: the pool converted once, outside the timer)
    if (k <= g_comp_kmax) {
        static const int cop[] = {COMP_INV, COMP_DIV, COMP_SQRT, COMP_RSQRT, COMP_ADD, COMP_SUB, COMP_MUL, COMP_SQR, COMP_CBRT, COMP_EXP, COMP_EXPM1, COMP_LOG, COMP_LOG1P,
                              COMP_SIN, COMP_COS, COMP_ATAN, COMP_TAN, COMP_ASIN, COMP_ACOS, COMP_ATAN2, COMP_SINH, COMP_COSH,
                              COMP_TANH, COMP_ASINH, COMP_ACOSH, COMP_ATANH, COMP_ROOT7, COMP_POW};
        bool any = false;
        for (int c = 0; c < COMP_NLIB; ++c) any |= want_list("ROWS", comp_series[c]);
        if (any) {
            comp_setup(reinterpret_cast<const comp_fx *>(p.a), reinterpret_cast<const comp_fx *>(p.b), P, long(k));
            comp_mut_prepare(p.mut.data(), which, g_sets, op == ACOSH);
            for (int c = 0; c < COMP_NLIB; ++c) {
                if (!want_list("ROWS", comp_series[c]) || !comp_has(c, cop[op])) continue;
                // the same ABI (fpcomp.h: comp_fx / comp_fxr are fx / fxr), cast through the generic function type
                using generic = void (*)();
                Row r{comp_series[c], op, reinterpret_cast<Fn>(reinterpret_cast<generic>(comp_fn_of(c, cop[op]))),
                      reinterpret_cast<Fn2>(reinterpret_cast<generic>(comp_fn2_of(c, cop[op]))), int64_t(1) << 22};
                r.lib = c;
                if (r.f || r.f2) comp_rows.push_back(r);
            }
            for (const Row &r : comp_rows) rows.push_back(&r);
        }
    }
#endif
    std::vector<int> modes;
    if (hot) modes.push_back(0);
    if (cold) modes.push_back(1);
    shuffle(modes);
    for (int md : modes) {
        if (md == 1) {
            std::vector<CRow> cr;
            for (const Row *r : rows) cr.push_back({r->s, fn_at(*r, k), fn2_at(*r, k), r->lib});
            cold_unit(p, op, cr);
            continue;
        }
        std::vector<const Row *> hr = rows;
        shuffle(hr);
        for (const Row *r : hr) {
            if (bin) {
                const Fn2 f = fn2_at(*r, k);
                [[maybe_unused]] const int lib = r->lib;
                hot_row(r->s, op, k, [&] {
#if FPB_COMP
                    if (lib >= 0) {   // a competitor's round: its own fresh bits, then its THR loop (direct calls)
                        comp_mut_next(lib);
                        (void)comp_round(lib, cop_of(op));
                        return;
                    }
#endif
                    mutate(p, which);
                    for (int i = 0; i < P; ++i) {
                        const fxr r_ = f(p.z0 + i * p.stride, &p.a[i], &p.b[i], p.leps[i]);
                        asm volatile("" ::"r"(r_.e) : "memory");
                    }
                });
            } else {
                const Fn f = fn_at(*r, k);
                [[maybe_unused]] const int lib = r->lib;
                hot_row(r->s, op, k, [&] {
#if FPB_COMP
                    if (lib >= 0) {
                        comp_mut_next(lib);
                        (void)comp_round(lib, cop_of(op));
                        return;
                    }
#endif
                    mutate(p, which);
                    for (int i = 0; i < P; ++i) {
                        const fxr r_ = f(p.z0 + i * p.stride, which == 1 ? &p.b[i] : &p.a[i], p.leps[i]);
                        asm volatile("" ::"r"(r_.e) : "memory");
                    }
                });
            }
        }
    }
}

// check: v4 against v3 on every slot of the pools and one fresh set (the same bits: the port changed only names)
int check(const std::vector<int64_t> &ks) {
    Pool p;
    long calls = 0, differ = 0;
    std::vector<uint64_t> z3, z4;
    for (int64_t k : ks)
        for (Op op : op_order) {
            if (!want_list("OPS", op_name[op])) continue;
            const Row *r4 = nullptr, *r3 = nullptr;
            for (const Row &r : ROWS)
                if (r.op == op && linked(r) && k <= r.kmax) (r.s[1] == '4' ? r4 : r3) = &r;
            if (!r4 || !r3) continue;
            for (int pass = 0; pass < 2; ++pass) {
                make(p, op, k);
                if (pass) mutate(p, which_of(op));
                for (int i = 0; i < P; ++i) {
                    z3.assign(size_t(4 * k + 8), 0);
                    z4.assign(size_t(4 * k + 8), 0);
                    const fx *x = which_of(op) == 1 ? &p.b[i] : &p.a[i];
                    const fxr a = binop(op) ? fn2_at(*r3, k)(z3.data(), &p.a[i], &p.b[i], p.leps[i]) : fn_at(*r3, k)(z3.data(), x, p.leps[i]);
                    const fxr b = binop(op) ? fn2_at(*r4, k)(z4.data(), &p.a[i], &p.b[i], p.leps[i]) : fn_at(*r4, k)(z4.data(), x, p.leps[i]);
                    ++calls;
                    if (a.e != b.e || a.ns != b.ns || z3 != z4) {
                        if (++differ <= 10) std::fprintf(stderr, "differ: %s k %lld slot %d\n", op_name[op], (long long)k, i);
                    }
                }
            }
        }
    std::printf("fpbench check: %ld calls, %ld differ\n", calls, differ);
    return differ ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2 || (strcmp(argv[1], "time") && strcmp(argv[1], "check"))) {
        std::fprintf(stderr, "usage: fpbench time|check [k ...]\n");
        return 2;
    }
    std::vector<int64_t> ks;
    for (int i = 2; i < argc; ++i) ks.push_back(atoll(argv[i]));
    const int64_t kmax = std::min<int64_t>(std::max<int64_t>(atoll(env_or("KMAX", "512")), 1), int64_t(1) << 22);
    const int64_t kmin = atoll(env_or("KMIN", "1"));
    if (ks.empty()) {   // the fp grid: every k to 16, then 1/16 octave to 512, and 230; above 512 to KMAX (default 512)
        for (int64_t k = 1; k <= 16; ++k) ks.push_back(k);
        for (int i = 0;; ++i) {
            const int64_t k = int64_t(std::lround(16.0 * std::exp2(double(i) / 16.0)));
            if (k > kmax) break;
            ks.push_back(k);
        }
        ks.push_back(230);
        std::sort(ks.begin(), ks.end());
        ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
        ks.erase(std::remove_if(ks.begin(), ks.end(), [&](int64_t k) { return k > kmax || k < kmin; }), ks.end());
    }
    for (int64_t k : ks)
        if (k < 1 || k > (int64_t(1) << 22)) return 2;
    if (!strcmp(argv[1], "check")) return check(ks);
    if (const char *v = getenv("BEST")) g_best = std::max(1, atoi(v));
    if (const char *v = getenv("WARM")) g_warm = std::max(0, atoi(v));
    if (const char *v = getenv("ROUNDS")) g_rounds = std::max(1, atoi(v));
    if (const char *v = getenv("TMIN")) g_tmin = std::max(1.0, atof(v));
    if (const char *v = getenv("BH_SEED")) g_shuf = strtoull(v, nullptr, 10) | 1;
    bool hot = want_list("MODES", "hot"), cold = want_list("MODES", "cold");
    g_ram_budget = strtoull(env_or("BH_RAM_BUDGET", "0"), nullptr, 10);
    g_comp_kmax = atoll(env_or("CKMAX", "512"));
    g_sets = atoi(env_or("MUTSETS", "4096"));
    if (g_sets < 2 || (g_sets & (g_sets - 1))) return 2;
    {   // the region (address space; pages commit on demand) and, under bh's --cpuset, a team on BH_CPUS in rank order
        sbn4::region_options o;
        o.bytes = uint64_t(16) << 30;
        std::vector<int> cpus;
        const unsigned threads = unsigned(atoi(env_or("BH_THREADS", "1")));
        for (const char *c = env_or("BH_CPUS", ""); *c;) {
            char *e;
            const long v = strtol(c, &e, 10);
            if (e == c) break;
            cpus.push_back(int(v));
            c = *e == ',' ? e + 1 : e;
        }
        if (threads > 1 && cpus.size() >= threads) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            if (sched_setaffinity(0, sizeof self, &self) != 0) return 5;
            o.team.cpus = cpus.data();
            o.team.width = threads;
            g_width = threads;
            std::snprintf(g_hot_mode, sizeof g_hot_mode, "hot-w%u", threads);
            cold = false;
        }
        if (!g_reg.create(o).ok()) return 5;
    }
    calib_tsc();
    if (cold) evict_setup();
    std::printf("{\"t\":\"run\",\"bench\":\"v4fp\",\"harness\":\"v4-fpbench-2\",\"timer\":\"aperf\",\"evict\":\"thp\",\"dims\":[\"k\"],"
                "\"units\":{\"cyc/limb\":\"cyc/k\",\"ns\":\"ns\",\"us\":\"ns/1000\",\"ms\":\"ns/1000000\"},\"facts\":{\"fp_method\":{\"kind\":\"cat\",\"desc\":\"the fp route's method "
                "(api/fp.hpp)\"},\"algorithm\":{\"kind\":\"cat\",\"desc\":\"the integer product's algorithm\"},\"workers\":{\"kind\":"
                "\"num\",\"desc\":\"team ranks the product uses\"}},\"modes\":{\"%s\":\"d6bench hotm: back-to-back calls over 32 "
                "slots (above 512 limbs max(2, 16384 / k)) with fresh top limbs every round (%d sets), best of %d batches, APERF cycles "
                "per call; v4 fmul / fsqr above 200 limbs by the exec entries (api/fp.hpp) on the process's region%s\","
                "\"cold\":\"d6bench cold: eviction (128 KB code, 96 KB data) before every call, median of %d samples, APERF "
                "cycles\"},\"floor\":{\"cold\":{\"*\":\"nop\"}}}\n", g_hot_mode, g_sets, g_best,
                g_width > 1 ? " and its team (BH_CPUS)" : "", 32 * g_rounds);
    Pool p;
    std::vector<std::pair<int64_t, Op>> units;
    for (int64_t k : ks)
        for (Op op : op_order)
            if (want_list("OPS", op_name[op])) units.push_back({k, op});
    shuffle(units);
    for (auto [k, op] : units)
        if (g_width == 1 || k >= 768) time_op(p, op, k, hot, cold);   // a team only above the products' serial range
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
