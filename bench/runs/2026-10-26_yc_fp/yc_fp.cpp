// SPDX-License-Identifier: LGPL-3.0-or-later
// Research adapter: y-cruncher 0.8.7.9547 (24-ZN5 ~ Komari, sha256 828c5e5a...bb23) BigFloat reciprocal, division,
// inverse square root and multiplication as fpbench rows (bench/ndjson/fpb_ext.h), called in-process through the pinned
// binary's own entries: fpbench runs inside y-cruncher's process (launcher.py and its gdb script), so y-cruncher and
// libsbn v4 are timed by the same loops on the same operands. No y-cruncher kernels or implementation source are
// included here; only entry addresses and argument layouts, read from the binary by the earlier adapters (libsbn_v3
// experiments bench/refs/yc_divrem.cpp and bench/probes/yc_newton_2026-09-09/helper.c;
// bench/runs/2026-10-21_yc_mul/yc_mul.cpp).
//
// Each timed call is one complete operation at k words of precision (k = the operand's limbs, fpbench's result limbs):
// the entry's plan constructor and its run (warm_engine_fresh_call: y-cruncher's root tables were built before the
// helper takes over, as v4's PQ16/NTT48 tables are static data); the math pool (ctx[5], ctx[6]), the work span and the
// output are allocated outside the timer by fpb_ext_prepare, which also checks y-cruncher's result on two slots against
// v4's within 2^(leps + 6) (v4 claims 2^leps, y-cruncher a few units of its k-th word). fsqrt is not an entry of
// y-cruncher's: the row is x times its inverse square root at precision k (BigFloat multiply), y-cruncher's own way to
// a square root.
#include "../../ndjson/fpb_ext.h"
#include "api/fp.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <sched.h>
#include <unistd.h>
#include <vector>

namespace {

using U = uint64_t;
using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;

// BigFloat: data, length, exponent (words: the value is sum data[i] B^(exponent + i)), sign byte, storage, capacity.
struct BF {
    U *data;
    U n;
    int64_t exponent;
    U positive;
    U *storage;
    U capacity;
    U spare[10];
};
struct Span {
    U *data;
    U n;
};
using Ctor = void (*)(U *plan, U workers, U precision);
using Unary = void (*)(const U *plan, void *, const U *ctx, U precision, BF *out, const BF *x, Span work);
using Divide = void (*)(const U *plan, void *, const U *ctx, U precision, BF *out, const BF *a, const BF *b, Span work);
using Multiply = void (*)(BF *out, const U *ctx, U precision, const BF *a, const BF *b);
// The entries: reciprocal, division, BigFloat inverse square root (constructor, run), BigFloat multiply; each plan's
// output words, work words and math-pool bytes at these indices.
constexpr uintptr_t inv_ctor = 0xa7e6f0, inv_run = 0xa7e800, div_ctor = 0x519f40, div_run = 0x51a0e0, rsq_ctor = 0x6bc220,
                    rsq_run = 0x6bc380, mul_run = 0x481b50;
constexpr unsigned inv_at = 7, div_at = 18, rsq_at = 5;
enum { INV = 0, DIV = 1, SQRT = 2, RSQRT = 3, MUL = 6 };   // fpbench's Op

U g_ctx[16];
// Page-aligned word buffers, as the earlier adapters' mmap'd ones: y-cruncher cuts its buffers to its own alignment,
// and a 16-byte aligned std::vector failed by the address it happened to get ("BufferTooSmallException ...
// cut_from_bottom").
struct Words {
    U *p = nullptr;
    size_t n = 0;
    U *data() { return p; }
    void grow(size_t words) {
        if (words <= n) return;
        std::free(p);
        n = (words * 8 + 4095) / 4096 * 512;
        p = static_cast<U *>(std::aligned_alloc(4096, n * 8));
    }
    void clear() { std::memset(p, 0, n * 8); }
};
Words g_out, g_out2, g_work;
void *g_math = nullptr;
size_t g_math_bytes = 0;
U g_ww = 0, g_ow = 0;   // the current point's work and output words (its plan's)

BF in(const fx *x) { return {const_cast<U *>(x->d), x->ns, x->e - int64_t(x->ns), 1, const_cast<U *>(x->d), x->ns, {}}; }
BF out(Words &v, U capacity) { return {v.data(), 0, 0, 1, v.data(), capacity, {}}; }
fxr res(const BF &r) { return {r.exponent + int64_t(r.n), r.n}; }

// The operations at precision k = the operand's limbs, each result a BigFloat in g_out.
BF bf_inv(const fx *b) {
    alignas(128) U plan[32] = {};
    reinterpret_cast<Ctor>(inv_ctor)(plan, g_ctx[0], b->ns);
    const BF d = in(b);
    BF r = out(g_out, g_ow);
    reinterpret_cast<Unary>(inv_run)(plan, nullptr, g_ctx, b->ns, &r, &d, {g_work.data(), g_ww});
    return r;
}
BF bf_div(const fx *a, const fx *b) {
    alignas(128) U plan[32] = {};
    reinterpret_cast<Ctor>(div_ctor)(plan, g_ctx[0], b->ns);
    const BF x = in(a), d = in(b);
    BF r = out(g_out, g_ow);
    reinterpret_cast<Divide>(div_run)(plan, nullptr, g_ctx, b->ns, &r, &x, &d, {g_work.data(), g_ww});
    return r;
}
BF bf_rsqrt(Words &o, const fx *x) {
    alignas(128) U plan[32] = {};
    reinterpret_cast<Ctor>(rsq_ctor)(plan, g_ctx[0], x->ns);
    const BF v = in(x);
    BF r = out(o, g_ow);
    reinterpret_cast<Unary>(rsq_run)(plan, nullptr, g_ctx, x->ns, &r, &v, {g_work.data(), g_ww});
    return r;
}
BF bf_sqrt(const fx *x) {   // x / sqrt(x) at precision k
    const BF y = bf_rsqrt(g_out2, x), v = in(x);
    BF r = out(g_out, 2 * x->ns + 8);
    reinterpret_cast<Multiply>(mul_run)(&r, g_ctx, x->ns, &v, &y);
    return r;
}
BF bf_mul(const fx *a, const fx *b) {
    const BF x = in(a), y = in(b);
    BF r = out(g_out, a->ns + b->ns + 8);
    reinterpret_cast<Multiply>(mul_run)(&r, g_ctx, a->ns, &x, &y);
    return r;
}
fxr yc_inv(limb *, const fx *b, int64_t) { return res(bf_inv(b)); }
fxr yc_div(limb *, const fx *a, const fx *b, int64_t) { return res(bf_div(a, b)); }
fxr yc_rsqrt(limb *, const fx *x, int64_t) { return res(bf_rsqrt(g_out, x)); }
fxr yc_sqrt(limb *, const fx *x, int64_t) { return res(bf_sqrt(x)); }
fxr yc_mul(limb *, const fx *a, const fx *b, int64_t) { return res(bf_mul(a, b)); }

const fpb_ext_row g_rows[] = {
    {"yc", "yc", "0.8.7.9547-zn5", "828c5e5ac08b610e", INV, yc_inv, nullptr, int64_t(1) << 22},
    {"yc", "yc", "0.8.7.9547-zn5", "828c5e5ac08b610e", DIV, nullptr, yc_div, int64_t(1) << 22},
    {"yc", "yc", "0.8.7.9547-zn5", "828c5e5ac08b610e", RSQRT, yc_rsqrt, nullptr, int64_t(1) << 22},
    {"yc", "yc", "0.8.7.9547-zn5-rsqrt-mul", "828c5e5ac08b610e", SQRT, yc_sqrt, nullptr, int64_t(1) << 22},
    {"yc", "yc", "0.8.7.9547-zn5", "828c5e5ac08b610e", MUL, nullptr, yc_mul, int64_t(1) << 22},
};

// The math-pool bytes of y-cruncher's multiplier for a product of `words` words (the list at 0x129bde0: pairs of
// [maximum words, object]; the object's plan maker, vtable slot 12), as the divrem and mul adapters size it.
size_t multiply_space(U words) {
    const U *list = reinterpret_cast<const U *>(0x129bde0), *object = nullptr;
    for (const U *p = reinterpret_cast<const U *>(list[0]); p < reinterpret_cast<const U *>(list[1]); p += 2)
        if (words <= p[0]) {
            object = reinterpret_cast<const U *>(p[1]);
            break;
        }
    if (!object) return SIZE_MAX;
    alignas(128) U plan[128] = {};
    using Make = void (*)(const U *, U *, U, U);
    reinterpret_cast<Make>(reinterpret_cast<const U *>(object[0])[12])(object, plan, g_ctx[0], words);
    return 2 * plan[3] + plan[4];
}

// The word of a value at absolute position j (B^j).
U word_bf(const BF &r, int64_t j) {
    j -= r.exponent;
    return j >= 0 && U(j) < r.n ? r.data[j] : 0;
}
U word_fx(const limb *z, fxr r, int64_t j) {
    j -= r.e - int64_t(r.ns);
    return j >= 0 && U(j) < r.ns ? z[j] : 0;
}

sbn4::region g_reg;
std::vector<limb> g_z;

// v4's result of slot i (the exec entries of api/fp.hpp, as fpbench's v4 rows above the inline range).
fxr v4_of(int op, const fx &a, const fx &b, int64_t leps) {
    fxr r{};
    const sbn4::exec e = g_reg.exec();
    const sbn4::status s = op == INV ? sbn4::fp::inv(e, r, g_z.data(), b, leps)
                         : op == DIV ? sbn4::fp::div(e, r, g_z.data(), a, b, leps)
                         : op == RSQRT ? sbn4::fp::rsqrt(e, r, g_z.data(), a, leps)
                         : op == SQRT ? sbn4::fp::sqrt(e, r, g_z.data(), a, leps)
                                      : sbn4::fp::mul(e, r, g_z.data(), a, b, leps);
    if (!s.ok()) std::abort();
    return r;
}

}  // namespace

extern "C" const fpb_ext_row *fpb_ext_rows(int *count) {
    *count = int(sizeof g_rows / sizeof g_rows[0]);
    return g_rows;
}

extern "C" bool fpb_ext_prepare(int op, int64_t k, const fx *a, const fx *b, const int64_t *leps, int slots, char *why,
                                size_t why_bytes) {
    // the plan's sizes at precision k, the multiply's around its product (the registry is not monotone in the size)
    alignas(128) U plan[32] = {};
    U ow = 0, ww = 0, math = 0;
    if (op == INV || op == DIV || op == RSQRT || op == SQRT) {
        const unsigned at = op == INV ? inv_at : op == DIV ? div_at : rsq_at;
        reinterpret_cast<Ctor>(op == INV ? inv_ctor : op == DIV ? div_ctor : rsq_ctor)(plan, g_ctx[0], U(k));
        ow = plan[at], ww = plan[at + 1], math = plan[at + 2];
    }
    if (op == SQRT || op == MUL)
        for (U w = 2 * U(k) > 4 ? 2 * U(k) - 2 : 1; w <= 2 * U(k) + 8; ++w) math = std::max<U>(math, multiply_space(w));
    if (math == SIZE_MAX) {
        std::snprintf(why, why_bytes, "y-cruncher: no multiplier for %lld words", (long long)(2 * k));
        return false;
    }
    if (std::getenv("YC_FP_DEBUG"))
        std::fprintf(stderr, "yc_fp prepare: op %d k %lld ow %llu ww %llu math %llu\n", op, (long long)k, (unsigned long long)ow,
                     (unsigned long long)ww, (unsigned long long)math);
    g_ww = ww, g_ow = ow;
    const size_t outs = size_t(std::max<U>(ow, 2 * U(k) + 8) + 64);
    g_out.grow(outs), g_out2.grow(outs), g_work.grow(ww + 64);
    if (g_math_bytes < math + 4096) {
        std::free(g_math);
        g_math_bytes = (math + 4096 + 4095) & ~size_t(4095);
        g_math = std::aligned_alloc(4096, g_math_bytes);
    }
    std::memset(g_math, 0, g_math_bytes);
    g_work.clear(), g_out.clear(), g_out2.clear();
    g_ctx[5] = U(g_math), g_ctx[6] = g_math_bytes;
    // the check: two slots against v4
    if (g_z.size() < size_t(4 * k + 64)) g_z.assign(size_t(4 * k + 64), 0);
    for (int i = 0; i < slots && i < 2; ++i) {
        const fx &x = op == INV ? b[i] : a[i];
        const BF y = op == INV ? bf_inv(&x) : op == DIV ? bf_div(&a[i], &b[i]) : op == RSQRT ? bf_rsqrt(g_out, &x)
                   : op == SQRT ? bf_sqrt(&x) : bf_mul(&a[i], &b[i]);
        const fxr v = v4_of(op, a[i], b[i], leps[i]);
        // |y - v| < 2^(leps + 6) (v4 within 2^leps, y-cruncher within a few units of its k-th word): the difference over
        // the words from one below 2^leps's to one above both results, two's complement, then its magnitude
        const int64_t unit = leps[i] >= 0 ? leps[i] / 64 : -((-leps[i] + 63) / 64), lo = unit - 1;
        const int64_t top = std::max<int64_t>(v.e, y.exponent + int64_t(y.n)) + 1;
        std::vector<U> d;
        U borrow = 0;
        for (int64_t j = lo; j <= top; ++j) {
            const U p = word_bf(y, j), q = word_fx(g_z.data(), v, j);
            const __uint128_t t = __uint128_t(q) + borrow;
            d.push_back(p - U(t));
            borrow = __uint128_t(p) < t;
        }
        if (borrow) {   // negate
            U c = 1;
            for (U &w : d) {
                w = ~w + c;
                c = c && w == 0;
            }
        }
        const uint64_t bit = uint64_t(leps[i] - 64 * lo + 6);   // 2^(leps + 6) in the window's bits
        bool close = bit / 64 >= d.size() || d[bit / 64] < (U(1) << (bit % 64));
        for (size_t j = bit / 64 + 1; j < d.size(); ++j) close &= d[j] == 0;
        if (!close) {
            std::snprintf(why, why_bytes, "y-cruncher's result of slot %d off v4's by 2^(leps + 6) or more", i);
            std::fprintf(stderr, "yc_fp check: op %d k %lld slot %d: y-cruncher %llu words at B^%lld, v4 %llu at B^%lld\n",
                         op, (long long)k, i, (unsigned long long)y.n, (long long)y.exponent, (unsigned long long)v.ns,
                         (long long)(v.e - int64_t(v.ns)));
            std::_Exit(93);
        }
    }
    return true;
}

int fpbench_main(int, char **);   // fpbench.cpp's main (compiled with -Dmain=fpbench_main)

// Entered by the launcher's gdb script at y-cruncher's first raw multiply (0x730020), its context pointer the argument,
// after gdb detached: every thread of the process on this process's CPUs (bh's pin, inherited through gdb), stdout to
// YC_RESULT, then fpbench with the arguments in YC_ARGS (space separated).
extern "C" __attribute__((visibility("default"), noreturn)) void yc_fp_entry(const uint64_t *captured) {
    FILE *f = std::fopen("/proc/self/status", "r");
    char line[256];
    int tracer = -1;
    while (f && std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "TracerPid: %d", &tracer) == 1) break;
    if (f) std::fclose(f);
    if (tracer != 0) _exit(90);
    std::memcpy(g_ctx, captured, sizeof g_ctx);
    const char *td = std::getenv("YC_TD");
    if (!td || g_ctx[0] != std::strtoull(td, nullptr, 10)) _exit(91);
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof mask, &mask)) _exit(94);
    if (DIR *tasks = opendir("/proc/self/task")) {
        while (const dirent *e = readdir(tasks)) {
            const int tid = std::atoi(e->d_name);
            if (tid > 0 && sched_setaffinity(tid, sizeof mask, &mask)) _exit(94);
        }
        closedir(tasks);
    }
    if (!std::freopen(std::getenv("YC_RESULT"), "w", stdout)) _exit(92);
    sbn4::region_options o;
    o.bytes = uint64_t(16) << 30;
    if (!g_reg.create(o).ok()) _exit(95);
    if (const char *t = std::getenv("YC_FP_SELFTEST")) {   // y-cruncher's division alone at the listed precisions
        for (const char *c = t; *c;) {
            char *e;
            const long k = std::strtol(c, &e, 10);
            c = *e ? e + 1 : e;
            std::vector<U> A(size_t(k), 0x9e3779b97f4a7c15ull), B(size_t(k), 0x7f4a7c159e3779b9ull);
            A[size_t(k - 1)] |= U(1) << 63, B[size_t(k - 1)] |= U(1) << 63;
            const fx a{A.data(), 1, U(k)}, b{B.data(), 1, U(k)};
            int64_t leps[2] = {64 * (1 - k) + 2, 64 * (1 - k) + 2};
            const fx as[2] = {a, a}, bs[2] = {b, b};
            char why[256];
            std::fprintf(stderr, "selftest k %ld: ", k);
            const bool ok = fpb_ext_prepare(DIV, k, as, bs, leps, 2, why, sizeof why);
            for (int r = 0; r < 100; ++r) (void)yc_div(nullptr, &a, &b, 0);
            std::fprintf(stderr, "%s\n", ok ? "ok" : why);
        }
        _exit(0);
    }
    static char buf[4096];
    std::snprintf(buf, sizeof buf, "fpbench %s", std::getenv("YC_ARGS") ? std::getenv("YC_ARGS") : "time");
    char *argv[64];
    int argc = 0;
    for (char *s = std::strtok(buf, " "); s && argc < 63; s = std::strtok(nullptr, " ")) argv[argc++] = s;
    argv[argc] = nullptr;
    const int r = fpbench_main(argc, argv);
    std::fflush(stdout);
    _exit(r);
}
