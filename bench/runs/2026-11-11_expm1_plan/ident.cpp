// R1b bit-identity probe (README.md here): one line per point, "route fn k e .. top .. sg .. n .. : hash". Linked once
// against e5addd86's archive (with that tree's headers) and once against the new one; cmp.py compares the two outputs.
//   api   sbn4::fp::f (a region's exec: the inline S kernel, the S kernel, the plans) for every fp function with an S kernel
//         and a plan: exp, expm1, sinh, cosh, tanh, asinh, acosh, atanh, log, log1p, sin, cos, tan, atan, asin, acos,
//         atan2, cbrt, root (n = 5), pow, inv, div, sqrt, rsqrt;
//   plan  query, then execute in a frame of exactly the quote (exp, expm1: plan::fp_exp_*; the six hyperbolic functions:
//         plan::fp_hyp_*);
//   S     core::fp::exp / expm1 directly (within the tier).
// k: 1 .. 16, the 1/16-octave grid to 512, every k 376 .. 392, 400 .. 504 in steps of 8, 505 .. 512. The arguments: x.e
// from 1 down past the tiny thresholds (0, -1, -2, -k/8, -k/4, -k/3 - 2 .. -k/3 + 2, -(511 - k) .. -(513 - k), -k/2, -k,
// -2k - 3), top limbs with and without the top bit, both signs, 1 and k + 1 limbs.
// The gap: an expm1 call of k <= 512 outside the S kernel's tier (a non-tiny |x| < 1 whose exp on the grid takes more than
// 512 limbs), directly or as sinh's or tanh's piece. The old library's plan ran the S kernel there (SIGSEGV), so on the
// old archive (argument "old") those points run in a forked child (5 s at most, not dumpable) and print "GAP <signal | status |
// returned>"; on the new one they print
// "GAP ok|BAD" (the gates' references: exp_ref.hpp for expm1, hyp_checks.hpp for sinh / tanh) and the hash.
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "plan/fexp.hpp"
#include "plan/fhyp.hpp"
#include "region/region.hpp"
#include "support/exp_ref.hpp"
#include "support/gate.hpp"
#include "support/hyp_checks.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <csignal>
#include <string>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace sbn4;
using fp::fx;
using fp::fxr;
using fp::limb;
namespace cf = sbn4::core::fp;
namespace pl = sbn4::plan;

namespace {
uint64_t S = 0x243f6a8885a308d3ull;
limb rnd() { S ^= S << 13; S ^= S >> 7; S ^= S << 17; return S; }
uint64_t h64(const limb *z, int64_t n, fxr r) {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](uint64_t v) { for (int i = 0; i < 8; ++i) { h ^= (v >> (8 * i)) & 0xff; h *= 0x100000001b3ull; } };
    mix(uint64_t(r.e)), mix(r.ns);
    for (int64_t i = 0; i < n; ++i) mix(z[i]);
    return h;
}
bool old_lib = false;
const exec *E = nullptr;
uint8_t *mem = nullptr;
constexpr size_t mem_n = size_t(1) << 30;
std::vector<limb> Z(1 << 16);

enum F { EXP, EXPM1, SINH, COSH, TANH, ASINH, ACOSH, ATANH, LOG, LOG1P, SIN, COS, TAN, ATAN, ASIN, ACOS, ATAN2, CBRT, ROOT,
         POW, INV, DIV, SQRT, RSQRT, NF };
const char *names[] = {"exp", "expm1", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "log", "log1p", "sin", "cos", "tan",
                       "atan", "asin", "acos", "atan2", "cbrt", "root", "pow", "inv", "div", "sqrt", "rsqrt"};

// expm1's S tier (both trees: format.hpp only)
bool s_tier_m1(const fx &x, int64_t l) {
    return fp::expm1_need(x, l) <= 512 && (fp::exp_need(x, l) <= 512 || fp::expm1_tiny(x, l));
}
// the gap: expm1 of x at leps l, or sinh's / tanh's expm1 piece (plan/fhyp.cpp sinh_run, tanh_run)
bool gap_of(F f, const fx &x, int64_t l) {
    if (f == EXPM1) return fp::expm1_need(x, l) <= 512 && !s_tier_m1(x, l);
    if ((f != SINH && f != TANH) || x.e >= 1) return false;
    const int64_t n = fp::len(x.ns), L2 = (l - 2) >> 6, k = (f == SINH ? fp::sinh_top(x) : fp::tanh_top(x)) - L2;
    if (k <= 0 || !n) return false;
    const limb top = x.d[n - 1], next = n > 1 ? x.d[n - 2] : 0;
    limb t2[2] = {(top << 1) | (next >> 63), top >> 63};
    const fx a = f == SINH ? fx{x.d, x.e, uint64_t(n)} : t2[1] ? fx{t2, x.e + 1, 2} : fx{t2, x.e, 1};
    const int64_t kk = f == SINH ? fp::expm1_top(a) - (L2 - 2) : k + 3;
    return kk <= 512 && !s_tier_m1(a, 64 * (fp::expm1_top(a) - kk) + 2);
}

int64_t top_of(F f, const fx &x, const fx &y) {
    const int64_t l0 = -64 * 4000000;   // (need at a fine grid, then the top)
    switch (f) {
    case EXP: return fp::exp_top(x);
    case EXPM1: return fp::expm1_top(x);
    case SINH: return fp::sinh_top(x);
    case COSH: return fp::cosh_top(x);
    case TANH: return fp::tanh_top(x);
    case ASINH: return fp::asinh_top(x);
    case ACOSH: return fp::acosh_top(x);
    case ATANH: return fp::atanh_top(x);
    case LOG: return fp::log_top(x);
    case LOG1P: return fp::log1p_top(x);
    case SIN: return fp::sin_top(x);
    case COS: return fp::cos_top(x);
    case TAN: { int64_t lz = 0; return sbn4_fp_tan_top(&x, &lz); }
    case ATAN: return fp::atan_top(x);
    case ASIN: return fp::asin_top(x);
    case ACOS: return fp::acos_top(x);
    case ATAN2: return fp::atan2_top(y, x);
    case CBRT: return fp::cbrt_need(x, l0) + ((l0 - 2) >> 6);
    case ROOT: return fp::root_top(x, 5);
    case POW: return fp::pow_top(x, y);
    case INV: return fp::inv_need(x, l0) + ((l0 - 2) >> 6);
    case DIV: return fp::div_need(y, x, l0) + ((l0 - 2) >> 6);
    case SQRT: return fp::sqrt_need(x, l0) + ((l0 - 2) >> 6);
    default: return fp::rsqrt_need(x, l0) + ((l0 - 2) >> 6);
    }
}
status call_api(F f, fxr &r, limb *z, const fx &x, const fx &y, int64_t l) {
    const exec &e = *E;
    switch (f) {
    case EXP: return fp::exp(e, r, z, x, l);
    case EXPM1: return fp::expm1(e, r, z, x, l);
    case SINH: return fp::sinh(e, r, z, x, l);
    case COSH: return fp::cosh(e, r, z, x, l);
    case TANH: return fp::tanh(e, r, z, x, l);
    case ASINH: return fp::asinh(e, r, z, x, l);
    case ACOSH: return fp::acosh(e, r, z, x, l);
    case ATANH: return fp::atanh(e, r, z, x, l);
    case LOG: return fp::log(e, r, z, x, l);
    case LOG1P: return fp::log1p(e, r, z, x, l);
    case SIN: return fp::sin(e, r, z, x, l);
    case COS: return fp::cos(e, r, z, x, l);
    case TAN: return fp::tan(e, r, z, x, l);
    case ATAN: return fp::atan(e, r, z, x, l);
    case ASIN: return fp::asin(e, r, z, x, l);
    case ACOS: return fp::acos(e, r, z, x, l);
    case ATAN2: return fp::atan2(e, r, z, y, x, l);
    case CBRT: return fp::cbrt(e, r, z, x, l);
    case ROOT: return fp::root(e, r, z, x, 5, l);
    case POW: return fp::pow(e, r, z, x, y, l);
    case INV: return fp::inv(e, r, z, x, l);
    case DIV: return fp::div(e, r, z, y, x, l);
    case SQRT: return fp::sqrt(e, r, z, x, l);
    default: return fp::rsqrt(e, r, z, x, l);
    }
}
// query + execute in a frame of exactly the quote (exp, expm1, hyperbolic); false where the function has no such route
bool call_plan(F f, fxr &r, limb *z, const fx &x, int64_t l, uint64_t &frame) {
    if (f == EXP || f == EXPM1) {
        const bool m1 = f == EXPM1;
        const int64_t k = m1 ? fp::expm1_need(x, l) : fp::exp_need(x, l);
        if (k <= 0) return false;
        pl::fp_exp_plan p;
        if (!pl::fp_exp_query(k, m1, {0, 1}, p).ok() || p.frame_bytes > mem_n) return false;
        frame = p.frame_bytes;
        sbn4::frame fr(mem + mem_n - p.frame_bytes, p.frame_bytes);
        r = pl::fp_exp_execute(p, exec{fr}, z, x);
        return true;
    }
    if (f < SINH || f > ATANH) return false;
    const pl::fp_hyp_fn fn = pl::fp_hyp_fn(int(f) - int(SINH));
    const fx y{};
    const int64_t k = top_of(f, x, y) - ((l - 2) >> 6);
    if (k <= 0 || k > pl::fp_hyp_kmax()) return false;
    pl::fp_hyp_plan p;
    if (!pl::fp_hyp_query(k, fn, {0, 1}, p).ok() || p.frame_bytes > mem_n) return false;
    frame = p.frame_bytes;
    sbn4::frame fr(mem + mem_n - p.frame_bytes, p.frame_bytes);
    r = pl::fp_hyp_execute(p, exec{fr}, z, x);
    return true;
}
// the gap's decision on the new library: the gates' references
bool ref_ok(F f, const fx &x, const fxr &r, const limb *z, int64_t l) {
    if (f == EXPM1) {
        std::vector<expref::dyadic> terms, errs;
        expref::exp_terms(true, x, l, terms, errs);
        double ratio = 0;
        return expref::sum_within(z, fp::len(r.ns), r.ns & fp::sign_bit, 64 * ((l - 2) >> 6), terms, errs, l, &ratio);
    }
    return hypchk::value_ok(f == SINH ? hypchk::SINH : hypchk::TANH, x, fx{z, r.e, r.ns}, l);
}

unsigned points = 0, gaps = 0;
std::vector<limb> xd(1 << 14), yd(1 << 14), wd(1 << 14);
void run(const char *route, F f, int64_t k, int64_t ex, int tp, int sg, int64_t nx) {
    for (int64_t i = 0; i < nx; ++i) xd[size_t(i)] = rnd();
    limb &top = xd[size_t(nx - 1)];
    top = tp ? top | limb(1) << 63 : (top >> 2) | limb(1) << 62;
    fx x{xd.data(), ex, uint64_t(nx) | (sg < 0 ? fp::sign_bit : 0)}, y{};
    switch (f) {
    case ASIN: case ACOS: case ATANH: if (ex > 0) return; break;
    case ACOSH: if (ex < 1 || sg < 0) return; break;
    case LOG: case CBRT: case ROOT: case SQRT: case RSQRT: case POW:
        if (sg < 0) return;
        break;
    case LOG1P: if (sg < 0 && ex >= 1) return; break;
    default: break;
    }
    if (f == LOG && ex <= 0) {   // 1 + t, t's top limb at B^(ex - 1): x = 1, -ex zero limbs, then nx limbs
        const int64_t n = 1 + -ex + nx;
        if (n > int64_t(wd.size())) return;
        for (int64_t i = 0; i < n; ++i) wd[size_t(i)] = i < nx ? xd[size_t(i)] : 0;
        wd[size_t(n - 1)] = 1;
        x = fx{wd.data(), 1, uint64_t(n)};
    }
    if (f == ATAN2) {   // y of nx limbs at ex, x in [1/2, 1) of k + 1 limbs (its sign the case's)
        for (int64_t i = 0; i < nx; ++i) yd[size_t(i)] = xd[size_t(i)];
        y = fx{yd.data(), ex, uint64_t(nx)};
        for (int64_t i = 0; i <= k; ++i) wd[size_t(i)] = rnd();
        wd[size_t(k)] |= limb(1) << 63;
        x = fx{wd.data(), 0, uint64_t(k + 1) | (sg < 0 ? fp::sign_bit : 0)};
    }
    if (f == DIV) {   // a = y in [1/2, 1) of k + 1 limbs
        for (int64_t i = 0; i <= k; ++i) yd[size_t(i)] = rnd();
        yd[size_t(k)] |= limb(1) << 63;
        y = fx{yd.data(), 0, uint64_t(k + 1)};
    }
    static limb ypow[2];
    if (f == POW) {   // y = 2.5 or -1.25 (tp)
        ypow[0] = tp ? limb(1) << 62 : limb(1) << 63, ypow[1] = tp ? 1 : 2;
        y = fx{ypow, 1, 2 | (tp ? fp::sign_bit : 0)};
        if (ex > 2 || ex < -40) return;
    }
    if ((f == EXP || f == EXPM1 || f == SINH || f == COSH) && ex >= 1) xd[size_t(nx - 1)] = 1 + rnd() % 40;
    const int64_t T = top_of(f, x, y);
    if (T < -(int64_t(1) << 54) || T > (int64_t(1) << 54)) return;   // (the format's |leps| <= 2^61)
    const int64_t l = 64 * (T - k) + 2;
    const bool rp = route[0] == 'p', rs = route[0] == 'S';
    const bool gap = gap_of(f, x, l);
    char head[192];
    std::snprintf(head, sizeof head, "%s %s k %lld e %lld top %d sg %d n %lld", route, names[f], (long long)k, (long long)ex, tp,
                  sg, (long long)nx);
    if (rs) {
        if (f != EXP && f != EXPM1) return;
        if (f == EXP ? fp::exp_need(x, l) > 512 : !s_tier_m1(x, l)) return;
    }
    auto exec_point = [&](fxr &r, uint64_t &frame) -> bool {
        std::memset(Z.data(), 0, size_t(4 * k + 64) * 8);
        if (rs) return r = f == EXP ? cf::exp(Z.data(), x, l) : cf::expm1(Z.data(), x, l), true;
        if (rp) return call_plan(f, r, Z.data(), x, l, frame);
        return call_api(f, r, Z.data(), x, y, l).ok();
    };
    if (gap && old_lib) {   // the old library runs the S kernel past its tier here: in a child, 5 s at most
        fflush(stdout);
        const pid_t p = fork();
        if (!p) {   // (not dumpable: no core dump at all, the host pipes them to systemd-coredump and its launcher)
            prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
            const rlimit none{0, 0};
            setrlimit(RLIMIT_CORE, &none);
            alarm(5);
            fxr r{};
            uint64_t fb = 0;
            _exit(exec_point(r, fb) ? 0 : 3);
        }
        int st = 0;
        waitpid(p, &st, 0);
        ++points, ++gaps;
        if (WIFSIGNALED(st)) std::printf("%s : GAP %s\n", head, sigabbrev_np(WTERMSIG(st)));
        else std::printf("%s : GAP %s\n", head, WEXITSTATUS(st) ? "status" : "returned");
        return;
    }
    fxr r{0, 0};
    uint64_t frame = 0;
    if (!exec_point(r, frame)) {
        if (rp && !gap) return;   // (no plan route for this function)
        ++points;
        std::printf("%s : %sstatus\n", head, gap ? "GAP " : "");
        return;
    }
    ++points;
    if (gap) {
        ++gaps;
        std::printf("%s : GAP %s %016llx\n", head, ref_ok(f, x, r, Z.data(), l) ? "ok" : "BAD",
                    (unsigned long long)h64(Z.data(), fp::len(r.ns), r));
        return;
    }
    std::printf("%s : %016llx\n", head, (unsigned long long)h64(Z.data(), fp::len(r.ns), r));
}
}  // namespace

int main(int argc, char **argv) {
    old_lib = argc > 1 && !std::strcmp(argv[1], "old");
    region reg;
    region_options o;
    o.bytes = uint64_t(1) << 32;
    if (!reg.create(o).ok()) return 2;
    expref::exp_ref_region = &reg;
    const exec e = reg.exec();
    E = &e;
    mem = static_cast<uint8_t *>(mmap(nullptr, mem_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (mem == MAP_FAILED) return 2;
    std::vector<int64_t> ks;
    for (int64_t k = 1; k <= 16; ++k) ks.push_back(k);
    for (int i = 1; i <= 80; ++i) {
        const int64_t k = int64_t(16 * std::exp2(i / 16.0) + 0.5);
        if (k > 512) break;
        if (k > ks.back()) ks.push_back(k);
    }
    for (int64_t k = 376; k <= 392; ++k) ks.push_back(k);
    for (int64_t k = 400; k <= 504; k += 8) ks.push_back(k);
    for (int64_t k = 505; k <= 512; ++k) ks.push_back(k);
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    for (int64_t k : ks) {
        std::vector<int64_t> es = {1, 0, -1, -2, -(k / 8), -(k / 4), -(k / 2), -k, -2 * k - 3};
        for (int64_t d = -2; d <= 2; ++d) es.push_back(-(k / 3) + d);
        for (int64_t d = 511; d <= 513; ++d) es.push_back(-(d - k));
        std::sort(es.begin(), es.end());
        es.erase(std::unique(es.begin(), es.end()), es.end());
        for (int f = 0; f < NF; ++f)
            for (int64_t ex : es) {
                if (ex > 1) continue;
                for (int tp = 0; tp < 2; ++tp)
                    for (int sg : {1, -1})
                        for (int64_t nx : {int64_t(1), k + 1}) {
                            run("api", F(f), k, ex, tp, sg, nx);
                            if (F(f) <= ATANH) run("plan", F(f), k, ex, tp, sg, nx);
                            if (F(f) <= EXPM1) run("S", F(f), k, ex, tp, sg, nx);
                        }
            }
    }
    std::fprintf(stderr, "%u points, %u in the gap\n", points, gaps);
}
