// SPDX-License-Identifier: LGPL-3.0-or-later
// ballbench: the real balls' timer (bh NDJSON, harness v4-ballbench-4; roadmap phase 1 item 5, bench/runs/2026-11-06_ballbh;
// 2026-11-07 the wide slice and the tightness facts, contract 04 checks 04-4 and 04-8, bench/runs/2026-11-07_ballbh):
// ball/ball.hpp and ball/elem.hpp (series v4: lib libsbn, ver and code from V4_VER, V4_CODE) and, built with BALLB_ARB
// (config/bench.json comp_env: FLINT's include directory and libflint.a, MPFR and GMP named by BALLBENCH_COMP_INCLUDE,
// BALLBENCH_COMP_LINK; bench/ndjson/ballcomp.c, the only file that sees FLINT's headers), FLINT 3.7-dev's arb (series arb:
// lib flint/arb, ver 3.7-dev) on the same midpoints and radii, both at precision p = 64 k bits (x = k limbs).
//   ops (bh labels): badd bmul bdiv bsqrt, bexp bexpm1 blog blog1p bsin bcos btan batan basin bacos bsinh bcosh btanh
//     basinh bacosh batanh bcbrt (arb: arb_root_ui 3), bpow (x^y), batan2 (y, x), broot7 (x^(1/7): arb_root_ui 7);
//   the second dimension radius (bh's 2-D slice, --where radius=0|8|-32): 0 (exact), 8 (radius 2^(top - p + 8): the
//     midpoint's last 8 bits uncertain) or -32 (radius 2^(top - 32): the radius dominates, the midpoint is trimmed to
//     about 64 bits, contract 04's trim; against the exact slice at the same p its gain); RADII names them exact, rel, wide;
//   facts on v4's records: tight (the radius over the true error: the largest |f(x) - M| over the input balls' corners
//     and midpoints, f by the same ball operation 128 bits finer on exact inputs; contract 04 "半径紧度") and rad_bits (log2 of the radius in units of the last bit at p);
//   operands: k limbs in [1/2, 1) (add, mul, div: random signs), acosh's in [1, 2) (the units limb and k fraction limbs);
//     S distinct slots per round, S =
//     clamp(32768 / k, 32, 2048) (a round never repeats within a batch at small k: no branch history to learn);
//   hot: back-to-back calls over the S slots, one sizing round (reps = ceil(TMIN / its cycles)), WARM untimed batches,
//     the best of BEST batches of reps rounds; APERF core cycles per call (rdpru, lfence around), GHz from APERF / MPERF.
// usage: ballbench time [k ...] (default: 1 .. 16 and 16 2^(i / 16) to KMAX (512)); env OPS (bh labels), ROWS (v4, arb),
// RADII (exact, rel), KMIN, KMAX, BEST (3), WARM (1), TMIN (50000), BH_SEED (the order of the (op, k, radius) units).
#include "ball/elem.hpp"
#include "region/region.hpp"
#if BALLB_ARB
#include "ballcomp.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <x86intrin.h>

namespace {

namespace bl = sbn4::ball;
using bl::bx;
using bl::bxr;
using bl::fn;
using sbn4::fp::fx;
using limb = uint64_t;

enum Op { ADD, MUL, DIV, SQRT, FN0, POW = FN0 + bl::fn_count, ATAN2, ROOT7, NOPS };   // (= ballcomp.h's BC_*)
const char *op_label(int op) {
    static const char *b[] = {"badd", "bmul", "bdiv", "bsqrt"};
    static const char *f[bl::fn_count] = {"bexp",  "bexpm1", "blog",  "blog1p", "bsin",   "bcos",   "btan",   "batan", "basin",
                                          "bacos", "bsinh",  "bcosh", "btanh",  "basinh", "bacosh", "batanh", "bcbrt"};
    if (op < FN0) return b[op];
    if (op < POW) return f[op - FN0];
    return op == POW ? "bpow" : op == ATAN2 ? "batan2" : "broot7";
}

// ---- timing (fpbench's) ----
double tsc_ghz;
int g_best = 3, g_warm = 1;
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

uint64_t rs = 0x2545f4914f6cdd1dull;
uint64_t rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return rs;
}
volatile uint64_t g_sink;
sbn4::region g_reg;

void labels(const char *s, int op, int rk) {
    if (!strcmp(s, "v4"))
        std::printf("\"op\":\"%s\",\"lib\":\"libsbn\",\"ver\":\"%s\",\"code\":\"%s\"", op_label(op),
                    env_or("V4_VER", "v4-ball"), env_or("V4_CODE", "-"));
    else
        std::printf("\"op\":\"%s\",\"lib\":\"flint/arb\",\"ver\":\"3.7-dev\"", op_label(op));
    (void)rk;
}
// the radius slices: x2 0 exact, 8 the last 8 bits (2^(top - p + 8)), -32 wide (2^(top - 32): the midpoint trimmed)
constexpr int radius_x2[3] = {0, 8, -32};
const char *radius_name[3] = {"exact", "rel", "wide"};
void emit(const char *s, int op, int rk, int64_t k, double cyc, double ghz, long calls, const std::vector<double> &reps,
          double cost, const std::string &facts = {}) {
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"hot\",\"a\":{", s);
    labels(s, op, rk);
    std::printf("},\"x\":[%lld,%d],\"cyc\":%.3f,\"ghz\":%.4f,\"clk\":\"aperf\",\"k\":%ld,\"reps\":[", (long long)k, radius_x2[rk],
                cyc, ghz, calls);
    for (size_t i = 0; i < reps.size(); ++i) std::printf("%s%.2f", i ? "," : "", reps[i]);
    std::printf("],%s\"cost_s\":%.6f}\n", facts.c_str(), cost);
}
void emit_skip(const char *s, int op, int rk, int64_t k, const char *why) {
    std::printf("{\"t\":\"m\",\"s\":\"%s\",\"mode\":\"hot\",\"a\":{", s);
    labels(s, op, rk);
    std::printf("},\"x\":[%lld,%d],\"skip\":\"%s\"}\n", (long long)k, radius_x2[rk], why);
}

// one hot row: round() = one call per slot
template <class F> void hot_row(const char *s, int op, int rk, int64_t k, int S, F &&round, const std::string &facts = {}) {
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
        samples.push_back(double(t) / double(reps * S));
    }
    emit(s, op, rk, k, double(best) / double(reps * S), cal_ghz(c), reps * S, samples, cal_secs(c), facts);
}

// ---- the pool ----
struct Pool {
    int S = 0;
    std::vector<limb> d;
    std::vector<bx> a, b;
    std::vector<limb> z;
};
fx operand(limb *x, int64_t k, int op, bool second) {
    for (int64_t i = 0; i < k; ++i) x[i] = rnd();
    const bool acosh = op == FN0 + int(fn::acosh);
    if (acosh) {
        x[k] = 1;   // [1, 2): the units limb 1 above k fraction limbs (k + 1 limbs: one limb at e 1 is an integer)
        return fx{x, 1, uint64_t(k + 1)};
    }
    x[k - 1] |= limb(1) << 63;
    const bool sign = (op == ADD || op == MUL || op == DIV) && (rnd() & 1);
    (void)second;
    return fx{x, 0, uint64_t(k) | (sign ? sbn4::fp::sign_bit : 0)};
}
int64_t top_bits(const fx &x) { return 64 * x.e - __builtin_clzll(x.d[sbn4::fp::len(x.ns) - 1]); }
int64_t need(int op, const bx &a, const bx &b, int64_t p) {
    switch (op) {
    case ADD: return bl::add_need(a, b, p);
    case MUL: return bl::mul_need(a, b, p);
    case DIV: return bl::div_need(a, b, p);
    case SQRT: return bl::sqrt_need(a, p);
    case POW: return bl::pow_need(a, b, p);
    case ATAN2: return bl::atan2_need(a, b, p);
    case ROOT7: return bl::root_need(a, 7, p);
    default: return bl::fn_need(fn(op - FN0), a, p);
    }
}
void make(Pool &P, int op, int64_t k, int rk) {
    const int64_t p = 64 * k;
    P.S = int(std::clamp<int64_t>(32768 / k, 32, 2048));
    P.d.assign(size_t(2 * P.S * (k + 1)), 0);   // (k + 1 limbs a slot: acosh's units limb)
    P.a.clear(), P.b.clear();
    int64_t zn = 1;
    for (int i = 0; i < P.S; ++i) {
        const fx x = operand(P.d.data() + 2 * i * (k + 1), k, op, false),
                 y = operand(P.d.data() + (2 * i + 1) * (k + 1), k, op, true);
        auto rad = [&](const fx &v) { return rk == 1 ? bl::mag_pow2(top_bits(v) - p + 8) : rk == 2 ? bl::mag_pow2(top_bits(v) - 32) : bl::mag_zero(); };
        const bl::mag rx = rad(x), ry = rad(y);
        P.a.push_back(bx{x, rx}), P.b.push_back(bx{y, ry});
        zn = std::max(zn, need(op, P.a.back(), P.b.back(), p));
    }
    P.z.assign(size_t(zn) + 8, 0);
}

// ---- the radius's tightness (outside the timing; contract 04 "半径紧度") ----
sbn4::status call_op(int op, const sbn4::exec &e, bxr &r, limb *z, const bx &a, const bx &b, int64_t p) {
    switch (op) {
    case ADD: r = bl::add(z, a, b, p); return sbn4::ok_status();
    case MUL: return bl::mul(e, r, z, a, b, p);
    case DIV: return bl::div(e, r, z, a, b, p);
    case SQRT: return bl::sqrt(e, r, z, a, p);
    case POW: return bl::pow(e, r, z, a, b, p);
    case ATAN2: return bl::atan2(e, r, z, a, b, p);
    case ROOT7: return bl::root(e, r, z, a, 7, p);
    default: return bl::fn_call(fn(op - FN0), e, r, z, a, p);
    }
}
double log2_of(const fx &x) {   // log2 |x| (x nonzero)
    const int64_t n = sbn4::fp::len(x.ns);
    return std::log2(double(x.d[n - 1])) + 64.0 * double(x.e - 1);
}
double log2_of(const bl::mag &m) { return std::log2(double(m.m)) + double(m.e) - double(bl::mag_bits); }
// x's midpoint moved by d radii (d -1, 0, 1), exact (enough precision for the sum)
fx corner(const bx &x, int d, std::vector<limb> &store) {
    if (!d || !x.r.m) {
        store.assign(x.m.d, x.m.d + sbn4::fp::len(x.m.ns));
        return fx{store.data(), x.m.e, x.m.ns};
    }
    const limb rm = x.r.m;
    const int64_t re = x.r.e - int64_t(bl::mag_bits);   // r = rm 2^re
    // r as an fx: rm at bit re of a limb grid
    const int64_t g = re >= 0 ? re / 64 : -((-re + 63) / 64), sh = re - 64 * g;
    limb rl[2] = {rm << sh, sh ? rm >> (64 - sh) : 0};
    const fx rf{rl, g + (rl[1] ? 2 : 1), uint64_t(rl[1] ? 2 : 1) | (d < 0 ? sbn4::fp::sign_bit : 0)};
    const int64_t q = 64 * (std::max<int64_t>(x.m.e, rf.e) - std::min<int64_t>(x.m.e - int64_t(sbn4::fp::len(x.m.ns)), g)) + 128;
    store.assign(size_t(q / 64 + 16), 0);
    const bxr s = bl::add(store.data(), bx{x.m, bl::mag_zero()}, bx{rf, bl::mag_zero()}, q);
    return fx{store.data(), s.m.e, s.m.ns};
}
std::string tight_facts(int op, const Pool &P, int64_t k) {
    const int64_t p = 64 * k, q = p + 128;
    const sbn4::exec e = g_reg.exec();
    const bx &a = P.a[0], &b = P.b[0];
    std::vector<limb> z(size_t(need(op, a, b, p)) + 8);
    bxr r{};
    if (!call_op(op, e, r, z.data(), a, b, p).ok() || bl::mag_is_inf(r.r) || !r.r.m || !sbn4::fp::len(r.m.ns)) return {};
    const fx M{z.data(), r.m.e, r.m.ns};
    const bool two = op == ADD || op == MUL || op == DIV || op == POW || op == ATAN2;
    double worst = -1e300;
    for (int da = -1; da <= 1; ++da)
        for (int db = -1; db <= 1; ++db) {
            if ((!a.r.m && da) || ((!two || !b.r.m) && db)) continue;
            std::vector<limb> sa, sb;
            const fx xa = corner(a, da, sa), xb = two ? corner(b, db, sb) : b.m;
            std::vector<limb> zr(size_t(need(op, bx{xa, bl::mag_zero()}, bx{xb, bl::mag_zero()}, q)) + 8);
            bxr rr{};
            if (!call_op(op, e, rr, zr.data(), bx{xa, bl::mag_zero()}, bx{xb, bl::mag_zero()}, q).ok()) continue;
            if (!sbn4::fp::len(rr.m.ns)) continue;
            // |M_ref - M| (exact at q + 64 bits; zero: below the reference's own precision)
            const fx Mr{zr.data(), rr.m.e, rr.m.ns}, nM{M.d, M.e, M.ns ^ sbn4::fp::sign_bit};
            std::vector<limb> zd(size_t((q + 64) / 64 + 16));
            const bxr dlt = bl::add(zd.data(), bx{Mr, bl::mag_zero()}, bx{nM, bl::mag_zero()}, q + 64);
            const double l = sbn4::fp::len(dlt.m.ns) ? log2_of(fx{zd.data(), dlt.m.e, dlt.m.ns}) : double(top_bits(M) - q);
            worst = std::max(worst, l);
        }
    if (worst <= -1e299) return {};
    const double lr = log2_of(r.r), tight = std::exp2(lr - worst), bits = lr - double(top_bits(M) - p);
    if (!std::isfinite(tight) || !std::isfinite(bits)) return {};
    char buf[160];
    std::snprintf(buf, sizeof buf, "\"facts\":{\"tight\":%.6g,\"rad_bits\":%.4f},", tight, bits);
    return buf;
}

// ---- the rows ----
// v4: every slot's call checked first (a failing call: a skip record, not timed)
void v4_row(Pool &P, int op, int64_t k, int rk) {
    const int64_t p = 64 * k;
    const sbn4::exec e = g_reg.exec();
    limb *z = P.z.data();
    const bx *A = P.a.data(), *B = P.b.data();
    const int S = P.S;
    auto row = [&](auto &&call) {
        for (int i = 0; i < S; ++i) {
            bxr r{};
            if (const sbn4::status st = call(r, i); !st.ok()) {
                char why[96];
                std::snprintf(why, sizeof why, "a call failed: code %d subject %d needed %llu", int(st.c), int(st.about),
                              (unsigned long long)st.needed);
                emit_skip("v4", op, rk, k, why);
                return;
            }
        }
        hot_row(
            "v4", op, rk, k, S,
            [&] {
                for (int i = 0; i < S; ++i) {
                    bxr r{};
                    (void)call(r, i);
                    g_sink += r.m.ns + uint64_t(r.r.e) + z[0];
                }
            },
            tight_facts(op, P, k));
    };
    switch (op) {
    case ADD: row([&](bxr &r, int i) { return r = bl::add(z, A[i], B[i], p), sbn4::ok_status(); }); break;
    case MUL: row([&](bxr &r, int i) { return bl::mul(e, r, z, A[i], B[i], p); }); break;
    case DIV: row([&](bxr &r, int i) { return bl::div(e, r, z, A[i], B[i], p); }); break;
    case SQRT: row([&](bxr &r, int i) { return bl::sqrt(e, r, z, A[i], p); }); break;
    case POW: row([&](bxr &r, int i) { return bl::pow(e, r, z, A[i], B[i], p); }); break;
    case ATAN2: row([&](bxr &r, int i) { return bl::atan2(e, r, z, A[i], B[i], p); }); break;
    case ROOT7: row([&](bxr &r, int i) { return bl::root(e, r, z, A[i], 7, p); }); break;
    default: {
        const fn f = fn(op - FN0);
        row([&](bxr &r, int i) { return bl::fn_call(f, e, r, z, A[i], p); });
    }
    }
}

#if BALLB_ARB
static_assert(int(BC_ADD) == int(ADD) && int(BC_SQRT) == int(SQRT) && int(BC_FN0) == int(FN0) && int(BC_POW) == int(POW) &&
              int(BC_ROOT7) == int(ROOT7) && int(BC_NOPS) == int(NOPS));
void arb_row(Pool &P, int op, int64_t k, int rk) {
    std::vector<bc_ball> a, b;
    for (int i = 0; i < P.S; ++i)
        for (int s2 = 0; s2 < 2; ++s2) {
            const bx &x = s2 ? P.b[size_t(i)] : P.a[size_t(i)];
            (s2 ? b : a).push_back(bc_ball{x.m.d, x.m.e, x.m.ns, x.r.m, x.r.e});
        }
    bc_setup(a.data(), b.data(), P.S);
    hot_row("arb", op, rk, k, P.S, [&] { g_sink += bc_round(op, long(64 * k)); });
    bc_clear();
}
#endif

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "time")) {
        std::fprintf(stderr, "usage: ballbench time [k ...]\n");
        return 2;
    }
    std::vector<int64_t> ks;
    for (int i = 2; i < argc; ++i) ks.push_back(atoll(argv[i]));
    if (ks.empty()) {
        const int64_t kmin = atoll(env_or("KMIN", "1")), kmax = atoll(env_or("KMAX", "512"));
        for (int64_t k = 1; k <= 16; ++k) ks.push_back(k);
        for (int i = 0;; ++i) {
            const int64_t k = int64_t(std::lround(16.0 * std::exp2(double(i) / 16.0)));
            if (k > kmax) break;
            ks.push_back(k);
        }
        std::sort(ks.begin(), ks.end());
        ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
        ks.erase(std::remove_if(ks.begin(), ks.end(), [&](int64_t k) { return k > kmax || k < kmin; }), ks.end());
    }
    for (int64_t k : ks)
        if (k < 1 || k > (int64_t(1) << 20)) return 2;
    if (const char *v = getenv("BEST")) g_best = std::max(1, atoi(v));
    if (const char *v = getenv("WARM")) g_warm = std::max(0, atoi(v));
    if (const char *v = getenv("TMIN")) g_tmin = std::max(1.0, atof(v));
    {
        sbn4::region_options o;
        o.bytes = uint64_t(16) << 30;
        if (!g_reg.create(o).ok()) return 5;
    }
    calib_tsc();
    std::printf("{\"t\":\"run\",\"bench\":\"v4ball\",\"harness\":\"v4-ballbench-4\",\"timer\":\"aperf\",\"dims\":[\"k\",\"radius\"],"
                "\"units\":{\"cyc/limb\":\"cyc/k\",\"ns\":\"ns\",\"us\":\"ns/1000\",\"radius/err\":\"tight\"},"
                "\"facts\":{\"tight\":{\"kind\":\"num\",\"desc\":\"the result's radius over its true error (the largest over the "
                "input balls' corners and midpoints, against the same operation 128 bits finer on exact inputs)\"},\"rad_bits\":"
                "{\"kind\":\"num\",\"desc\":\"log2 of the radius over the midpoint's last bit at p\"}},"
                "\"modes\":{\"hot\":\"back-to-back calls over clamp(32768 / k, 32, 2048) distinct slots of k-limb operands at p = "
                "64 k bits (x2 radius 0: exact, 8: 2^(top - p + 8), -32: 2^(top - 32), where the midpoint is trimmed), best of %d "
                "batches, APERF cycles per call\"}}\n", g_best);
    struct Unit {
        int64_t k;
        int op;
        int rk;
    };
    std::vector<Unit> units;
    for (int64_t k : ks)
        for (int op = 0; op < NOPS; ++op)
            for (int rk = 0; rk < 3; ++rk)
                if (want_list("OPS", op_label(op)) && want_list("RADII", radius_name[rk])) units.push_back({k, op, rk});
    if (const char *v = getenv("BH_SEED")) {   // (the units' order: fpbench's shuffle)
        uint64_t s = strtoull(v, nullptr, 10) | 1;
        for (size_t i = units.size(); i > 1; --i) {
            s ^= s << 13, s ^= s >> 7, s ^= s << 17;
            std::swap(units[i - 1], units[size_t(s % i)]);
        }
    }
    Pool P;
    for (const Unit &u : units) {
        make(P, u.op, u.k, u.rk);
        if (want_list("ROWS", "v4")) v4_row(P, u.op, u.k, u.rk);
#if BALLB_ARB
        if (want_list("ROWS", "arb")) arb_row(P, u.op, u.k, u.rk);
#endif
        std::fflush(stdout);
    }
    std::printf("{\"t\":\"end\"}\n");
    return int(g_sink & 0);
}
