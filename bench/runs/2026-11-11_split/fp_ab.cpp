// R5 A/B timer for the split of plan/fp.cpp (README.md here): the fp operations above the inline S range (k > 200),
// whose route, planning and ladder functions changed code at the cut (fp_route_method no longer inlined, the *_fresh,
// *_query, *_run and ladder functions). Rows, each operand at exponent 1 with its top bit set and leps chosen so that the
// result's k is the row's k:
//   "<op> k<k>"        one call through the public entry (sbn4::fp::mul, sqr, inv, rsqrt, div, sqrt, cbrt on a
//                      region's exec: fp_*_call -> fp_*_fresh: the route, the frame, the run); operands of k + 2 limbs
//   "qe <op> k<k>"     plan::fp_*_query (limits {0, 1}) and plan::fp_*_execute on the same exec, per call
//   "query <op> k<k>"  the query alone (the route, the ladder, the quotes)
//   "short ..."        a one- or two-limb divisor (inv, div: short_div) and a two-limb x (sqrt: short_root)
// The k cover each operation's methods on the default tuning (k = 256 and 400/450: the S kernel by the route; mul full
// 1000, middle 2500; inv newton 540, newton_spec from 569; rsqrt halley from 512; div / sqrt km, km_spec, km_root bands);
// `fp_ab methods` prints each one-call row's planned method instead of timing. Per case: iterations for about 1 ms, then
// REPS measurements round-robin over the cases; the median ns per call. Output: "case<TAB>ns" lines
// (bench/runs/2026-11-11_cxx_boundary/ab_run.py).
#include "api/fp.hpp"
#include "plan/fp.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
namespace fp = sbn4::fp;
namespace plan = sbn4::plan;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile uint64_t sink;
uint64_t S = 0x9e3779b97f4a7c15ull;
uint64_t rnd() { S ^= S << 13, S ^= S >> 7, S ^= S << 17; return S; }
struct tcase {
    std::string id;
    std::function<uint64_t()> f;
    int64_t iters = 1;
    std::vector<double> ns;
};
double time_it(tcase &c, int64_t iters) {
    uint64_t s = 0;
    const double t0 = now();
    for (int64_t i = 0; i < iters; ++i) s += c.f();
    const double t = now() - t0;
    sink = s;
    return t;
}
struct opnd {
    std::vector<limb> d;
    fx x;
};
opnd make(int64_t n) {
    opnd o;
    o.d.resize(size_t(n));
    for (auto &w : o.d) w = rnd();
    o.d.back() |= limb(1) << 63;
    o.x = fx{o.d.data(), 1, uint64_t(n)};
    return o;
}
uint64_t ok(const sbn4::status &st, const fxr &r) {
    if (!st.ok()) std::abort();
    return uint64_t(r.e) + r.ns;
}
uint64_t ok(const fxr &r) { return uint64_t(r.e) + r.ns; }
// leps for a result of k limbs at exponent-1 operands (core/fp/format.hpp's need functions)
int64_t leps_mul(int64_t k) { return 130 - 64 * k; }   // mul_shape: k = ea + eb - floor((leps - 2) / 64)
int64_t leps_top0(int64_t k) { return 2 - 64 * k; }    // inv, rsqrt: e_top 0
int64_t leps_top1(int64_t k) { return 66 - 64 * k; }   // div, sqrt, cbrt: e_top 1
const char *method_name(uint8_t m) {
    static const char *n[] = {"s_kernel", "full", "middle", "newton", "km", "halley", "km_root", "newton_spec", "km_spec",
                              "short_div", "short_root"};
    return m < sizeof n / sizeof *n ? n[m] : "?";
}
}  // namespace

int main(int argc, char **argv) {
    const bool methods = argc > 1 && !std::strcmp(argv[1], "methods");
    const int REPS = argc > 1 && !methods ? std::atoi(argv[1]) : 7;
    static sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    if (!reg.create(o).ok()) return 2;
    const sbn4::exec &e = reg.exec();
    static std::vector<limb> Z(1 << 17);
    const plan::mul_limits lim{0, 1};
    std::vector<tcase> cs;
    std::vector<opnd *> keep;
    auto op = [&](int64_t n) {
        keep.push_back(new opnd(make(n)));
        return keep.back();
    };
    auto add = [&](std::string id, std::function<uint64_t()> f) { cs.push_back({std::move(id), std::move(f), 1, {}}); };
    auto need = [](bool c, const char *what) {
        if (!c) std::fprintf(stderr, "fp_ab: %s\n", what), std::exit(3);
    };
    auto show = [&](const char *opname, int64_t k, const sbn4::status &st, const plan::fp_plan &p) {
        if (methods) std::printf("%s k%lld\t%s\t%s\n", opname, (long long)k, st.ok() ? method_name(p.method) : "fail",
                                 st.ok() ? std::to_string(p.frame_bytes).c_str() : "");
    };
    const std::vector<int64_t> qk = {256, 600, 2000};   // query + execute
    auto has = [](const std::vector<int64_t> &v, int64_t k) { return std::find(v.begin(), v.end(), k) != v.end(); };

    for (int64_t k : {256, 400, 1000, 2500, 4000, 8000}) {   // mul, the high shape (operands of k + 2 limbs)
        opnd *a = op(k + 2), *b = op(k + 2);
        const int64_t L = leps_mul(k);
        const fp::mulshape s = fp::mul_shape(a->x, b->x, L);
        need(s.k == k && !s.full, "mul shape");
        plan::fp_plan p;
        show("mul", k, plan::fp_mul_query(s, false, lim, p), p);
        add("mul k" + std::to_string(k), [=, &e] { fxr r; return ok(fp::mul(e, r, Z.data(), a->x, b->x, L), r); });
        if (has(qk, k))
            add("qe mul k" + std::to_string(k), [=, &e] {
                plan::fp_plan q;
                if (!plan::fp_mul_query(s, false, lim, q).ok()) std::abort();
                return ok(plan::fp_mul_execute(q, e, Z.data(), a->x, b->x));
            });
    }
    for (int64_t k : {256, 400, 1000, 4000}) {   // sqr
        opnd *a = op(k + 2);
        const int64_t L = leps_mul(k);
        const fp::mulshape s = fp::mul_shape(a->x, a->x, L);
        need(s.k == k && !s.full, "sqr shape");
        plan::fp_plan p;
        show("sqr", k, plan::fp_mul_query(s, true, lim, p), p);
        add("sqr k" + std::to_string(k), [=, &e] { fxr r; return ok(fp::sqr(e, r, Z.data(), a->x, L), r); });
    }
    for (int64_t k : {600, 2000}) {   // sqr's query + execute (k 256 below: the S kernel, as mul's)
        opnd *a = op(k + 2);
        const fp::mulshape s = fp::mul_shape(a->x, a->x, leps_mul(k));
        add("qe sqr k" + std::to_string(k), [=, &e] {
            plan::fp_plan q;
            if (!plan::fp_mul_query(s, true, lim, q).ok()) std::abort();
            return ok(plan::fp_mul_execute(q, e, Z.data(), a->x, a->x));
        });
    }
    for (int64_t k : {256, 450, 540, 1000, 2000, 4000, 8000}) {   // inv
        opnd *b = op(k + 2);
        const int64_t L = leps_top0(k), nb = k + 2;
        need(fp::inv_need(b->x, L) == k, "inv k");
        plan::fp_plan p;
        show("inv", k, plan::fp_inv_query(k, nb, lim, p), p);
        add("inv k" + std::to_string(k), [=, &e] { fxr r; return ok(fp::inv(e, r, Z.data(), b->x, L), r); });
        if (has(qk, k) || k == 540)
            add("qe inv k" + std::to_string(k), [=, &e] {
                plan::fp_plan q;
                if (!plan::fp_inv_query(k, nb, lim, q).ok()) std::abort();
                return ok(plan::fp_inv_execute(q, e, Z.data(), b->x));
            });
    }
    for (int64_t k : {256, 450, 600, 1000, 2000, 4000, 8000}) {   // rsqrt
        opnd *x = op(k + 2);
        const int64_t L = leps_top0(k), nx = k + 2;
        need(fp::rsqrt_need(x->x, L) == k, "rsqrt k");
        plan::fp_plan p;
        show("rsqrt", k, plan::fp_rsqrt_query(k, nx, lim, p), p);
        add("rsqrt k" + std::to_string(k), [=, &e] { fxr r; return ok(fp::rsqrt(e, r, Z.data(), x->x, L), r); });
        if (has(qk, k))
            add("qe rsqrt k" + std::to_string(k), [=, &e] {
                plan::fp_plan q;
                if (!plan::fp_rsqrt_query(k, nx, lim, q).ok()) std::abort();
                return ok(plan::fp_rsqrt_execute(q, e, Z.data(), x->x));
            });
    }
    for (int64_t k : {256, 450, 540, 600, 700, 900, 1020, 2000, 4000, 8000}) {   // div
        opnd *a = op(k + 2), *b = op(k + 2);
        const int64_t L = leps_top1(k), nb = k + 2;
        need(fp::div_need(a->x, b->x, L) == k, "div k");
        plan::fp_plan p;
        show("div", k, plan::fp_div_query(k, nb, lim, p), p);
        add("div k" + std::to_string(k), [=, &e] { fxr r; return ok(fp::div(e, r, Z.data(), a->x, b->x, L), r); });
        if (has(qk, k))
            add("qe div k" + std::to_string(k), [=, &e] {
                plan::fp_plan q;
                if (!plan::fp_div_query(k, nb, lim, q).ok()) std::abort();
                return ok(plan::fp_div_execute(q, e, Z.data(), a->x, b->x));
            });
    }
    for (int64_t k : {256, 450, 540, 640, 800, 1030, 2000, 4000, 8000}) {   // sqrt
        opnd *x = op(k + 2);
        const int64_t L = leps_top1(k), nx = k + 2;
        need(fp::sqrt_need(x->x, L) == k, "sqrt k");
        plan::fp_plan p;
        show("sqrt", k, plan::fp_sqrt_query(k, nx, lim, p), p);
        add("sqrt k" + std::to_string(k), [=, &e] { fxr r; return ok(fp::sqrt(e, r, Z.data(), x->x, L), r); });
        if (has(qk, k) || k == 540)
            add("qe sqrt k" + std::to_string(k), [=, &e] {
                plan::fp_plan q;
                if (!plan::fp_sqrt_query(k, nx, lim, q).ok()) std::abort();
                return ok(plan::fp_sqrt_execute(q, e, Z.data(), x->x));
            });
    }
    for (int64_t k : {256, 450, 600, 1000, 2000, 4000}) {   // cbrt
        opnd *x = op(k + 2);
        const int64_t L = leps_top1(k), nx = k + 2;
        need(fp::cbrt_need(x->x, L) == k, "cbrt k");
        plan::fp_plan p;
        show("cbrt", k, plan::fp_cbrt_query(k, nx, lim, p), p);
        add("cbrt k" + std::to_string(k), [=, &e] { fxr r; return ok(fp::cbrt(e, r, Z.data(), x->x, L), r); });
        if (has(qk, k))
            add("qe cbrt k" + std::to_string(k), [=, &e] {
                plan::fp_plan q;
                if (!plan::fp_cbrt_query(k, nx, lim, q).ok()) std::abort();
                return ok(plan::fp_cbrt_execute(q, e, Z.data(), x->x));
            });
    }
    for (int64_t k : {256, 600, 4000}) {   // short operands: short_div (inv, div) and, from k = 576, short_root
        opnd *b1 = op(1), *b2 = op(2), *a = op(k + 2), *x2 = op(2);
        const std::string t = " k" + std::to_string(k);
        add("short inv1" + t, [=, &e] { fxr r; return ok(fp::inv(e, r, Z.data(), b1->x, leps_top0(k)), r); });
        add("short div2" + t, [=, &e] { fxr r; return ok(fp::div(e, r, Z.data(), a->x, b2->x, leps_top1(k)), r); });
        if (k >= plan::fp_short_root_min)
            add("short sqrt2" + t, [=, &e] { fxr r; return ok(fp::sqrt(e, r, Z.data(), x2->x, leps_top1(k)), r); });
    }
    for (int64_t k : {256, 600, 2000, 8000}) {   // the queries alone
        const std::string t = " k" + std::to_string(k);
        add("query mul" + t, [=] { plan::fp_plan p; return uint64_t(plan::fp_mul_query(fp::mulshape{k, k, k, false}, false, lim, p).c) + p.frame_bytes; });
        add("query sqr" + t, [=] { plan::fp_plan p; return uint64_t(plan::fp_mul_query(fp::mulshape{k, k, k, false}, true, lim, p).c) + p.frame_bytes; });
        add("query inv" + t, [=] { plan::fp_plan p; return uint64_t(plan::fp_inv_query(k, k + 2, lim, p).c) + p.frame_bytes; });
        add("query rsqrt" + t, [=] { plan::fp_plan p; return uint64_t(plan::fp_rsqrt_query(k, k + 2, lim, p).c) + p.frame_bytes; });
        add("query div" + t, [=] { plan::fp_plan p; return uint64_t(plan::fp_div_query(k, k + 2, lim, p).c) + p.frame_bytes; });
        add("query sqrt" + t, [=] { plan::fp_plan p; return uint64_t(plan::fp_sqrt_query(k, k + 2, lim, p).c) + p.frame_bytes; });
        add("query cbrt" + t, [=] { plan::fp_plan p; return uint64_t(plan::fp_cbrt_query(k, k + 2, lim, p).c) + p.frame_bytes; });
    }
    if (methods) {
        for (opnd *p : keep) delete p;
        return 0;
    }
    for (tcase &c : cs) {   // warm, then the iterations for about 1 ms
        int64_t n = 1;
        time_it(c, 1);
        while (time_it(c, n) < 1e-3 && n < (int64_t(1) << 24)) n *= 2;
        c.iters = n;
    }
    for (int r = 0; r < REPS; ++r)
        for (tcase &c : cs) c.ns.push_back(time_it(c, c.iters) / double(c.iters) * 1e9);
    for (tcase &c : cs) {
        std::sort(c.ns.begin(), c.ns.end());
        std::printf("%s\t%.1f\n", c.id.c_str(), c.ns[c.ns.size() / 2]);
    }
    for (opnd *p : keep) delete p;
    return 0;
}
