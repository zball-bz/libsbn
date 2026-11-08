// SPDX-License-Identifier: LGPL-3.0-or-later
// The planned transcendental functions on a team (width 4, or 2 with fewer CPUs; docs/proofs/fp-exp.md 25,
// fp-trig.md 24): exp and expm1 (their chunks in parts of the team: dioph's at 1500 and 3000 limbs, the burst's at 4200
// and 6000, the folded integer part, both signs), sin, cos, tan (exp(i t)'s chunks in parts: the halved path's at x in
// [1/2, 1), the reduction's at [1, 1000); 600 .. 4200 limbs), atan, asin, acos, atan2 (the readings from a low-precision
// copy, the factors in parts: [1/2, 1), |x| >= 1 (atan_wide beyond the pi table), atan2 in the second quadrant), log and
// log1p (the same: dioph's at 1100 and 3000 limbs, the burst's at 4200 and 6000; x in [1/2, 1), [1, 2), near 1 (no top
// chunks), e^n apart, log1p of a small x and of one below B^-(k / 5); fp-log.md 17), atan below B^-(k / 2 - 2) (the
// readings from depth k / 2 - 1), sinh, tanh, asinh, atanh (their exp and log on the team), at
// the exact quote of a plan with the team's width (a frame ending at a PROT_NONE page; one byte below insufficient),
// each within 2^(leps + 1) of the same call on one rank (both within 2^leps: the one-rank paths have their own gates),
// the input unchanged, the same bits twice; the one call on the team's exec. Then on 8 ranks (on the same CPUs, the waits
// yield): the chunks' and trees' choices on more ranks (docs/design/fp-team-tree.md) for exp, log and sin at 1100 .. 1500
// limbs; `extended` (config/extended.json fp_team_extended) also at 4200 and 6000, and exp with e^n at 60000 limbs on the
// team (e^n and the rest's series as tasks in the chunks' parts, fp-team-tree.md 3f).
#include "api/fp.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/exp_ref.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
using namespace expref;
namespace pl = sbn4::plan;
gate::rng R(0x7ea4c0de);
sbn4::region reg;   // (one rank: the reference calls)
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 31;
sbn4::team *team_t = nullptr;
unsigned team_w = 0;
std::vector<uint8_t> team_store;
uint64_t cases = 0;

std::vector<int> cpus_all;
void team_make(unsigned want = 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> cpus;
    if (cpus_all.empty() && sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus_all.push_back(c);
    cpus = cpus_all;
    team_w = want ? want : cpus.size() >= 4 ? 4 : cpus.size() >= 2 ? 2 : 0;
    if (!team_w) return;
    while (cpus.size() < team_w) cpus.push_back(cpus_all[cpus.size() % cpus_all.size()]);   // (more ranks than CPUs)
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
    sbn4::team_options o;
    o.cpus = cpus.data();
    o.width = team_w;
    o.spin_ns = 2000;
    team_store.resize(sbn4::team_storage_bytes(o));
    CHECK(sbn4::team_prepare(&team_t, o, team_store.data(), team_store.size()).ok());
}

// |a - b| < 2^(leps + 1), both on grid L2 (a, b: limbs and fxr)
bool close(const limb *a, const fxr &ra, const limb *b, const fxr &rb, int64_t leps) {
    const int64_t L2 = (leps - 2) >> 6, F = -64 * L2;
    auto at = [&](const limb *d, const fxr &r) {
        big X(d, d + sbn4::fp::len(r.ns));
        const int64_t sh = 64 * (r.e - int64_t(sbn4::fp::len(r.ns))) + F;
        big v = sh >= 0 ? shl(X, sh) : shr(X, -sh);
        trim(v);
        return std::make_pair(v, bool(r.ns & sbn4::fp::sign_bit) && !v.empty());
    };
    auto [A, an] = at(a, ra);
    auto [Bv, bn] = at(b, rb);
    big D = an == bn ? (cmpb(A, Bv) >= 0 ? subb(A, Bv) : subb(Bv, A)) : addb(A, Bv);
    trim(D);
    return D.empty() || bitlen(D) <= leps + 1 + F;
}

// exp / expm1 of x at need k on the team: the plan at its exact quote, the one call, against one rank
void exp_case(bool m1, const fx &x, int64_t k, const char *what) {
    const int64_t top = m1 ? sbn4::fp::expm1_top(x) : sbn4::fp::exp_top(x), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    std::vector<limb> z1(size_t(k) + 8), z2(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull), z3(size_t(k) + 8);
    fxr r1{}, r3{};
    CHECK((m1 ? sbn4::fp::expm1(reg.exec(), r1, z1.data(), x, leps) : sbn4::fp::exp(reg.exec(), r1, z1.data(), x, leps)).ok());
    const int64_t kk = m1 ? sbn4::fp::expm1_need(x, leps) : sbn4::fp::exp_need(x, leps);
    pl::fp_exp_plan p;
    CHECK(pl::fp_exp_query(kk, m1, {0, team_w}, p).ok() && p.threads == team_w && p.frame_bytes <= guard_room);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r2 = gate::watched([&] { return pl::fp_exp_execute(p, sbn4::exec{fr, sbn4::team_view{team_t, 0, team_w}}, z2.data(), x); },
                                 "fp_exp_execute on the team");
    CHECK(fr.used() == 0);
    for (size_t i = size_t(kk); i < z2.size(); ++i) CHECK(z2[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    CHECK_MSG(close(z1.data(), r1, z2.data(), r2, leps), "%s %s on %u ranks (k %lld): beyond 2^(leps + 1) of one rank's",
              m1 ? "expm1" : "exp", what, team_w, (long long)k);
    pl::fp_exp_plan q;
    // below the quote: first the same method within a smaller frame (the chunks' plan takes the frame it has: fewer
    // forks, docs/design/fp-team-tree.md), limits a quarter lower each time while it holds; then from lean's first step
    // one byte below each quote (lean's prime groups), at the end insufficient with the last quote. Each its own quote,
    // the same value within the error
    uint64_t last = p.frame_bytes, lim = p.frame_bytes - 1;
    for (int step = 0;; ++step) {
        sbn4::status s3 = pl::fp_exp_query(kk, m1, {lim, team_w}, q);
        if (!s3.ok()) {   // (insufficient: its need is the least frame; below the last one, run there next)
            CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed <= last && s3.needed > lim && step < 16,
                      "%s %s on the team: below step %d's quote", m1 ? "expm1" : "exp", what, step);
            if (s3.c != sbn4::code::insufficient || s3.needed >= last || s3.needed <= lim || step >= 16) break;
            lim = s3.needed;
            continue;
        }
        const bool lean = pl::fp_exp_method(q.method) == pl::fp_exp_method::lean;
        CHECK_MSG(q.frame_bytes <= lim && q.frame_bytes < last && step < 16,
                  "%s %s on the team: below step %d's quote: not a later step (%s, frame %llu, limit %llu, last %llu)",
                  m1 ? "expm1" : "exp", what, step, lean ? "lean" : "burst", (unsigned long long)q.frame_bytes,
                  (unsigned long long)lim, (unsigned long long)last);
        if (!(q.frame_bytes < last) || step >= 16) break;
        std::vector<limb> z4(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
        sbn4::frame f4(guard + guard_room - q.frame_bytes, q.frame_bytes);
        const fxr r4 = pl::fp_exp_execute(q, sbn4::exec{f4, sbn4::team_view{team_t, 0, team_w}}, z4.data(), x);
        CHECK(f4.used() == 0);
        for (size_t i = size_t(kk); i < z4.size(); ++i) CHECK(z4[i] == 0xa5a5a5a5a5a5a5a5ull);
        CHECK_MSG(close(z1.data(), r1, z4.data(), r4, leps), "%s %s on %u ranks, step %d (%s, frame %llu): beyond 2^(leps + 1) of one rank's",
                  m1 ? "expm1" : "exp", what, team_w, step, lean ? "lean" : "burst", (unsigned long long)q.frame_bytes);
        last = q.frame_bytes;
        lim = lean ? last - 1 : last - std::max<uint64_t>(64, last / 4);
        if (step > 0 && !lean && (gate::asan || gate::tsan || SBN4_CHECKED)) break;   // (the slow builds: the first steps)
    }
    // the one call on the team's exec (a region frame), the same bits as the plan's run
    std::vector<uint8_t> mem(size_t(p.frame_bytes) + 4096);
    sbn4::frame f2(mem.data(), mem.size());
    CHECK((m1 ? pl::fp_exp_fresh(sbn4::exec{f2, sbn4::team_view{team_t, 0, team_w}}, r3, z3.data(), x, leps, true)
              : pl::fp_exp_fresh(sbn4::exec{f2, sbn4::team_view{team_t, 0, team_w}}, r3, z3.data(), x, leps, false)).ok());
    CHECK_MSG(r3.e == r2.e && r3.ns == r2.ns && std::memcmp(z3.data(), z2.data(), size_t(sbn4::fp::len(r2.ns)) * 8) == 0,
              "%s %s: the one call's bits differ from the plan's", m1 ? "expm1" : "exp", what);
    ++cases;
}

// log / log1p of x at need k on the team: the plan at its exact quote, the one call, against one rank
void log_case(bool m1, const fx &x, int64_t k, const char *what) {
    const char *nm = m1 ? "log1p" : "log";
    const int64_t top = m1 ? sbn4::fp::log1p_top(x) : sbn4::fp::log_top(x), leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    std::vector<limb> z1(size_t(k) + 8), z2(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull), z3(size_t(k) + 8);
    fxr r1{}, r3{};
    CHECK((m1 ? sbn4::fp::log1p(reg.exec(), r1, z1.data(), x, leps) : sbn4::fp::log(reg.exec(), r1, z1.data(), x, leps)).ok());
    const int64_t kk = m1 ? sbn4::fp::log1p_need(x, leps) : sbn4::fp::log_need(x, leps);
    pl::fp_log_plan p;
    CHECK(pl::fp_log_query(kk, m1, {0, team_w}, p).ok() && p.threads == team_w && p.frame_bytes <= guard_room);
    const big keep(x.d, x.d + sbn4::fp::len(x.ns));
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r2 = pl::fp_log_execute(p, sbn4::exec{fr, sbn4::team_view{team_t, 0, team_w}}, z2.data(), x);
    CHECK(fr.used() == 0);
    for (size_t i = size_t(kk); i < z2.size(); ++i) CHECK(z2[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK(std::equal(keep.begin(), keep.end(), x.d));
    CHECK_MSG(close(z1.data(), r1, z2.data(), r2, leps), "%s %s on %u ranks (k %lld): beyond 2^(leps + 1) of one rank's", nm,
              what, team_w, (long long)k);
    pl::fp_log_plan q;
    const sbn4::status s3 = pl::fp_log_query(kk, m1, {p.frame_bytes - 1, team_w}, q);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s %s on the team: one byte below the quote", nm, what);
    std::vector<uint8_t> mem(size_t(p.frame_bytes) + 4096);
    sbn4::frame f2(mem.data(), mem.size());
    CHECK(pl::fp_log_fresh(sbn4::exec{f2, sbn4::team_view{team_t, 0, team_w}}, r3, z3.data(), x, leps, m1).ok());
    CHECK_MSG(r3.e == r2.e && r3.ns == r2.ns && std::memcmp(z3.data(), z2.data(), size_t(sbn4::fp::len(r2.ns)) * 8) == 0,
              "%s %s: the one call's bits differ from the plan's", nm, what);
    ++cases;
}

// sinh, tanh, asinh, atanh of x at need k on the team: the plan at its exact quote against one rank
void hyp_case(pl::fp_hyp_fn f, const fx &x, int64_t k, const char *what) {
    const char *names[] = {"sinh", "cosh", "tanh", "asinh", "acosh", "atanh"};
    const char *nm = names[int(f)];
    const int64_t top = f == pl::fp_hyp_fn::sinh    ? sbn4::fp::sinh_top(x)
                        : f == pl::fp_hyp_fn::tanh  ? sbn4::fp::tanh_top(x)
                        : f == pl::fp_hyp_fn::asinh ? sbn4::fp::asinh_top(x)
                                                    : sbn4::fp::atanh_top(x);
    const int64_t leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    std::vector<limb> z1(size_t(k) + 8), z2(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    fxr r1{};
    const auto e = reg.exec();
    switch (f) {
    case pl::fp_hyp_fn::sinh: CHECK(sbn4::fp::sinh(e, r1, z1.data(), x, leps).ok()); break;
    case pl::fp_hyp_fn::tanh: CHECK(sbn4::fp::tanh(e, r1, z1.data(), x, leps).ok()); break;
    case pl::fp_hyp_fn::asinh: CHECK(sbn4::fp::asinh(e, r1, z1.data(), x, leps).ok()); break;
    default: CHECK(sbn4::fp::atanh(e, r1, z1.data(), x, leps).ok()); break;
    }
    const int64_t kk = top - ((leps - 2) >> 6);
    pl::fp_hyp_plan p;
    CHECK(pl::fp_hyp_query(kk, f, {0, team_w}, p).ok() && p.frame_bytes <= guard_room);
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const fxr r2 = pl::fp_hyp_execute(p, sbn4::exec{fr, sbn4::team_view{team_t, 0, team_w}}, z2.data(), x);
    CHECK(fr.used() == 0);
    for (size_t i = size_t(kk); i < z2.size(); ++i) CHECK(z2[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK_MSG(close(z1.data(), r1, z2.data(), r2, leps), "%s %s on %u ranks (k %lld): beyond 2^(leps + 1) of one rank's", nm,
              what, team_w, (long long)k);
    pl::fp_hyp_plan q;
    const sbn4::status s3 = pl::fp_hyp_query(kk, f, {p.frame_bytes - 1, team_w}, q);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s %s on the team: one byte below the quote", nm, what);
    ++cases;
}

// sin .. atan2 of x (atan2: of (y, x)) at need k on the team: the plan at its exact quote against one rank
void trig_case(pl::fp_trig_fn f, const fx &x, int64_t k, const char *what, const fx *y = nullptr) {
    const char *names[] = {"sin", "cos", "tan", "atan", "asin", "acos", "atan2"};
    const char *nm = names[int(f)];
    int64_t top = 0;
    switch (f) {
    case pl::fp_trig_fn::sin: top = sbn4::fp::sin_top(x); break;
    case pl::fp_trig_fn::cos: top = sbn4::fp::cos_top(x); break;
    case pl::fp_trig_fn::tan: top = sbn4_fp_tan_top(&x, nullptr); break;
    case pl::fp_trig_fn::atan: top = sbn4::fp::atan_top(x); break;
    case pl::fp_trig_fn::asin: top = sbn4::fp::asin_top(x); break;
    case pl::fp_trig_fn::acos: top = sbn4::fp::acos_top(x); break;
    default: top = sbn4::fp::atan2_top(*y, x); break;
    }
    const int64_t leps = 64 * (top - k) + 2 + int64_t(R.below(64));
    std::vector<limb> z1(size_t(k) + 8), z2(size_t(k) + 8, 0xa5a5a5a5a5a5a5a5ull);
    fxr r1{};
    const auto e = reg.exec();
    switch (f) {
    case pl::fp_trig_fn::sin: CHECK(sbn4::fp::sin(e, r1, z1.data(), x, leps).ok()); break;
    case pl::fp_trig_fn::cos: CHECK(sbn4::fp::cos(e, r1, z1.data(), x, leps).ok()); break;
    case pl::fp_trig_fn::tan: CHECK(sbn4::fp::tan(e, r1, z1.data(), x, leps).ok()); break;
    case pl::fp_trig_fn::atan: CHECK(sbn4::fp::atan(e, r1, z1.data(), x, leps).ok()); break;
    case pl::fp_trig_fn::asin: CHECK(sbn4::fp::asin(e, r1, z1.data(), x, leps).ok()); break;
    case pl::fp_trig_fn::acos: CHECK(sbn4::fp::acos(e, r1, z1.data(), x, leps).ok()); break;
    default: CHECK(sbn4::fp::atan2(e, r1, z1.data(), *y, x, leps).ok()); break;
    }
    const int64_t kk = top - ((leps - 2) >> 6);
    pl::fp_trig_plan p;
    CHECK(pl::fp_trig_query(kk, f, {0, team_w}, p).ok() && p.threads == team_w && p.frame_bytes <= guard_room);
    sbn4::frame fr(guard + guard_room - p.frame_bytes, p.frame_bytes);
    const sbn4::exec te{fr, sbn4::team_view{team_t, 0, team_w}};
    const fxr r2 = f == pl::fp_trig_fn::atan2 ? pl::fp_atan2_execute(p, te, z2.data(), *y, x) : pl::fp_trig_execute(p, te, z2.data(), x);
    CHECK(fr.used() == 0);
    for (size_t i = size_t(kk); i < z2.size(); ++i) CHECK(z2[i] == 0xa5a5a5a5a5a5a5a5ull);
    CHECK_MSG(close(z1.data(), r1, z2.data(), r2, leps), "%s %s on %u ranks (k %lld): beyond 2^(leps + 1) of one rank's", nm,
              what, team_w, (long long)k);
    pl::fp_trig_plan q;
    const sbn4::status s3 = pl::fp_trig_query(kk, f, {p.frame_bytes - 1, team_w}, q);
    CHECK_MSG(s3.c == sbn4::code::insufficient && s3.needed == p.frame_bytes, "%s %s on the team: one byte below the quote", nm, what);
    ++cases;
}

struct operand {
    big d;
    fx v;
};
operand make(size_t n, int64_t e, limb top, bool neg) {
    operand o;
    o.d.resize(n);
    for (auto &w : o.d) w = R();
    o.d.back() = top ? top : 1;
    o.v = {o.d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    return o;
}

}  // namespace

int main(int argc, char **argv) {
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 32;
    CHECK(reg.create(o).ok());
    exp_ref_region = &reg;
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    team_make();
    if (!team_w) {
        std::printf("fp_team_gate: one CPU, no team: nothing to run\n");
        return gate::finish("fp_team_gate");
    }
    const bool slow = gate::asan || gate::tsan || SBN4_CHECKED;
    for (int64_t k : {1500, 3000, 4200, 6000}) {
        if (slow && k > 3000) continue;
        const size_t uk = size_t(k);
        operand a = make(uk + 1, 0, R() | limb(1) << 63, R.below(2));
        exp_case(false, a.v, k, "[1/2, 1)");
        operand b = make(uk + 2, 1, 1 + R.below(14), R.below(2));   // (the integer part folded into the top chunk)
        exp_case(false, b.v, k, "[1, 15)");
        operand c = make(uk + 2, 1, 20 + R.below(40), false);        // (e^n apart)
        exp_case(false, c.v, k, "[20, 60)");
        if (k == 3000 || k == 6000) {
            operand d = make(uk + 1, 0, R() | limb(1) << 63, true);
            exp_case(true, d.v, k, "[1/2, 1)");
        }
    }
    if (extended) {   // (e^n and the rest's series as tasks in the chunks' parts: past the size they repay the planner,
                      //  docs/design/fp-team-tree.md 3f; the budget steps plan them within smaller frames)
        operand c = make(60002, 1, 20 + R.below(40), false);
        exp_case(false, c.v, 60000, "[20, 60), its tasks in the parts");
        operand d = make(60002, 1, 20 + R.below(40), true);
        exp_case(false, d.v, 60000, "-[20, 60), its tasks in the parts");
    }
    for (int64_t k : {600, 1100, 2100, 4200}) {
        if (slow && k > 2100) continue;
        const size_t uk = size_t(k);
        for (auto f : {pl::fp_trig_fn::sin, pl::fp_trig_fn::cos, pl::fp_trig_fn::tan}) {
            operand a = make(uk + 1, 0, R() | limb(1) << 63, R.below(2));
            trig_case(f, a.v, k, "[1/2, 1)");
            if (k <= 2100) {
                operand b = make(uk + 2, 1, 1 + R.below(999), R.below(2));
                trig_case(f, b.v, k, "[1, 1000)");
            }
        }
    }
    for (int64_t k : {600, 1100, 2100, 4200}) {
        if (slow && k > 2100) continue;
        const size_t uk = size_t(k);
        operand a = make(uk + 1, 0, R() | limb(1) << 63, R.below(2));
        trig_case(pl::fp_trig_fn::atan, a.v, k, "[1/2, 1)");
        operand b = make(uk + 2, 1, 1 + R.below(999), R.below(2));
        trig_case(pl::fp_trig_fn::atan, b.v, k, "[1, 1000)");
        trig_case(pl::fp_trig_fn::asin, a.v, k, "[1/2, 1)");
        trig_case(pl::fp_trig_fn::acos, a.v, k, "[1/2, 1)");
        operand y = make(uk + 1, 0, R() | limb(1) << 63, false), xn = make(uk + 1, 0, R() | limb(1) << 63, true);
        trig_case(pl::fp_trig_fn::atan2, xn.v, k, "second quadrant", &y.v);
        operand s = make(uk + 1, -(k / 2 - 2), R(), R.below(2));   // (the readings from depth k / 2 - 1)
        trig_case(pl::fp_trig_fn::atan, s.v, k, "below B^-(k / 2 - 2)");
    }
    for (int64_t k : {1100, 3000, 4200, 6000}) {
        if (slow && k > 4200) continue;
        const size_t uk = size_t(k);
        operand a = make(uk + 1, 0, R() | limb(1) << 63, false);
        log_case(false, a.v, k, "[1/2, 1)");
        operand b = make(uk + 2, 1, 20 + R.below(40), false);   // (e^n apart)
        log_case(false, b.v, k, "[20, 60)");
        operand c = make(uk + 2, 1, 1, false);                  // (1 + f, f < 1)
        log_case(false, c.v, k, "[1, 2)");
        operand d = make(uk + 2, 1, 1, false);                  // (near 1: the top chunks skipped)
        d.d[uk] = 0, d.d[uk - 1] = R() >> 20;
        log_case(false, d.v, k, "1 + B^-2");
        operand s = make(uk, -1, R(), R.below(2));              // (log1p of a small x)
        log_case(true, s.v, k, "below B^-1");
        operand t = make(uk, -(k / 5), R(), R.below(2));        // (below B^-(k / 5): above the tiny path)
        log_case(true, t.v, k, "below B^-(k / 5)");
        if (k == 1100 || k == 4200) {
            operand h = make(uk + 1, 0, R() | limb(1) << 63, R.below(2));
            hyp_case(pl::fp_hyp_fn::sinh, h.v, k, "[1/2, 1)");
            hyp_case(pl::fp_hyp_fn::tanh, h.v, k, "[1/2, 1)");
            hyp_case(pl::fp_hyp_fn::asinh, h.v, k, "[1/2, 1)");
            hyp_case(pl::fp_hyp_fn::atanh, h.v, k, "[1/2, 1)");
        }
    }
    std::printf("fp_team_gate: %llu cases on %u ranks, %.2f s\n", (unsigned long long)cases, team_w, gate::seconds() - t0);
    sbn4::team_destroy(team_t);   // (before the storage goes: the workers spin on it)
    if (cpus_all.size() >= 2) {   // 8 ranks: the leaf width 2
        const uint64_t before = cases;
        team_make(8);
        for (int64_t k : {1100, 1500, 4200, 6000}) {
            if (k > 1500 && !extended) continue;
            const size_t uk = size_t(k);
            if (k != 1100) {
                operand a = make(uk + 1, 0, R() | limb(1) << 63, R.below(2));
                exp_case(false, a.v, k, "[1/2, 1) on 8");
            }
            if ((k == 1100 && !slow) || extended) {   // (the sanitizers and checked builds: exp's case alone)
                operand l = make(uk + 1, 0, R() | limb(1) << 63, false);
                log_case(false, l.v, k, "[1/2, 1) on 8");
                operand s = make(uk + 1, 0, R() | limb(1) << 63, R.below(2));
                trig_case(pl::fp_trig_fn::sin, s.v, k, "[1/2, 1) on 8");
            }
            if (extended) {
                operand b = make(uk + 2, 1, 1 + R.below(14), false);
                exp_case(false, b.v, k, "[1, 15) on 8");
            }
        }
        std::printf("fp_team_gate: %llu cases on 8 ranks, %.2f s\n", (unsigned long long)(cases - before), gate::seconds() - t0);
        sbn4::team_destroy(team_t);
    }
    return gate::finish(extended ? "fp_team_extended" : "fp_team_gate");
}
