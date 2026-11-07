// SPDX-License-Identifier: LGPL-3.0-or-later
// p(n) (partitions/pn.hpp) against Euler's pentagonal recurrence in exact integers for every n to 3000 and on a
// 1/16-octave grid to 20000; the run's check (midpoint within the radius of p(n)) on every one; the result on a team
// of 4 equal to one rank's at n = 10^5 .. 10^8; storage of exactly the quote. Independent references
// (tests/support/pn_digests.hpp, tools/refs/pn_digests.py): FLINT's decimal digests (SHA-256, digit count, first and
// last 20 digits) of p(n) for n to 1.2e8, and Fungrim's p(10^k) (the value, or its first 50 digits rounded to nearest,
// and the digit count) to k = 9. `extended` (config/extended.json pn_extended): the digests from 1e9 to 1e13 on one rank
// and on the team, Fungrim's to k = 15.
#include "partitions/pn.hpp"
#include "partitions/cospi.hpp"
#include "api/fp.hpp"
#include "series/constant.hpp"
#include <numeric>
#include "plan/radix.hpp"
#include "support/gate.hpp"
#include "support/pn_digests.hpp"
#include "support/sha256.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstring>
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::partitions;

namespace {

constexpr unsigned L = 10;   // limbs of p(n) to n = 20000 (< 2^520)
struct big {
    uint64_t d[L];
};
std::vector<big> table;

void exact_upto(unsigned nmax) {
    table.assign(nmax + 1, big{});
    table[0].d[0] = 1;
    for (unsigned m = 1; m <= nmax; ++m) {
        big s{};
        for (unsigned j = 1;; ++j) {
            const unsigned g1 = j * (3 * j - 1) / 2, g2 = j * (3 * j + 1) / 2;
            if (g1 > m) break;
            for (unsigned g : {g1, g2}) {
                if (g > m) continue;
                const big &t = table[m - g];
                if (j & 1) {
                    unsigned __int128 c = 0;
                    for (unsigned i = 0; i < L; ++i) c += (unsigned __int128)s.d[i] + t.d[i], s.d[i] = uint64_t(c), c >>= 64;
                } else {
                    uint64_t br = 0;
                    for (unsigned i = 0; i < L; ++i) {
                        const uint64_t a = s.d[i], b = t.d[i];
                        const uint64_t r = a - b - br;
                        br = (a < b) || (a - b < br);
                        s.d[i] = r;
                    }
                }
            }
        }
        table[m] = s;
    }
}

team *crew = nullptr;
unsigned crew_width = 1;

// p(n) on `width` ranks in storage of exactly the quote; returns the limbs. team_limbs: phase B's large/mid split
// (0: the default; at these sizes every phase B term is a mid term on the ranks)
std::vector<uint64_t> run(u128 n, unsigned width, pn_report &rep, int64_t team_limbs = 0) {
    pn_limits lim;
    lim.threads = width;
    lim.team_limbs = team_limbs;
    pn_plan p;
    CHECK(gate::watched([&] { return pn_query(n, lim, p); }, "pn_query").ok());
    std::vector<uint8_t> mem(p.frame_bytes + 64);
    void *base = mem.data() + (64 - (uintptr_t(mem.data()) & 63)) % 64;
    frame f(base, p.frame_bytes);
    const exec e{f, width > 1 ? team_view{crew, 0, width} : team_view{}};
    std::vector<uint64_t> out(p.limbs);
    const status s = gate::watched([&] { return pn_execute(p, e, out.data(), rep); }, "pn_execute");
    CHECK_MSG(f.peak() <= p.frame_bytes && f.used() == 0, "n %llu: the frame's high-water mark %zu over the quote %llu",
              (unsigned long long)n, f.peak(), (unsigned long long)p.frame_bytes);
    CHECK_MSG(s.ok(), "n %llu: status %d (distance %g radius %g)", (unsigned long long)n, int(s.c), double(rep.distance),
              double(rep.radius));
    out.resize(rep.limbs);
    return out;
}

// p(n)'s decimal digits (from the run's limbs)
std::string decimal(const std::vector<uint64_t> &v, unsigned width) {
    static const uint8_t ascii[10] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
    plan::format_shape fs;
    fs.base = 10, fs.limbs = v.size(), fs.exponent = 0;
    plan::format_plan fp;
    CHECK(plan::format_query(fs, ascii, plan::mul_limits{0, width}, fp).ok());
    std::vector<uint8_t> mem(fp.frame_bytes + 64), out(fp.layout.bytes);
    frame f(mem.data() + (64 - (uintptr_t(mem.data()) & 63)) % 64, fp.frame_bytes);
    const plan::format_result r =
        plan::format_execute(fp, exec{f, width > 1 ? team_view{crew, 0, width} : team_view{}}, out.data(), v.data());
    return std::string(reinterpret_cast<const char *>(out.data()) + r.integer_first,
                       size_t(fp.layout.integer_digits - r.integer_first));
}
// the decimal string to 50 significant digits, rounded to nearest (all of it when shorter): Fungrim's form
std::string round50(const std::string &s) {
    if (s.size() <= 50) return s;
    std::string r = s.substr(0, 50);
    if (s[50] >= '5') {
        size_t i = 50;
        while (i && r[i - 1] == '9') r[--i] = '0';
        if (i) ++r[i - 1];
        else r = "1" + r.substr(0, 49);
    }
    return r;
}
unsigned referenced = 0;
void digest(const pn_refs::digest &d, unsigned width) {
    pn_report rep;
    const std::string s = decimal(run(d.n, width, rep), width);
    const bool ok = s.size() == d.digits && sha256::of(s.data(), s.size()) == d.sha256;
    CHECK_MSG(ok, "p(%llu) on %u ranks: %zu digits %.20s..%.20s, FLINT's %llu %s..%s", (unsigned long long)d.n, width,
              s.size(), s.c_str(), s.size() >= 20 ? s.c_str() + s.size() - 20 : "", (unsigned long long)d.digits, d.first,
              d.last);
    ++referenced;
}
void power(const pn_refs::power &q, unsigned width) {
    u128 n = 1;
    for (unsigned i = 0; i < q.k; ++i) n *= 10;
    pn_report rep;
    const std::string s = decimal(run(n, width, rep), width);
    CHECK_MSG(s.size() == q.digits && round50(s) == q.leading, "p(10^%u) on %u ranks: %zu digits %.50s, Fungrim's %llu %s",
              q.k, width, s.size(), s.c_str(), (unsigned long long)q.digits, q.leading);
    ++referenced;
}

void exact(unsigned n) {
    pn_report rep;
    const std::vector<uint64_t> v = run(n, 1, rep);
    const big &t = table[n];
    unsigned tl = L;
    while (tl && !t.d[tl - 1]) --tl;
    bool same = v.size() == tl;
    for (unsigned i = 0; same && i < tl; ++i) same = v[i] == t.d[i];
    CHECK_MSG(same, "p(%u) differs (limbs %zu vs %u)", n, v.size(), tl);
    if (n > pn_small_max) CHECK_MSG(double(rep.distance) <= double(rep.radius), "p(%u): distance %g radius %g", n,
                                    double(rep.distance), double(rep.radius));
}

// cospi against the fp cosine of pi a / b (pi by the constants engine): both within 2^leps
void cospi_check() {
    std::vector<uint8_t> mem(size_t(1) << 28);
    frame f(mem.data(), mem.size());
    const exec e{f, team_view{}};
    gate::rng r(77);
    const int64_t limbs_set[] = {1, 2, 4, 9, 33, 130, 520};
    // pi to 600 limbs
    series::series_limits sl;
    series::series_switches sw;
    series::constant_plan *cp = f.take<series::constant_plan>(1);
    CHECK(series::constant_query(series::constant_id::pi, -64 * 600 - 128, sl, sw, *cp).ok());
    fp::limb *zp = f.take<fp::limb>(size_t(cp->limbs));
    const fp::fxr rp = series::constant_execute(*cp, e, zp);
    const fp::fx pi{zp, rp.e, rp.ns};
    unsigned checked = 0;
    for (int64_t L : limbs_set)
        for (int t = 0; t < (L > 100 ? 6 : 40); ++t) {
            uint64_t b = t < 10 ? 3 + uint64_t(t) * 7 : 3 + r() % (t < 30 ? 5000 : (1u << 20));
            uint64_t a = 1 + r() % ((b - 1) / 2);
            while (std::gcd(a, b) != 1 || 2 * a >= b) a = 1 + r() % ((b - 1) / 2);
            if (t % 5 == 4) a = 1, b = (uint64_t(1) << (10 + t % 29)) + 1;   // the smallest sine: Newton's worst constant
            const int64_t leps = -64 * L;
            frame_scope sc(f);
            std::vector<fp::limb> z(size_t(L) + 4);
            // the meter, then the run in a frame of exactly its bytes (an odd base): its high-water mark within them
            partitions::detail::ctx<true> mc{1};
            partitions::detail::cospi_run<true>(mc, nullptr, size_t(L), pi, a, b);
            std::vector<uint8_t> cm(mc.peak + 64);
            frame cf(cm.data() + 8 * (t % 7), mc.peak);
            const exec ce{cf, team_view{}};
            partitions::detail::ctx<false> rc_{ce, 1};
            partitions::detail::cospi_run<false>(rc_, z.data(), size_t(L), pi, a, b);
            CHECK_MSG(cf.peak() <= mc.peak && cf.used() == 0, "cospi(%llu / %llu) at %lld limbs: frame %zu over the meter's %llu",
                      (unsigned long long)a, (unsigned long long)b, (long long)L, cf.peak(), (unsigned long long)mc.peak);
            const fp::fx cvv = partitions::detail::view(z.data(), size_t(L), 0);
            const fp::fxr c{cvv.e, cvv.ns};
            // the reference: theta = pi a / b within 2^(leps - 4), cos within 2^(leps - 2)
            fp::limb aw = a, bw = b;
            const fp::fx af{&aw, 1, 1}, bf{&bw, 1, 1};
            std::vector<fp::limb> t1(size_t(L) + 16), th(size_t(L) + 16), rc(size_t(L) + 16), df(size_t(L) + 16);
            fp::fxr o1, o2, o3;
            CHECK(fp::mul(e, o1, t1.data(), pi, af, leps - 4 + 64).ok());
            const fp::fx t1f{t1.data(), o1.e, o1.ns};
            CHECK(fp::div(e, o2, th.data(), t1f, bf, leps - 4).ok());
            const fp::fx thf{th.data(), o2.e, o2.ns};
            CHECK(fp::cos(e, o3, rc.data(), thf, leps - 2).ok());
            const fp::fx cv{z.data(), c.e, c.ns}, rv{rc.data(), o3.e, o3.ns};
            const fp::fxr d = core::fp::sub(df.data(), cv, rv, leps - 4);
            const fp::fx dv{df.data(), d.e, d.ns};
            // |d| < 2^leps + the reference's 2^(leps - 1) + the subtraction's 2^(leps - 4)
            long double dm = 0;   // |d| / 2^leps
            for (int64_t i = fp::len(dv.ns) - 1, j = 0; i >= 0 && j < 2; --i, ++j)
                dm += ldexpl((long double)dv.d[i], int(64 * (dv.e - fp::len(dv.ns) + i) - leps));
            const bool ok = dm < 2.6L;   // cospi within 2 units of B^-L, the reference within 2^(leps - 1)
            CHECK_MSG(ok, "cospi(%llu / %llu) at %lld limbs off", (unsigned long long)a, (unsigned long long)b, (long long)L);
            ++checked;
        }
    std::printf("cospi: %u values against the fp cosine\n", checked);
}

}  // namespace

int main(int argc, char **argv) {
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    cospi_check();
    const double t0 = gate::seconds();
    // the references on one rank: FLINT's digests and Fungrim's p(10^k) (the gate's to 1.2e8 and 10^9; under a
    // sanitizer to 1e6 and 10^6; extended: the larger ones)
    const double ref_top = gate::asan || gate::tsan ? 1.1e6 : 2e8;
    for (const pn_refs::digest &d : pn_refs::digests)
        if (d.extended == extended && (extended || double(d.n) <= ref_top)) digest(d, 1);
    const unsigned kmin = extended ? 10 : 0, kmax = extended ? 13 : gate::asan || gate::tsan ? 6 : 9;
    for (const pn_refs::power &q : pn_refs::fungrim)
        if (q.k >= kmin && q.k <= kmax) power(q, 1);
    exact_upto(20000);
    for (unsigned n = 0; n <= 3000; ++n) exact(n);
    for (int i = 0;; ++i) {
        const unsigned n = unsigned(std::lround(3000.0 * std::exp2(i / 16.0)));
        if (n > 20000) break;
        exact(n);
    }
    // a team of 4 against one rank
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        std::vector<uint8_t> ts;
        if (cpus.size() >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            team_options o;
            o.cpus = cpus.data();
            o.width = unsigned(cpus.size());
            ts.resize(team_storage_bytes(o));
            CHECK(team_prepare(&crew, o, ts.data(), ts.size()).ok());
            crew_width = o.width;
        }
        if (extended && crew) {   // the extended references on the team (Fungrim's to 10^15 there alone)
            for (const pn_refs::digest &d : pn_refs::digests)
                if (d.extended) digest(d, crew_width);
            for (const pn_refs::power &q : pn_refs::fungrim)
                if (q.k >= 10 && q.k <= 15) power(q, crew_width);
        }
        const double top = gate::asan || gate::tsan ? 1e6 : 1e8;
        for (double nd = 1e5; nd <= top; nd *= 10) {
            const u128 n = u128(nd);
            pn_report r1, rw;
            const std::vector<uint64_t> a = run(n, 1, r1);
            if (crew) {
                const std::vector<uint64_t> b = run(n, crew_width, rw);
                CHECK_MSG(a == b, "n %.0f: width %u differs from one rank", nd, crew_width);
                // phase B's terms as large ones (one after the other, products on the team) above 170 work limbs
                const std::vector<uint64_t> c = run(n, crew_width, rw, 170);
                CHECK_MSG(a == c, "n %.0f: the large terms' path differs from the mid terms'", nd);
            }
            std::printf("p(%.0e): %zu limbs, %llu nonzero terms, distance %.3g, radius %.3g\n", nd, a.size(),
                        (unsigned long long)r1.terms_nonzero, double(r1.distance), double(r1.radius));
        }
        if (crew) team_destroy(crew);
    }
    std::printf("pn_gate: %u references (FLINT's digests, Fungrim's p(10^k)), %.2f s\n", referenced, gate::seconds() - t0);
    return gate::finish(extended ? "pn_extended" : "pn_gate");
}
