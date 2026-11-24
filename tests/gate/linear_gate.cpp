// SPDX-License-Identifier: LGPL-3.0-or-later
// The linear passes on a team (plan/linear.hpp): exec_add_on, exec_sub_on, exec_rsub_on, exec_complement_on and
// exec_lshift_on on up to 8 ranks against the caller alone, on lengths across exec_copy_min (the team's threshold) and
// on operands that carry or borrow across every part (all ones, all zeros), the results and the carries out.
#include "plan/linear.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <sched.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::plan;

int main() {
    const double t0 = gate::seconds();
    gate::rng g(20261105);
    team *tm = nullptr;
    std::vector<uint8_t> ts;
    unsigned width = 1;
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 8; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (cpus.size() >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            sched_setaffinity(0, sizeof self, &self);
            team_options o;
            o.cpus = cpus.data();
            o.width = unsigned(cpus.size());
            ts.resize(team_storage_bytes(o));
            CHECK(team_prepare(&tm, o, ts.data(), ts.size()).ok());
            width = o.width;
        }
    }
    std::vector<uint8_t> room(1 << 16);
    frame f(room.data(), room.size());
    const exec alone{f}, on{f, tm ? team_view{tm, 0, width} : team_view{}};
    bool ok = true;
    unsigned cases = 0;
    for (size_t n : {size_t(100), exec_copy_min - 1, exec_copy_min, exec_copy_min + 7, size_t(20000), size_t(65537)}) {
        for (unsigned kind = 0; kind < 4; ++kind) {   // random, all ones, all zeros, random with long runs of ones
            auto fill = [&](std::vector<limb> &v, unsigned k) {
                for (auto &x : v) x = k == 1 ? ~limb(0) : k == 2 ? 0 : g();
                if (k == 3)
                    for (size_t i = 0; i < v.size(); ++i)
                        if ((i / 1000) % 2) v[i] = ~limb(0);
            };
            std::vector<limb> a(n + 3), b(n), r1, r2;
            fill(a, kind), fill(b, kind == 2 ? 1 : kind);
            const size_t rn = n + 3;
            // r += b, r -= b over rn limbs
            for (unsigned op = 0; op < 2; ++op) {
                r1 = a, r2 = a;
                const limb c1 = op ? exec_sub_on(alone, r1.data(), rn, b.data(), n) : exec_add_on(alone, r1.data(), rn, b.data(), n);
                const limb c2 = gate::watched([&] { return op ? exec_sub_on(on, r2.data(), rn, b.data(), n) : exec_add_on(on, r2.data(), rn, b.data(), n); },
                                              "exec_add / exec_sub on the team");
                ok = ok && r1 == r2 && c1 == c2;
                ++cases;
            }
            // r = b - r over n limbs
            r1.assign(a.begin(), a.begin() + n), r2 = r1;
            const limb d1 = exec_rsub_on(alone, r1.data(), b.data(), n), d2 = exec_rsub_on(on, r2.data(), b.data(), n);
            ok = ok && r1 == r2 && d1 == d2;
            // ~b, b << bits
            r1.assign(n, 0), r2.assign(n, 0);
            exec_complement_on(alone, r1.data(), b.data(), n), exec_complement_on(on, r2.data(), b.data(), n);
            ok = ok && r1 == r2;
            for (unsigned bits : {1u, 13u, 63u}) {
                r1.assign(n, 0), r2.assign(n, 0);
                const limb s1 = exec_lshift_on(alone, r1.data(), b.data(), n, bits), s2 = exec_lshift_on(on, r2.data(), b.data(), n, bits);
                ok = ok && r1 == r2 && s1 == s2;
                // in-place left shift against out-of-place
                std::vector<limb> ip1 = b, ip2 = b;
                const limb p1 = exec_lshift_inplace_on(alone, ip1.data(), n, bits);
                const limb p2 = exec_lshift_inplace_on(on, ip2.data(), n, bits);
                ok = ok && ip1 == r1 && ip2 == r1 && p1 == s1 && p2 == s1;
                // r += b << bits on team against caller alone
                std::vector<limb> al1 = a, al2 = a;
                const limb c1 = exec_add_lshift_on(alone, al1.data(), rn, b.data(), n, bits);
                const limb c2 = exec_add_lshift_on(on, al2.data(), rn, b.data(), n, bits);
                ok = ok && al1 == al2 && c1 == c2;
            }
            cases += 11;
        }
    }
    CHECK(ok);
    CHECK(cases > 100);
    if (tm) team_destroy(tm);
    std::printf("linear_gate: %u cases on %u ranks against the caller alone; %.2f s\n", cases, width, gate::seconds() - t0);
    return gate::finish("linear_gate");
}
