#include "series/catalog.hpp"
#include "series/engine.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
int main(int argc, char **argv) {
    const uint64_t n = argc > 1 ? strtoull(argv[1], 0, 10) : 30000;
    const int split = argc > 2 ? atoi(argv[2]) : 0;
    std::vector<int> cpus = {2, 3, 4, 5};
    cpu_set_t self; CPU_ZERO(&self); CPU_SET(2, &self); sched_setaffinity(0, sizeof self, &self);
    team_options o; o.cpus = cpus.data(); o.width = 4; std::vector<uint8_t> ts(team_storage_bytes(o)); team *tm = nullptr;
    if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    series_facts F{}; series_analyze(getenv("Z") ? zeta3() : chudnovsky(), F);
    const uint64_t a = F.term.begin, b = a + n; const unsigned need = need_t | need_d | need_u;
    std::vector<uint64_t> res[2][3];
    for (int run = 0; run < 2; ++run) {
        series_tree tr; tr.split = tree_split(split), tr.gcd = 0, tr.words = run ? 2 : 0;
        const unsigned w = getenv("W") ? atoi(getenv("W")) : 4;
        if (getenv("NOFORK")) tr.forks = 0;
        if (getenv("LEAF")) tr.leaf = atoi(getenv("LEAF"));
        uint64_t stack = 0;
        const uint64_t qb = series_exact_bytes(F, a, b, need, tr, w, &stack);
        std::vector<uint8_t> room(qb); frame f(room.data(), qb);
        std::vector<uint64_t> tb(series_exact_room(F, part::t, a, b)), db(series_exact_room(F, part::d, a, b)), ub(series_exact_room(F, part::u, a, b));
        node_value out{}; out.t.p = tb.data(), out.d.p = db.data(), out.u.p = ub.data();
        series_exact(F, a, b, need, tr, w > 1 ? exec{f, team_view{tm, 0, w}} : exec{f}, out);
        const value *vs[3] = {&out.t, &out.d, &out.u};
        for (int i = 0; i < 3; ++i) {   // canonical: the mantissa odd
            std::vector<uint64_t> m(vs[i]->p, vs[i]->p + vs[i]->n); int64_t e2 = vs[i]->e2;
            uint64_t z = 0; while (z < m.size() && !m[z]) ++z;
            unsigned bsh = z < m.size() ? __builtin_ctzll(m[z]) : 0;
            std::vector<uint64_t> c;
            for (uint64_t j = z; j < m.size(); ++j) c.push_back(bsh ? (m[j] >> bsh) | (j + 1 < m.size() ? m[j + 1] << (64 - bsh) : 0) : m[j]);
            while (!c.empty() && !c.back()) c.pop_back();
            e2 += int64_t(64 * z + bsh);
            res[run][i] = c; res[run][i].push_back(uint64_t(e2)); res[run][i].push_back(vs[i]->neg);
        }
    }
    for (int i = 0; i < 3; ++i) {
        const auto &x = res[0][i], &y = res[1][i];
        size_t d = 0; while (d < x.size() && d < y.size() && x[d] == y[d]) ++d;
        printf("part %d: sizes %zu %zu e2 %lld %lld neg %llu %llu first diff at %zu\n", i, x.size(), y.size(), (long long)x[x.size()-2], (long long)y[y.size()-2], (unsigned long long)x.back(), (unsigned long long)y.back(), d);
    }
    team_destroy(tm);
}
