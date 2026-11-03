// NTT48 candidates under full load (docs/design/bsplit.md 3.10): 16 / w copies at once, each on its own w ranks (CPUs
// SBN_PERF_CPUS in order, copy k on ranks k w .. k w + w - 1), every copy the same candidate on its own x x x product.
// Candidates: the composite's unloaded plan (mul_query at threads w, mul_execute: the L tier incl. a fold) and NTT48
// np 6..9 Flat / Bailey forced on w ranks (prepare + execute a call, as ntt48_run); only where the unloaded plan is
// NTT48. Per (x, candidate): one warm call, reps calls of about 30 ms per copy, 3 rounds in rotated order; the value
// the median over rounds of the copies' mean ns a call. One JSON line per x.
// args: w i_lo i_hi (x = round(2^(i / 16)))
#include "api/mul.hpp"
#include "plan/ntt48.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>
using namespace sbn4;
using namespace sbn4::plan;

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

struct cand {
    std::string name;
    bool deflt;
    mul_plan mp;
    ntt48_plan np;
    uint64_t bytes;
};

struct copy_state {
    team *tm = nullptr;
    std::vector<uint8_t> ts;
    uint8_t *room = nullptr;
    size_t cap = 0;
    std::vector<limb> a, b, r;
};

int main(int argc, char **argv) {
    const unsigned w = unsigned(atoi(argv[1])), copies = 16 / w;
    const int ilo = atoi(argv[2]), ihi = atoi(argv[3]);
    std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS"))
        for (const char *p = env; *p;) {
            const int a = int(strtol(p, (char **)&p, 10));
            int b = a;
            if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10));
            for (int c = a; c <= b; ++c) cpus.push_back(c);
            if (*p == ',') ++p;
        }
    if (cpus.size() < 16) return 2;
    std::vector<copy_state> cs(copies);
    // the command the copies run: cmd(k) per copy between two barriers
    std::function<void(unsigned)> cmd;
    bool stop = false;
    std::barrier<> start(copies + 1), done(copies + 1);
    std::vector<std::thread> th;
    for (unsigned k = 0; k < copies; ++k)
        th.emplace_back([&, k] {
            std::vector<int> mine(cpus.begin() + k * w, cpus.begin() + k * w + w);
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(mine[0], &s);
            pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            if (w > 1) {
                team_options o;
                o.cpus = mine.data();
                o.width = w;
                cs[k].ts.resize(team_storage_bytes(o));
                if (!team_prepare(&cs[k].tm, o, cs[k].ts.data(), cs[k].ts.size()).ok()) abort();
            }
            for (;;) {
                start.arrive_and_wait();
                if (stop) break;
                cmd(k);
                done.arrive_and_wait();
            }
            if (cs[k].tm) team_destroy(cs[k].tm);
        });
    auto all = [&](std::function<void(unsigned)> f) {
        cmd = std::move(f);
        start.arrive_and_wait();
        done.arrive_and_wait();
    };
    std::vector<double> per(copies);
    for (int i = ilo; i <= ihi; ++i) {
        const size_t x = size_t(std::llround(std::pow(2.0, i / 16.0)));
        if (i > ilo && x == size_t(std::llround(std::pow(2.0, (i - 1) / 16.0)))) continue;
        std::vector<cand> c;
        {
            cand d{"default", true, {}, {}, 0};
            if (!mul_query(x, x, false, mul_limits{0, w}, d.mp).ok()) return 3;
            const mul_info inf = mul_describe(d.mp);
            if (inf.algorithm != mul_algorithm::ntt48_flat && inf.algorithm != mul_algorithm::ntt48_bailey &&
                inf.algorithm != mul_algorithm::ntt48_fold) {
                printf("{\"w\":%u,\"x\":%zu,\"skip\":\"%s\"}\n", w, x, mul_algorithm_name(inf.algorithm));
                fflush(stdout);
                continue;
            }
            d.bytes = d.mp.frame_bytes;
            d.name = "default";
            c.push_back(d);
            char desc[96];
            snprintf(desc, sizeof desc, "%s np%u w%u", mul_algorithm_name(inf.algorithm), inf.np, inf.width);
            c[0].name = "default";
            printf("{\"w\":%u,\"x\":%zu,\"default_plan\":\"%s\",", w, x, desc);
        }
        for (unsigned np = 6; np <= 9; ++np)
            for (bool flat : {true, false}) {
                cand d{"np" + std::to_string(np) + (flat ? ".flat" : ".bailey"), false, {}, {}, 0};
                if (!ntt48_query_candidate(x, x, false, np, flat, d.np, w).ok()) continue;
                d.bytes = ntt48_frame_takes(d.np);
                c.push_back(d);
            }
        uint64_t need = 0;
        for (const cand &d : c) need = std::max(need, d.bytes);
        need += 1 << 20;
        all([&](unsigned k) {
            copy_state &s = cs[k];
            if (s.cap < need) {
                if (s.room) munmap(s.room, s.cap);
                s.cap = need + need / 4;
                s.room = static_cast<uint8_t *>(mmap(nullptr, s.cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                madvise(s.room, s.cap, MADV_HUGEPAGE);
                for (size_t j = 0; j < s.cap; j += 4096) s.room[j] = 0;
            }
            s.a.resize(x), s.b.resize(x), s.r.resize(2 * x);
            uint64_t z = 88172645463325252ull + k + x;
            for (size_t j = 0; j < x; ++j) {
                z ^= z << 13, z ^= z >> 7, z ^= z << 17, s.a[j] = z;
                z ^= z << 13, z ^= z >> 7, z ^= z << 17, s.b[j] = z;
            }
        });
        auto call = [&](unsigned k, const cand &d) {
            copy_state &s = cs[k];
            frame f(s.room, s.cap);
            const team_view tv = s.tm ? team_view{s.tm, 0, w} : team_view{};
            if (d.deflt) {
                mul_execute(d.mp, exec{f, tv}, s.r.data(), s.a.data(), s.b.data());
                return;
            }
            frame tables(f.take(d.np.table_bytes, 64), d.np.table_bytes);
            const void *h = ntt48_prepare(d.np, tables, tv);
            void *work = f.take(d.np.work_bytes, d.np.work_alignment < 64 ? 64 : d.np.work_alignment);
            ntt48_execute(d.np, h, s.r.data(), s.a.data(), s.b.data(), work, tv);
        };
        std::vector<std::vector<double>> rounds(c.size());
        std::vector<unsigned> reps(c.size(), 0);
        for (unsigned round = 0; round < 3; ++round)
            for (size_t j0 = 0; j0 < c.size(); ++j0) {
                const size_t j = (j0 + round) % c.size();
                if (!reps[j]) {   // calibration: one warm call, timed
                    all([&](unsigned k) {
                        const double t0 = now();
                        call(k, c[j]);
                        per[k] = now() - t0;
                    });
                    const double t1 = *std::max_element(per.begin(), per.end());
                    reps[j] = unsigned(std::max(1.0, std::round(0.03 / t1)));
                }
                all([&](unsigned k) {
                    call(k, c[j]);   // warm
                    const double t0 = now();
                    for (unsigned q = 0; q < reps[j]; ++q) call(k, c[j]);
                    per[k] = (now() - t0) / reps[j];
                });
                double m = 0;
                for (double v : per) m += v;
                rounds[j].push_back(1e9 * m / copies);
            }
        printf("\"ns\":{");
        for (size_t j = 0; j < c.size(); ++j) {
            std::sort(rounds[j].begin(), rounds[j].end());
            printf("%s\"%s\":%.0f", j ? "," : "", c[j].name.c_str(), rounds[j][1]);
        }
        printf("}}\n");
        fflush(stdout);
    }
    stop = true;
    start.arrive_and_wait();
    for (auto &t : th) t.join();
}
