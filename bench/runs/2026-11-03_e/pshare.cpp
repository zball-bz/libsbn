// Two products with a shared operand under full load (16 / w copies at once, each on its own w ranks): x y1 and x y2 by
// two plain NTT48 runs (prepare + execute each, as ntt48_run) against one prepare, x's forward once and two applies
// (ntt48_forward / ntt48_apply), on the loaded rule's plan of the shape (yn fresh, xn stored). args: w xn yn
#include "plan/ntt48.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include <cstring>
using namespace sbn4; using namespace sbn4::plan;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
    const unsigned w = unsigned(atoi(argv[1])), copies = getenv("ONE") ? 1 : 16 / w;
    const size_t xn = strtoull(argv[2], 0, 10), yn = strtoull(argv[3], 0, 10);
    std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS"))
        for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
    ntt48_plan p;
    unsigned np = 0, width = 1;
    bool flat = false;
    if (ntt48_loaded_candidate(xn + yn, w, np, flat, width)) { if (!ntt48_query_candidate(yn, xn, false, np, flat, p, width).ok()) return 2; }
    else { ntt48_limits l; l.threads = w; if (!ntt48_query(yn, xn, false, l, p).ok()) return 2; }
    if (getenv("ROWS")) p.rows_stored = 1;
    const uint64_t sb = ntt48_spectrum_bytes(p);
    if (!sb) { printf("not storable\n"); return 3; }
    const size_t room = p.table_bytes + p.work_bytes + p.work_alignment + sb + (1 << 20);
    std::vector<double> t0v(copies), t1v(copies);
    std::barrier<> bar(copies);
    std::vector<std::thread> th;
    for (unsigned k = 0; k < copies; ++k)
        th.emplace_back([&, k] {
            std::vector<int> mine(cpus.begin() + k * w, cpus.begin() + k * w + w);
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(mine[0], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
            team *tm = nullptr; std::vector<uint8_t> ts;
            if (w > 1) { team_options o; o.cpus = mine.data(); o.width = w; ts.resize(team_storage_bytes(o)); if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) abort(); }
            const team_view tv = tm ? team_view{tm, 0, w} : team_view{};
            auto *mem = static_cast<uint8_t *>(mmap(nullptr, room, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            madvise(mem, room, MADV_HUGEPAGE);
            for (size_t i = 0; i < room; i += 4096) mem[i] = 0;
            std::vector<core::limb> x(xn), y1(yn), y2(yn), r1(xn + yn + 8), r2(xn + yn + 8);
            uint64_t z = 1234567 + k;
            for (auto *v : {&x, &y1, &y2}) for (auto &q : *v) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; q = z; }
            auto separate = [&] {
                for (auto *yp : {&y1, &y2}) {
                    frame f(mem, room);
                    frame tf(f.take(p.table_bytes, 64), p.table_bytes);
                    const void *h = ntt48_prepare(p, tf, tv);
                    void *work = f.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
                    ntt48_execute(p, h, (yp == &y1 ? r1 : r2).data(), yp->data(), x.data(), work, tv);
                }
            };
            auto shared = [&] {
                frame f(mem, room);
                frame tf(f.take(p.table_bytes, 64), p.table_bytes);
                const void *h = ntt48_prepare(p, tf, tv);
                void *spec = f.take(sb, 64);
                void *work = f.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
                ntt48_forward(p, h, spec, x.data(), work, tv);
                ntt48_apply(p, h, r1.data(), y1.data(), spec, work, tv);
                ntt48_apply(p, h, r2.data(), y2.data(), spec, work, tv);
            };
            separate();
            const std::vector<core::limb> c1 = r1, c2 = r2;
            shared();
            if (c1 != r1 || c2 != r2) { printf("MISMATCH copy %u\n", k); }
            double best0 = 1e9, best1 = 1e9;
            for (int round = 0; round < 3; ++round) {
                bar.arrive_and_wait();
                double t = now(); separate(); best0 = std::min(best0, now() - t);
                bar.arrive_and_wait();
                t = now(); shared(); best1 = std::min(best1, now() - t);
            }
            t0v[k] = best0, t1v[k] = best1;
            if (tm) team_destroy(tm);
        });
    for (auto &t : th) t.join();
    double a = 0, b = 0;
    for (unsigned k = 0; k < copies; ++k) a += t0v[k], b += t1v[k];
    printf("w%u x %zu, y %zu (np %u %s w%u): separate %.3f ms, shared %.3f ms: %.3f\n", w, xn, yn, p.np, p.flat ? "Flat" : "Bailey",
           p.width, 1e3 * a / copies, 1e3 * b / copies, b / a);
}
