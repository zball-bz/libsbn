// SPDX-License-Identifier: LGPL-3.0-or-later
// Research probe on the pinned y-cruncher binary (README §6): entered by launch.gdb like yc_mul.cpp, then
//  1. prints its multiplier list (0x129bde0: [maximum words, object] pairs) with each object's vtable and the
//     addresses of its plan / square / multiply methods (slots 12, 13, 16), and the plan words for a size;
//  2. waits for $PROBE_GO to exist (the runner attaches perf to this pid first), then repeats one product
//     ($PROBE_OP mul|sqr, $PROBE_N limbs) for $PROBE_SECONDS on the CPU in $PROBE_CPU, and prints ns/call.
// No y-cruncher code is included; only its entries are called.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <sched.h>
#include <unistd.h>
#include <vector>
extern "C" {
__attribute__((visibility("default"))) const uint64_t *yc_root_recipe = nullptr;
}
namespace {
using U = uint64_t;
struct BF { U *data; U n; int64_t exponent; U positive; U *storage; U capacity; U spare[10]; };
struct BI { U *data; U n; U positive; U *storage; U capacity; U spare[10]; };
using Multiply = void (*)(BF *, const U *, U, const BF *, const BF *);
using Square = void (*)(BI *, const U *, const BI *);
using Make = void (*)(const U *, U *, U, U);
U ctx[16];
U now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return U(t.tv_sec) * 1000000000u + U(t.tv_nsec); }
const U *object_for(U words) {
    const U *list = reinterpret_cast<const U *>(0x129bde0);
    for (const U *p = reinterpret_cast<const U *>(list[0]); p < reinterpret_cast<const U *>(list[1]); p += 2)
        if (words <= p[0]) return reinterpret_cast<const U *>(p[1]);
    return nullptr;
}
void pin(int cpu) {
    cpu_set_t m; CPU_ZERO(&m); CPU_SET(cpu, &m);
    DIR *d = opendir("/proc/self/task");
    while (d) { auto *e = readdir(d); if (!e) break; const int tid = atoi(e->d_name); if (tid > 0) sched_setaffinity(tid, sizeof m, &m); }
    if (d) closedir(d);
}
}  // namespace

extern "C" __attribute__((visibility("default"), noreturn)) void yc_newton_entry(const uint64_t *captured) {
    FILE *f = fopen("/proc/self/status", "r"); char line[256]; int tracer = -1;
    while (f && fgets(line, sizeof line, f)) if (sscanf(line, "TracerPid: %d", &tracer) == 1) break;
    if (f) fclose(f);
    if (tracer != 0) _exit(90);
    memcpy(ctx, captured, sizeof ctx);
    FILE *o = fopen(getenv("YC_RESULT"), "w");
    if (!o) _exit(92);
    const U n = strtoull(getenv("PROBE_N"), nullptr, 10);
    const bool square = !strcmp(getenv("PROBE_OP"), "sqr");
    const double seconds = atof(getenv("PROBE_SECONDS"));
    const U *list = reinterpret_cast<const U *>(0x129bde0);
    fprintf(o, "{\"kind\":\"ctx\",\"workers\":%lu}\n", ctx[0]);
    for (const U *p = reinterpret_cast<const U *>(list[0]); p < reinterpret_cast<const U *>(list[1]); p += 2) {
        const U *obj = reinterpret_cast<const U *>(p[1]);
        const U *vt = reinterpret_cast<const U *>(obj[0]);
        fprintf(o, "{\"kind\":\"list\",\"max_words\":%lu,\"object\":\"%#lx\",\"vtable\":\"%#lx\",\"plan\":\"%#lx\",\"square\":\"%#lx\",\"multiply\":\"%#lx\"}\n",
                p[0], p[1], obj[0], vt[12], vt[13], vt[16]);
    }
    const U words = 2 * n;
    alignas(128) U plan[128]{};
    const U *obj = object_for(words);
    reinterpret_cast<Make>(reinterpret_cast<const U *>(obj[0])[12])(obj, plan, ctx[0], words);
    fprintf(o, "{\"kind\":\"plan\",\"words\":%lu,\"object\":\"%#lx\",\"plan\":[", words, U(obj));
    for (int j = 0; j < 16; ++j) fprintf(o, "%s\"%#lx\"", j ? "," : "", plan[j]);
    fprintf(o, "]}\n");
    fflush(o);
    U space = 0;
    for (U w = words - 2; w <= words + 2; ++w) {
        const U *ob = object_for(w); alignas(128) U pl[128]{};
        reinterpret_cast<Make>(reinterpret_cast<const U *>(ob[0])[12])(ob, pl, ctx[0], w);
        if (2 * pl[3] + pl[4] > space) space = 2 * pl[3] + pl[4];
    }
    const U pool_bytes = (space + 8192) / 4096 * 4096;
    void *pool = aligned_alloc(4096, pool_bytes);
    memset(pool, 0, pool_bytes);
    ctx[5] = reinterpret_cast<U>(pool); ctx[6] = pool_bytes;
    std::vector<U> a(n), b(n), out(2 * n + 16);
    U s = 0x9e3779b97f4a7c15u;
    for (U j = 0; j < n; ++j) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; a[j] = s; s ^= s << 13; s ^= s >> 7; s ^= s << 17; b[j] = s; }
    a[n - 1] |= U(1) << 63; b[n - 1] |= U(1) << 63;
    pin(atoi(getenv("PROBE_CPU")));
    const char *go = getenv("PROBE_GO");
    for (int k = 0; k < 20000 && access(go, F_OK); ++k) usleep(1000);
    U calls = 0;
    const U t0 = now(), limit = U(seconds * 1e9);
    do {
        for (int k = 0; k < 16; ++k) {
            if (square) {
                BI x{a.data(), n, 1, a.data(), n, {}}, r{out.data(), 0, 1, out.data(), 2 * n, {}};
                reinterpret_cast<Square>(0x48ba20)(&r, ctx, &x);
            } else {
                BF x{a.data(), n, 0, 1, a.data(), n, {}}, y{b.data(), n, 0, 1, b.data(), n, {}}, r{out.data(), 0, 0, 1, out.data(), 2 * n, {}};
                reinterpret_cast<Multiply>(0x481b50)(&r, ctx, 2 * n, &x, &y);
            }
        }
        calls += 16;
    } while (now() - t0 < limit);
    const U t1 = now();
    fprintf(o, "{\"kind\":\"loop\",\"op\":\"%s\",\"n\":%lu,\"calls\":%lu,\"ns_per_call\":%.1f,\"pool_bytes\":%lu}\n",
            square ? "sqr" : "mul", n, calls, double(t1 - t0) / double(calls), pool_bytes);
    fprintf(o, "{\"kind\":\"end\",\"status\":\"done\"}\n");
    fclose(o);
    _exit(0);
}
