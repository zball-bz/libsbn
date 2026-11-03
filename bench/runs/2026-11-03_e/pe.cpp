// e (or another constant) at D digits on W ranks: the plan's blocks, the series with the probe engine's per-width
// walls, then the terminal (ratio: N times coeff, D times divisor, fp::div, + offset) step by step. args: W digits id
#include "api/fp.hpp"
#include "core/word.hpp"
#include "series/constant.hpp"
#include "series/engine.hpp"
#include "series/facts.hpp"
#include "team/team.hpp"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
#include <unistd.h>
namespace sbn4::series {
extern std::atomic<uint64_t> probe_merge_ns[17], probe_serial_ns[17], probe_serial_max[17], probe_fork_ns[17], probe_merge_cnt[17];
extern uint64_t probe_chain[8];
extern uint64_t probe_lo, probe_bailey;
extern std::atomic<uint64_t> probe_sh[6][40] __attribute__((weak)), probe_shw[17][3] __attribute__((weak)), probe_dir[17][2] __attribute__((weak)), probe_room[17][2] __attribute__((weak));
extern std::atomic<uint64_t> probe_forced;
extern std::atomic<uint64_t> probe_prod_ns[17][40] __attribute__((weak)), probe_prod_fill[17][40] __attribute__((weak)), probe_prod_cnt[17][40] __attribute__((weak));
}
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
static fp::fx as_fx(value &v) {
    const int64_t s = ((v.e2 % 64) + 64) % 64, q = (v.e2 - s) / 64;
    if (s) { const fp::limb top = v.p[v.n - 1] >> (64 - s); for (uint64_t i = v.n - 1; i > 0; --i) v.p[i] = v.p[i] << s | v.p[i - 1] >> (64 - s); v.p[0] <<= s; if (top) v.p[v.n++] = top; v.e2 -= s; }
    return fp::fx{v.p, q + int64_t(v.n), uint64_t(v.n) | (v.neg ? fp::sign_bit : 0)};
}
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    const constant_id id = constant_id(argc > 3 ? atoi(argv[3]) : 1);
    const int64_t digits_limbs = int64_t(std::ceil(atof(argv[2]) * std::log2(10.0) / 64));
    if (getenv("LO")) probe_lo = strtoull(getenv("LO"), 0, 10);
    if (getenv("BAILEY")) probe_bailey = strtoull(getenv("BAILEY"), 0, 10);
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS")) for (const char *p = env; *p;) { const int a = int(strtol(p, (char **)&p, 10)); int b = a; if (*p == '-') ++p, b = int(strtol(p, (char **)&p, 10)); for (int c = a; c <= b; ++c) cpus.push_back(c); if (*p == ',') ++p; }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const team_view tv = tm ? team_view{tm, 0, w} : team_view{};
    series_limits lim; lim.threads = w;
    series_switches sw;
    if (getenv("SHARED")) sw.tree.shared = uint8_t(atoi(getenv("SHARED")));
    if (getenv("LEAF")) sw.tree.leaf = uint32_t(atoi(getenv("LEAF")));
    if (getenv("ROUTE")) sw.tree.route = merge_route(atoi(getenv("ROUTE")));
    if (getenv("FRAC")) sw.block_fraction = atof(getenv("FRAC"));
    if (getenv("MINL")) sw.block_min_limbs = strtoull(getenv("MINL"), 0, 10);
    if (getenv("SUFFIX")) sw.exact_suffix = uint8_t(atoi(getenv("SUFFIX")));
    constant_plan cp;
    if (!constant_query(id, -64 * digits_limbs, lim, sw, cp).ok()) return 1;
    const series_plan &p = cp.comp[0];
    std::vector<uint64_t> cut(p.blocks + 1);
    series_blocks(p, cut.data());
    printf("%s %s w%u: terms [%llu, %llu), %u blocks, n_room %llu d_room %llu, frame %.2f GB, est %.3f s\n", constant_name(id), argv[2], w,
           (unsigned long long)p.F.term.begin, (unsigned long long)p.end, p.blocks, (unsigned long long)p.n_room, (unsigned long long)p.d_room,
           cp.frame_bytes / 1e9, p.ns * 1e-9);
    for (unsigned i = 0; i < p.blocks; ++i)
        printf("  block %u [%llu, %llu): T %llu D %llu limbs, kept at start %llu\n", i, (unsigned long long)cut[i], (unsigned long long)cut[i + 1],
               (unsigned long long)series_exact_room(p.F, part::t, cut[i], cut[i + 1]), (unsigned long long)series_exact_room(p.F, part::d, cut[i], cut[i + 1]),
               (unsigned long long)series_kept_words(p.F, p.bits + 1, cut[i], 1));
    if (getenv("PLAN")) return 0;
    const size_t room_bytes = cp.frame_bytes + (size_t(4) << 30);
    uint8_t *room = huge(room_bytes);
    frame f(room, room_bytes);
    const exec e{f, tv};
    std::vector<fp::limb> nb(p.n_room + 3), db(p.d_room + 3), q(cp.room[0] + 2), z(cp.limbs + 2);
    for (size_t i = 0; i < nb.size(); i += 512) nb[i] = 0, db[i] = 0;
    value N{nb.data(), 0, 0, 0, 0}, D{db.data(), 0, 0, 0, 0};
    if (getenv("GAPS")) usleep(400000);
    const double t0 = now();
    series_execute(p, e, N, D);
    const double t1 = now();
    if (getenv("GAPS")) usleep(400000);
    // the ratio terminal as constant_execute runs it (one component)
    if (cp.coeff[0] != 1) { fp::limb c = core::mul_1(N.p, N.p, N.n, fp::limb(cp.coeff[0])); if (c) N.p[N.n++] = c; }
    if (cp.divisor != 1) { fp::limb c = core::mul_1(D.p, D.p, D.n, fp::limb(cp.divisor)); if (c) D.p[D.n++] = c; }
    const fp::fx a = as_fx(N), b = as_fx(D);
    if (getenv("GAPS")) usleep(400000);
    const double t2 = now();
    fp::fxr qr{};
    const status st = fp::div(e, qr, q.data(), a, b, cp.op_leps[0]);
    const double t3 = now();
    fp::fxr zr{};
    if (cp.offset) { const fp::limb o = fp::limb(cp.offset); zr = fp::add(z.data(), fp::fx{q.data(), qr.e, qr.ns}, fp::fx{&o, 1, 1}, cp.op_leps[0] - 256); }
    const double t4 = now();
    printf("[lo %llu bailey %llu forced %llu] series %.3f s, align %.3f s, div %.3f s (ok %d, N %llu D %llu q %lld limbs), offset %.3f s, total %.3f s; z top %016llx\n", (unsigned long long)probe_lo, (unsigned long long)probe_bailey, (unsigned long long)probe_forced.load(), t1 - t0, t2 - t1, t3 - t2, st.ok(),
           (unsigned long long)N.n, (unsigned long long)D.n, (long long)fp::len(qr.ns), t4 - t3, t4 - t0, (unsigned long long)z[fp::len(zr.ns) - 1]);
    for (unsigned k = 1; k <= 16; ++k)
        if (probe_merge_cnt[k] || probe_serial_ns[k])
            printf("  width %2u: merges %5llu, sum %.3f s (/%u = %.3f wall); forks %.3f s; serial sum %.3f s, max %.3f s\n", k,
                   (unsigned long long)probe_merge_cnt[k].load(), 1e-9 * probe_merge_ns[k], w / k, 1e-9 * probe_merge_ns[k] / (w / k), 1e-9 * probe_fork_ns[k],
                   1e-9 * probe_serial_ns[k], 1e-9 * probe_serial_max[k]);
    const char *nm[8] = {"block trees", "N first product", "compact", "D product", "assign D", "N second product", "window+sum", "truncate+release"};
    for (unsigned k = 0; k < 8; ++k) printf("  chain %-17s %.3f s\n", nm[k], 1e-9 * probe_chain[k]);
    if (&probe_sh[0][0]) for (unsigned bb = 0; bb < 40; ++bb)
        if (probe_sh[0][bb] + probe_sh[1][bb] + probe_sh[2][bb] + probe_sh[3][bb] + probe_sh[4][bb])
            printf("  shared 2^%-2u: no route at the bounds %llu, none at the sizes %llu, over the quote %llu, PQ16 %llu, Flat %llu\n", bb,
                   (unsigned long long)probe_sh[0][bb].load(), (unsigned long long)probe_sh[1][bb].load(), (unsigned long long)probe_sh[2][bb].load(),
                   (unsigned long long)probe_sh[3][bb].load(), (unsigned long long)probe_sh[4][bb].load());
    if (&probe_shw[0][0]) for (unsigned k = 1; k <= 16; ++k) if (probe_shw[k][0] + probe_shw[k][1] + probe_shw[k][2]) printf("  shared w%u: none %llu, Flat %llu, Bailey %llu\n", k, (unsigned long long)probe_shw[k][0].load(), (unsigned long long)probe_shw[k][1].load(), (unsigned long long)probe_shw[k][2].load());
    if (&probe_dir[0][0]) for (unsigned k = 1; k <= 16; ++k) if (probe_dir[k][0] + probe_dir[k][1]) printf("  NTT48 shared w%u: direct %llu, copied %llu (rooms %.0f, products %.0f limbs avg)\n", k, (unsigned long long)probe_dir[k][1].load(), (unsigned long long)probe_dir[k][0].load(), probe_dir[k][0] ? double(probe_room[k][0]) / probe_dir[k][0] : 0.0, probe_dir[k][0] ? double(probe_room[k][1]) / probe_dir[k][0] : 0.0);
    if (&probe_prod_cnt[0][0]) for (unsigned k = 1; k <= 16; ++k)
        for (unsigned b = 0; b < 40; ++b)
            if (probe_prod_cnt[k][b])
                printf("  prod w%-2u total 2^%-2u: %7llu calls, %.3f s summed (%.3f wall), DRAM reads %.2f GB = %.2f x output\n", k, b, (unsigned long long)probe_prod_cnt[k][b].load(),
                       1e-9 * probe_prod_ns[k][b], 1e-9 * probe_prod_ns[k][b] / (w / k), 64e-9 * probe_prod_fill[k][b], 64.0 * probe_prod_fill[k][b] / (8.0 * 1.5 * double(1ull << b) * probe_prod_cnt[k][b]));
    if (tm) team_destroy(tm);
}
