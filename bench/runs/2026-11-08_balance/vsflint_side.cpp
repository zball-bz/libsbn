// p(10^e) on one side per process (v4 or FLINT), W threads: wall time, peak RSS (VmHWM) over the RSS before, a result hash
#include "partitions/pn.hpp"
#include "team/team.hpp"
#include <gmp.h>
#include <flint/fmpz.h>
#include <flint/partitions.h>
#include <flint/thread_support.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
using namespace sbn4::partitions;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long status_kb(const char *key) {
    FILE *f = std::fopen("/proc/self/status", "r");
    char line[256];
    long v = -1;
    while (std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, std::strlen(key))) v = std::atol(line + std::strlen(key));
    std::fclose(f);
    return v;
}
static unsigned long long hash(const uint64_t *p, size_t n) {
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
int main(int argc, char **argv) {
    const bool v4 = !std::strcmp(argv[1], "v4");
    const int e10 = atoi(argv[2]);
    const unsigned W = unsigned(atoi(argv[3]));
    const double limit_gb = argc > 4 ? atof(argv[4]) : 0;
    u128 n = 1;
    for (int j = 0; j < e10; ++j) n *= 10;
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    team *t = nullptr;
    std::vector<uint8_t> store;
    if (v4 && W > 1) {
        team_options o; o.cpus = cpus.data(); o.width = W;
        store.resize(team_storage_bytes(o));
        std::memset(store.data(), 0, store.size());
        if (!team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    }
    if (!v4) flint_set_num_threads(int(W));
    const long base = status_kb("VmRSS:");
    double tm = 0;
    unsigned long long h = 0;
    size_t limbs = 0;
    double quote = 0;
    if (v4) {
        pn_limits lim; lim.threads = W; lim.memory_bytes = uint64_t(limit_gb * 1e9);
        const double t0 = now();
        pn_plan p;
        if (!pn_query(n, lim, p).ok()) return 2;
        void *mem = mmap(nullptr, p.frame_bytes + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        std::vector<uint64_t> out(p.limbs, 0);
        frame f(mem, p.frame_bytes);
        pn_report rep;
        if (!pn_execute(p, exec{f, team_view{t, 0, W}}, out.data(), rep).ok()) return 3;
        tm = now() - t0;
        limbs = rep.limbs, h = hash(out.data(), rep.limbs), quote = p.frame_bytes / 1e9;
        munmap(mem, p.frame_bytes + 4096);
    } else {
        fmpz_t nn, pp; fmpz_init(nn); fmpz_init(pp);
        fmpz_set_ui(nn, 10); fmpz_pow_ui(nn, nn, ulong(e10));
        const double t0 = now();
        partitions_fmpz_fmpz(pp, nn, 0);
        tm = now() - t0;
        mpz_t z; mpz_init(z); fmpz_get_mpz(z, pp);
        std::vector<uint64_t> ref(mpz_size(z), 0);
        size_t cnt = 0; mpz_export(ref.data(), &cnt, -1, 8, 0, 0, z);
        limbs = cnt, h = hash(ref.data(), cnt);
    }
    const long peak = status_kb("VmHWM:");
    std::printf("%s 10^%d W%u%s: %.3f s, peak RSS %.2f GB (before %.2f GB, run %.2f GB)%s, %zu limbs, hash %016llx\n", v4 ? "v4   " : "FLINT", e10, W,
                v4 && limit_gb > 0 ? (std::string(" limit ") + argv[4] + " GB").c_str() : "", tm, peak / 1048576.0, base / 1048576.0,
                (peak - base) / 1048576.0, v4 ? (std::string(", quote ") + std::to_string(quote).substr(0, 5) + " GB").c_str() : "", limbs, h);
    if (t) team_destroy(t);
}
