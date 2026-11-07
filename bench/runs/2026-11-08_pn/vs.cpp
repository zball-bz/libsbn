#include "partitions/pn.hpp"
#include "team/team.hpp"
#include <gmp.h>
#include <flint/fmpz.h>
#include <flint/partitions.h>
#include <flint/thread_support.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <vector>
using namespace sbn4;
using namespace sbn4::partitions;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    const unsigned W = unsigned(atoi(argv[1]));
    std::vector<int> cpus = {12, 13, 14, 15, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7};
    if (W == 1) cpus = {3};
    team *t = nullptr;
    std::vector<uint8_t> store;
    if (W > 1) {
        team_options o; o.cpus = cpus.data(); o.width = W;
        store.resize(team_storage_bytes(o));
        if (!team_prepare(&t, o, store.data(), store.size()).ok()) return 1;
    }
    flint_set_num_threads(int(W));
    for (int i = 2; i < argc; ++i) {
        const int e10 = atoi(argv[i]);
        u128 n = 1;
        for (int j = 0; j < e10; ++j) n *= 10;
        const int reps = e10 <= 13 ? 3 : 1;
        double tv = 1e30, tf = 1e30;
        std::vector<uint64_t> out;
        mpz_t z; mpz_init(z);
        for (int r = 0; r < reps; ++r) {
            for (int side = 0; side < 2; ++side) {
                const bool v4 = (side == 0) == (r % 2 == 0);
                if (v4) {
                    pn_limits lim; lim.threads = W; lim.memory_bytes = uint64_t(100e9);
                    const double t0 = now();
                    pn_plan p;
                    if (!pn_query(n, lim, p).ok()) return 1;
                    void *mem = mmap(nullptr, p.frame_bytes + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    frame f(mem, p.frame_bytes);
                    out.assign(p.limbs, 0);
                    pn_report rep;
                    if (!pn_execute(p, exec{f, team_view{t, 0, W}}, out.data(), rep).ok()) return 2;
                    tv = std::min(tv, now() - t0);
                    munmap(mem, p.frame_bytes + 4096);
                    out.resize(rep.limbs);
                } else {
                    fmpz_t nn, pp; fmpz_init(nn); fmpz_init(pp);
                    fmpz_set_ui(nn, 10); fmpz_pow_ui(nn, nn, ulong(e10));
                    const double t0 = now();
                    partitions_fmpz_fmpz(pp, nn, 0);
                    tf = std::min(tf, now() - t0);
                    fmpz_get_mpz(z, pp);
                    fmpz_clear(nn); fmpz_clear(pp);
                }
            }
        }
        std::vector<uint64_t> ref(mpz_size(z), 0);
        size_t cnt = 0; mpz_export(ref.data(), &cnt, -1, 8, 0, 0, z); ref.resize(cnt);
        std::printf("10^%d W%u: v4 %.3f s, FLINT %.3f s, v4/FLINT %.3f, results %s\n", e10, W, tv, tf, tv / tf, ref == out ? "equal" : "DIFFER");
        std::fflush(stdout);
        mpz_clear(z);
    }
    if (t) team_destroy(t);
}
