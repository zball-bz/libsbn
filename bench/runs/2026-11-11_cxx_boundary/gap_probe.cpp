// R3 diagnostic (README.md here, "what remains"): where the product without a scope still loses to the scoped one once
// both run the same plan. n x n products (and the square at 10^6) on one rank, the new library, five ways:
//   scope      sbn4::Integer mul in a scope (a 4 GiB region; its value stack touched, THP on it: MADV_HUGEPAGE)
//   free       sbn4::Integer mul without a scope (R3: mul_query's first choice, its frame from mimalloc each call)
//   reused     mul_query with no limit, then mul_execute on one buffer of exactly the quote, allocated once (mi_malloc)
//   nopurge    free with mimalloc's purge_delay -1 (freed memory never returned to the OS: no refaults)
//   thp        reused with the buffer MADV_HUGEPAGE (2 MiB pages, as the region's)
// Per way: median of REPS calls (after one warm call), ms, and the minor page faults per call. Usage: gap_probe REPS.
#include "api/mul.hpp"
#include "cxx/integer.hpp"
#include <mimalloc.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <sys/resource.h>
#include <vector>

using sbn4::Integer;
using sbn4::cxx::limb;
namespace cx = sbn4::cxx;
namespace pl = sbn4::plan;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
long minflt() {
    rusage u;
    getrusage(RUSAGE_SELF, &u);
    return u.ru_minflt;
}
uint64_t S = 0x9e3779b97f4a7c15ull;
Integer rint(size_t n) {
    std::vector<limb> d(n);
    for (auto &w : d) S ^= S << 13, S ^= S >> 7, S ^= S << 17, w = S;
    d[n - 1] |= limb(1) << 63;
    return Integer::from_limbs(d.data(), n, false);
}
template <class F> void timed(const char *what, size_t n, int reps, F &&f) {
    f();
    std::vector<double> t;
    const long f0 = minflt();
    for (int r = 0; r < reps; ++r) {
        const double t0 = now();
        f();
        t.push_back(1e3 * (now() - t0));
    }
    std::sort(t.begin(), t.end());
    std::printf("%s n %zu: %.3f ms, %.0f minor faults per call\n", what, n, t[t.size() / 2], double(minflt() - f0) / reps);
    std::fflush(stdout);
}
}  // namespace

int main(int argc, char **argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 9;
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(4) << 30;
    if (!reg.create(o).ok()) return 2;
    for (size_t n : {140000, 400000, 1000000}) {
        for (bool sq : {false, true}) {
            if (sq && n != 1000000) continue;
            const Integer a = rint(n), b = sq ? a : rint(n);
            Integer r = rint(2 * n + 8);
            const char *nm = sq ? "sqr" : "mul";
            char what[64];
            std::snprintf(what, sizeof what, "%s scope  ", nm);
            auto prod = [&] { sq ? cx::sqr(r, a) : cx::mul(r, a, b); };
            timed(what, n, reps, [&] { cx::scope s(reg); prod(); });
            std::snprintf(what, sizeof what, "%s free   ", nm);
            timed(what, n, reps, prod);
            pl::mul_plan p;
            if (!pl::mul_query(n, n, sq, {0, 1}, p).ok()) return 3;
            for (int thp = 0; thp < 2; ++thp) {
                void *buf = mi_malloc_aligned(p.frame_bytes, 1 << 21);
                if (thp) madvise(buf, p.frame_bytes, MADV_HUGEPAGE);
                sbn4::frame fr(buf, size_t(p.frame_bytes));
                const sbn4::exec e{fr, {}};
                std::snprintf(what, sizeof what, "%s %s", nm, thp ? "thp    " : "reused ");
                timed(what, n, reps, [&] { pl::mul_execute(p, e, const_cast<limb *>(r.limbs()), a.limbs(), sq ? a.limbs() : b.limbs()); });
                mi_free(buf);
            }
            mi_option_set(mi_option_purge_delay, -1);
            std::snprintf(what, sizeof what, "%s nopurge", nm);
            timed(what, n, reps, prod);
            mi_option_set(mi_option_purge_delay, 10);
        }
    }
}
