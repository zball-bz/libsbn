// fp::div at e's terminal shape (N 51905127, D 49870709 limbs, its leps at 10^9 digits) on W ranks, with the
// instrumented fp.cpp's steps; then M(k) and M(h) (sbn4::mul) on the same ranks. args: W [scale: sizes / scale]
#include "api/fp.hpp"
#include "api/mul.hpp"
#include "series/constant.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
namespace sbn4::plan { extern double probe_div[8], probe_inv[70][4]; extern long probe_inv_n[70]; }
using namespace sbn4;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
static void fill(std::vector<core::limb> &v, uint64_t s) { for (auto &x : v) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; x = s; } v.back() |= core::limb(1) << 62; }
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    const double scale = argc > 2 ? atof(argv[2]) : 1;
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
    series::series_limits lim; lim.threads = w;
    series::constant_plan cp;
    const int64_t n9 = int64_t(std::ceil(1e9 / scale * std::log2(10.0) / 64));
    if (!series::constant_query(series::constant_id::e, -64 * n9, lim, series::series_switches{}, cp).ok()) return 1;
    const size_t na = size_t(51905127 / scale), nb = size_t(49870709 / scale);
    std::vector<core::limb> A(na), B(nb);
    fill(A, 11), fill(B, 22);
    const fp::fx a{A.data(), 1, na}, b{B.data(), 1, nb};
    const int64_t leps = cp.op_leps[0];
    const int64_t k = fp::div_need(a, b, leps), h = (k + 4) / 2;
    std::vector<core::limb> z(k + 16);
    const size_t room = size_t(24) << 30;
    uint8_t *mem = huge(room);
    frame f(mem, room);
    const exec e{f, tv};
    fp::fxr out{};
    double td = 1e9;
    for (int r = 0; r < 2; ++r) {
        for (auto &x : plan::probe_div) x = 0;
        for (auto &l : plan::probe_inv) for (auto &x : l) x = 0;
        const double t0 = now();
        if (!fp::div(e, out, z.data(), a, b, leps).ok()) return 3;
        td = std::min(td, now() - t0);
    }
    std::vector<core::limb> X(k + 0), Y(k + 0), R(2 * k + 0);
    fill(X, 33), fill(Y, 44);
    double mk = 1e9, mh = 1e9;
    for (int r = 0; r < 2; ++r) {
        double t0 = now();
        if (!sbn4::mul(e, R.data(), X.data(), size_t(k), Y.data(), size_t(k)).ok()) return 4;
        mk = std::min(mk, now() - t0);
        t0 = now();
        if (!sbn4::mul(e, R.data(), X.data(), size_t(h), Y.data(), size_t(h)).ok()) return 4;
        mh = std::min(mh, now() - t0);
    }
    printf("w%u k %lld (h %lld): div %.4f s = %.2f M(k) = %.2f M(h); M(k) %.4f s, M(h) %.4f s (M(k)/M(h) %.2f)\n", w, (long long)k, (long long)h, td, td / mk, td / mh, mk, mh, mk / mh);
    const char *nm[6] = {"inverse y (h)", "q0 = high(a_h, y)", "residual mulmid (k+3)xh", "sub_from + negate (serial)", "H = high(r, y)", "update + copies"};
    for (int i = 0; i < 6; ++i) printf("  %-28s %.4f s = %.2f M(h)\n", nm[i], plan::probe_div[i], plan::probe_div[i] / mh);
    for (int i = 0; i < 70; ++i)
        if (plan::probe_inv[i][0] + plan::probe_inv[i][1] > 0.0005)
            printf("  inv level n %9ld: mulmid %.4f, high %.4f, residual sign %.4f, update %.4f s\n", plan::probe_inv_n[i], plan::probe_inv[i][0], plan::probe_inv[i][1], plan::probe_inv[i][2], plan::probe_inv[i][3]);
    if (tm) team_destroy(tm);
}
