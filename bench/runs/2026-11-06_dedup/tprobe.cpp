// Scratch timing probe (dedup ABBA): fresh calls of the planned functions, median of 15 / 7 / 3 calls by size, on one
// rank or a team. usage: tprobe W CPUS K... (CPUS: comma list, the first one the caller's; FNS env: comma list)
#include "api/fp.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace {
using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
namespace pl = sbn4::plan;
uint64_t rs = 0x2545f4914f6cdd1dull;
uint64_t rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return rs;
}
double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) * 1e6 + double(t.tv_nsec) * 1e-3;
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const unsigned w = unsigned(std::atoi(argv[1]));
    std::vector<int> cpus;
    for (char *p = argv[2]; *p;) {
        cpus.push_back(int(std::strtol(p, &p, 10)));
        if (*p == ',') ++p;
    }
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    sbn4::region reg;
    sbn4::region_options ro;
    ro.bytes = uint64_t(1) << 32;
    if (!reg.create(ro).ok()) return 1;
    sbn4::team *tm = nullptr;
    std::vector<uint8_t> store;
    if (w > 1) {
        sbn4::team_options o;
        o.cpus = cpus.data();
        o.width = w;
        store.resize(sbn4::team_storage_bytes(o));
        if (!sbn4::team_prepare(&tm, o, store.data(), store.size()).ok()) return 1;
    }
    const size_t memn = size_t(6) << 30;
    uint8_t *mem = static_cast<uint8_t *>(mmap(nullptr, memn, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    const char *fe = std::getenv("FNS");
    std::string fns = fe ? fe : "exp,log,sin,atan,asin,atan2,sinh,atanh";
    std::vector<std::string> fl;
    for (size_t a = 0; a <= fns.size();) {
        size_t b = fns.find(',', a);
        if (b == std::string::npos) b = fns.size();
        fl.push_back(fns.substr(a, b - a));
        a = b + 1;
    }
    for (int i = 3; i < argc; ++i) {
        const int64_t k = std::atoll(argv[i]);
        std::vector<limb> xd(size_t(k) + 2), yd(size_t(k) + 2), z(size_t(k) + 64);
        for (auto &v : xd) v = rnd();
        for (auto &v : yd) v = rnd();
        xd.back() |= limb(1) << 63, yd.back() |= limb(1) << 63;
        const fx x{xd.data(), 0, uint64_t(k + 2)}, y{yd.data(), 0, uint64_t(k + 2)};
        std::printf("W%u k %lld:", w, (long long)k);
        for (const std::string &f : fl) {
            const int reps = k <= 4200 ? 15 : k <= 16384 ? 7 : 3;
            std::vector<double> t;
            for (int r = 0; r < reps; ++r) {
                sbn4::frame fr(mem, memn);
                const sbn4::exec e = w <= 1 ? reg.exec() : sbn4::exec{fr, sbn4::team_view{tm, 0, w}};
                fxr out{};
                const int64_t top = f == "log" ? sbn4::fp::log_top(x) : 1;
                const int64_t leps = 64 * (top - k) + 2;
                sbn4::status st;
                const double t0 = now();
                if (f == "exp") st = pl::fp_exp_fresh(e, out, z.data(), x, 64 * (sbn4::fp::exp_top(x) - k) + 2, false);
                else if (f == "log") st = pl::fp_log_fresh(e, out, z.data(), x, leps, false);
                else if (f == "sin") st = pl::fp_trig_fresh(e, out, z.data(), x, 64 * (sbn4::fp::sin_top(x) - k) + 2, pl::fp_trig_fn::sin);
                else if (f == "atan") st = pl::fp_trig_fresh(e, out, z.data(), x, 64 * (sbn4::fp::atan_top(x) - k) + 2, pl::fp_trig_fn::atan);
                else if (f == "asin") st = pl::fp_trig_fresh(e, out, z.data(), x, 64 * (sbn4::fp::asin_top(x) - k) + 2, pl::fp_trig_fn::asin);
                else if (f == "atan2") st = pl::fp_atan2_fresh(e, out, z.data(), y, x, 64 * (sbn4::fp::atan2_top(y, x) - k) + 2);
                else if (f == "sinh") st = pl::fp_hyp_fresh(e, out, z.data(), x, 64 * (sbn4::fp::sinh_top(x) - k) + 2, pl::fp_hyp_fn::sinh);
                else st = pl::fp_hyp_fresh(e, out, z.data(), x, 64 * (sbn4::fp::atanh_top(x) - k) + 2, pl::fp_hyp_fn::atanh);
                t.push_back(now() - t0);
                if (!st.ok()) return std::printf(" FAIL %s\n", f.c_str()), 1;
            }
            std::sort(t.begin(), t.end());
            std::printf(" %s %.1f", f.c_str(), t[t.size() / 2]);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}
