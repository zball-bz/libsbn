// scratch probe: a constant's decimal digits (query + execute, digits mode), checked against y-cruncher's check digits
// args: width name digits...   env ROUNDS (default 1)
#include "series/constant.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <string>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
struct cp { const char *name; constant_id id; const char *d[5]; };   // at 1e5, 1e6, 1e7, 1e8 (y-cruncher Binaries/Digits)
static const cp cps[] = {
    {"pi", constant_id::pi, {"5493624646", "5779458151", "5348955897", "0187751592"}},
    {"e", constant_id::e, {"1004271658", "7694228188", "1396705376", "4492118202"}},
    {"log2", constant_id::log2, {"7696859273", "6808836541", "2465385883", "0712912477"}},
    {"zeta3", constant_id::zeta3, {"5937250931", "9345707332", "2791929459", "1384169574"}},
    {"catalan", constant_id::catalan, {"8605391277", "2596534797", "3119773010", "4839787820"}},
    {"pi_machin", constant_id::pi_machin, {"5493624646", "5779458151", "5348955897", "0187751592"}},
    {"log2_machin", constant_id::log2_machin, {"7696859273", "6808836541", "2465385883", "0712912477"}},
    {"zeta3_az", constant_id::zeta3_az, {"5937250931", "9345707332", "2791929459", "1384169574"}},
};
int main(int argc, char **argv) {
    const unsigned w = atoi(argv[1]);
    const cp *c = nullptr;
    for (const cp &x : cps) if (!strcmp(x.name, argv[2])) c = &x;
    if (!c) return 1;
    team *tm = nullptr; std::vector<uint8_t> ts;
    if (w > 1) {
        std::vector<int> cpus;
        if (const char *env = getenv("SBN_PERF_CPUS")) { for (const char *p = env; *p;) { cpus.push_back(int(strtol(p, (char **)&p, 10))); if (*p == ',') ++p; } }
        else { cpu_set_t set; CPU_ZERO(&set); sched_getaffinity(0, sizeof set, &set); for (int k = 0; k < CPU_SETSIZE && cpus.size() < w; ++k) if (CPU_ISSET(k, &set)) cpus.push_back(k); }
        cpus.resize(w);
        cpu_set_t self; CPU_ZERO(&self); CPU_SET(cpus[0], &self); sched_setaffinity(0, sizeof self, &self);
        team_options o; o.cpus = cpus.data(); o.width = w; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 2;
    }
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 1;
    for (int i = 3; i < argc; ++i) {
        const uint64_t digits = uint64_t(strtod(argv[i], 0));
        series_limits lim; lim.threads = w;
        digits_plan d;
        series_switches sw;
        if (getenv("LEAF")) sw.tree.leaf = uint32_t(atoi(getenv("LEAF")));
        if (getenv("WORDS")) sw.tree.words = uint8_t(atoi(getenv("WORDS")));
        const double q0 = now();
        if (!constant_digits_query(c->id, digits, lim, sw, d).ok()) { printf("refused\n"); continue; }
        const double qt = now() - q0;
        std::vector<uint8_t> room(d.frame_bytes), out(d.layout.bytes);
        double best = 1e9;
        plan::format_result r{};
        for (int k = 0; k < rounds; ++k) {
            frame f(room.data(), room.size());
            const double t0 = now();
            r = constant_digits(d, exec{f, tm ? team_view{tm, 0, w} : team_view{}}, out.data());
            best = std::min(best, now() - t0);
        }
        const char *frac = (const char *)out.data() + d.layout.integer_digits;
        std::string checks;
        const uint64_t pos[4] = {100000, 1000000, 10000000, 100000000};
        bool ok = r.fraction_digits >= digits;
        for (unsigned k = 0; k < 4; ++k)
            if (pos[k] <= digits) { const bool g = !strncmp(frac + pos[k] - 10, c->d[k], 10); ok = ok && g; checks += g ? " ok@" : " BAD@"; checks += std::to_string(pos[k]); }
        printf("w%u %s %.0e digits: %.4f s (query %.2f ms) frame %.1f MB, %u blocks, proven %llu%s %s\n", w, c->name, double(digits), best, qt * 1e3,
               d.frame_bytes / 1e6, d.value.comp[0].blocks, (unsigned long long)r.fraction_digits, checks.c_str(), ok ? "" : "FAILED");
    }
    if (tm) team_destroy(tm);
}
