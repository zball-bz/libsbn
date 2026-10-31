// scratch: v3's matrix composition (gcd::compose, its FFT matrix episode) at entry sizes, one worker
#include "gcd/internal.hpp"
#include "runtime/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
using namespace sbn::v3; using namespace sbn::v3::gcd;
static uint64_t seed = 0x51ed27a1;
static uint64_t rnd() { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
struct Ctx { size_t e; double t; };
static void body(void *p, sbn3_team_scope *scope) {
    auto &c = *static_cast<Ctx *>(p);
    static std::vector<uint8_t> buf(512 << 20);
    Frame f = Frame::external(buf.data(), buf.size());
    Engine eng{f, scope, default_policy(1, false), nullptr};
    const size_t e = c.e;
    Matrix m = make_matrix(f, 2 * e + 16, 2 * e + 16, 3), r = make_matrix(f, e + 16, e + 16, 3);
    std::vector<double> t;
    for (int k = 0; k < 15; ++k) {
        for (auto &row : m.e) for (auto &v : row) { for (size_t j = 0; j < e; ++j) v.p[j] = rnd() >> 1; v.n = e; v.trim(); }
        for (auto &row : r.e) for (auto &v : row) { for (size_t j = 0; j < e; ++j) v.p[j] = rnd() >> 1; v.n = e; v.trim(); }
        const double t0 = now();
        compose(m, r, eng);
        t.push_back(now() - t0);
    }
    std::sort(t.begin(), t.end());
    c.t = t[7];
}
int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        Ctx c{strtoull(argv[i], 0, 0), 0};
        serial_team_run(body, &c);
        printf("v3 compose %6zu: %8.1f us\n", c.e, c.t / 1e3);
    }
}
