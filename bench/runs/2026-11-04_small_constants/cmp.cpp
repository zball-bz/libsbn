// Small-length constants, W1, per call (us), the least of 7 batches of >= 2 ms each:
//   v4 q    constant_digits_query (the plans)
//   v4 val  constant_query + constant_execute (binary, relative 2^-(3.32 d + 64))
//   v4 dig  constant_digits_query + constant_digits (decimal digits, every one proven: bh's fresh operation)
//   flint   FLINT 3.7.0-dev _mp_real_const_*(res, err, n, cache = 0): floor(c 2^(64 n)), n = ceil((3.32 d + 64) / 64)
//   mpfr    MPFR 4.2.2 after mpfr_free_cache: mpfr_const_* (e: mpfr_exp(1), zeta3: mpfr_zeta_ui(3)) at 3.32 d + 64 bits
//   mpfr+s  the same plus mpfr_get_str of d + 1 digits
#include "series/constant.hpp"
#include <flint/mp_real.h>
#include <mpfr.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sys/mman.h>
#include <vector>
using namespace sbn4; using namespace sbn4::series;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f();
    double one = now(); f(); one = now() - one;
    const long n = std::max(1L, long(2e-3 / std::max(one, 1e-9)));
    double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e6;
}
static uint8_t *room;
static size_t room_bytes = size_t(1) << 30;
int main(int argc, char **argv) {
    room = static_cast<uint8_t *>(mmap(nullptr, room_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    madvise(room, room_bytes, MADV_HUGEPAGE);
    for (size_t i = 0; i < (size_t(64) << 20); i += 4096) room[i] = 0;
    const constant_id ids[6] = {constant_id::pi, constant_id::e, constant_id::log2, constant_id::zeta3, constant_id::catalan, constant_id::gamma};
    const char *names[6] = {"pi", "e", "log2", "zeta3", "catalan", "gamma"};
    using ff = void (*)(nn_ptr, ulong *, slong, int);
    const ff fl[6] = {_mp_real_const_pi4, _mp_real_const_e, _mp_real_const_log2, _mp_real_const_zeta3, _mp_real_const_catalan, _mp_real_const_euler};
    std::printf("%-8s %7s %9s %9s %9s %9s %9s %9s\n", "const", "digits", "v4 q", "v4 val", "v4 dig", "flint", "mpfr", "mpfr+s");
    for (int ci = 1; ci < argc; ++ci) {
        const uint64_t digits = strtoull(argv[ci], nullptr, 10);
        for (unsigned c = 0; c < 6; ++c) {
            series_limits lim; lim.threads = 1; series_switches sw;
            sw.tables = getenv("NOTABLES") ? 0 : 1;   // (bsplit.md 9.3: off = the series)
            const double bits = std::ceil(double(digits) * 3.3219280948873623) + 64;
            const int64_t leps = -int64_t(bits);
            constant_plan p; digits_plan d;
            if (!constant_query(ids[c], leps, lim, sw, p).ok() || !constant_digits_query(ids[c], digits, lim, sw, d).ok()) return 1;
            std::vector<fp::limb> z(size_t(p.limbs) + 4);
            std::vector<uint8_t> out(d.layout.bytes);
            const double tq = best([&] { digits_plan q; constant_digits_query(ids[c], digits, lim, sw, q); });
            const double tv = best([&] { constant_plan q; constant_query(ids[c], leps, lim, sw, q); frame f(room, room_bytes); constant_execute(q, exec{f, team_view{}}, z.data()); });
            const double td = best([&] { digits_plan q; constant_digits_query(ids[c], digits, lim, sw, q); frame f(room, room_bytes); constant_digits(q, exec{f, team_view{}}, out.data()); });
            const slong n = slong((bits + 63) / 64);
            std::vector<ulong> r(size_t(n) + 2);
            const double tf = best([&] { ulong err; fl[c](r.data(), &err, n, 0); });
            mpfr_t x; mpfr_init2(x, mpfr_prec_t(bits));
            auto mp = [&] {
                mpfr_free_cache();
                switch (c) {
                    case 0: mpfr_const_pi(x, MPFR_RNDN); break;
                    case 1: mpfr_set_ui(x, 1, MPFR_RNDN); mpfr_exp(x, x, MPFR_RNDN); break;
                    case 2: mpfr_const_log2(x, MPFR_RNDN); break;
                    case 3: mpfr_zeta_ui(x, 3, MPFR_RNDN); break;
                    case 4: mpfr_const_catalan(x, MPFR_RNDN); break;
                    default: mpfr_const_euler(x, MPFR_RNDN); break;
                }
            };
            const double tm = best(mp);
            std::vector<char> s(digits + 16);
            const double ts = best([&] { mp(); mpfr_exp_t e; mpfr_get_str(s.data(), &e, 10, digits + 1, x, MPFR_RNDN); });
            mpfr_clear(x);
            std::printf("%-8s %7llu %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f\n", names[c], (unsigned long long)digits, tq, tv, td, tf, tm, ts);
            std::fflush(stdout);
        }
    }
    mpfr_free_cache();
}
