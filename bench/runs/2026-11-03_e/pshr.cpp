// The hyper merge's two products sharing D_R (x = T_L, y = D_L, s = D_R; n x n each) on one rank: two products by the
// rule, against D_R's spectrum stored once (the route's own PQ16 shape or NTT48 plan) and two applications.
// args: n...
#include "plan/exec.hpp"
#include "plan/mul.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include "plan/tuning.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/mman.h>
#include <vector>
#include <functional>
using namespace sbn4; using namespace sbn4::plan;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint8_t *huge(size_t n) { void *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(m, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 4096) static_cast<uint8_t *>(m)[i] = 0; return static_cast<uint8_t *>(m); }
int main(int argc, char **argv) {
    const tuning &tu = default_tuning();
    const size_t fb = size_t(6) << 30;
    uint8_t *room = huge(fb);
    for (int i = 1; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 10);
        std::vector<core::limb> x(n), y(n), s(n), r1(2 * n + 8), r2(2 * n + 8), q1(2 * n + 8), q2(2 * n + 8);
        uint64_t z = 88172645463325252ull + n;
        for (size_t j = 0; j < n; ++j) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; x[j] = z; z ^= z << 13; z ^= z >> 7; z ^= z << 17; y[j] = z; z ^= z << 13; z ^= z >> 7; z ^= z << 17; s[j] = z | 1; }
        frame f(room, fb);
        const exec e{f, team_view{}};
        const mul_rule rule{&tu, 1, false, false};
        core::pq16_shape shp{};
        const mul_tier t = route_mul(n, n, false, tu, &shp, 1);
        auto sep = [&] { mul_by_rule(e, r1.data(), x.data(), n, s.data(), n, false, rule); mul_by_rule(e, r2.data(), y.data(), n, s.data(), n, false, rule); };
        std::function<void()> shr;
        const char *how = "none";
        spectrum_plan sp{};
        ntt48_plan np_{};
        const void *tab = nullptr; void *spec = nullptr; void *work = nullptr;
        const auto mk = f.save();
        if (t == mul_tier::pq16 || t == mul_tier::pq16_fold) {
            const spectrum_use u{n, n, spectrum_mode::linear};
            bool okq = spectrum_query_on(shp, &u, 1, sp, tu, 1).ok();
            if (!okq) okq = spectrum_query(2 * n, &u, 1, sp, tu, 1).ok(), how = "cheapest";
            if (okq) {
                tab = spectrum_tables(sp, f);
                spec = f.take(sp.spectrum_bytes, 64);
                if (strcmp(how, "cheapest")) how = t == mul_tier::pq16 ? "PQ16 spectrum" : "PQ16 fold spectrum";
                else how = "PQ16 cheapest-shape spectrum";
                shr = [&] {
                    spectrum_forward(sp, tab, e, spec, s.data(), n);
                    spectrum_apply(sp, tab, e, q1.data(), x.data(), n, spec, s.data(), n, spectrum_mode::linear, tu);
                    spectrum_apply(sp, tab, e, q2.data(), y.data(), n, spec, s.data(), n, spectrum_mode::linear, tu);
                };
            }
        } else if (t == mul_tier::ntt48) {
            mul_plan mp{};
            mul_limits ml; ml.threads = 1;
            if (mul_query(n, n, false, ml, mp, tu).ok() && mp.tier == uint8_t(mul_tier::ntt48)) {
                np_ = mp.ntt;
                if (ntt48_spectrum_bytes(np_)) {
                    tab = ntt48_prepare(np_, f);
                    spec = f.take(ntt48_spectrum_bytes(np_), 4096);
                    work = f.take(np_.work_bytes, np_.work_alignment);
                    how = np_.flat ? "NTT48 Flat spectrum" : "NTT48 Bailey spectrum";
                    shr = [&] {
                        ntt48_forward(np_, tab, spec, s.data(), work);
                        ntt48_apply(np_, tab, q1.data(), x.data(), spec, work);
                        ntt48_apply(np_, tab, q2.data(), y.data(), spec, work);
                    };
                }
            }
        }
        sep();
        double best_sep = 1e9, best_shr = 1e9;
        unsigned reps = 0;
        { const double t0 = now(); sep(); const double d = now() - t0; reps = unsigned(std::max(3.0, 0.25 / d)); }
        for (int round = 0; round < 3; ++round) {
            double t0 = now(); for (unsigned k = 0; k < reps; ++k) sep(); best_sep = std::min(best_sep, (now() - t0) / reps);
            if (shr) { t0 = now(); for (unsigned k = 0; k < reps; ++k) shr(); best_shr = std::min(best_shr, (now() - t0) / reps); }
        }
        bool same = true;
        if (shr) same = !memcmp(r1.data(), q1.data(), 16 * n) && !memcmp(r2.data(), q2.data(), 16 * n);
        printf("n %8zu tier %u (%s): two products %9.1f us, shared %9.1f us = %.3f%s\n", n, unsigned(t), how, 1e6 * best_sep, shr ? 1e6 * best_shr : 0.0,
               shr ? best_shr / best_sep : 0.0, same ? "" : "  MISMATCH");
        f.rewind(mk);
    }
}
