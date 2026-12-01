// SPDX-License-Identifier: LGPL-3.0-or-later
// End-to-end GNFS benchmark driver on the verified c50..c100/RSA-100 semiprime suite.
// Supports --cases <comma-list>, --threads <N>, --batch-smooth, --ropt <0..3>, --deg <d>,
// --lim0/--lim1/--lpb0/--lpb1/--mfb0/--mfb1/--I overrides, and optional GPU Block Lanczos
// when compiled with -DSBN4_GNFS_GPU_LA.
#include "cxx/integer.hpp"
#include "factor/gnfs.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#ifdef SBN4_GNFS_GPU_LA
#include "factor/gpu/gf2_gpu.hpp"
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <string>
#include <vector>

using namespace sbn4;
using namespace sbn4::factor;

namespace {

struct bench_case {
    const char *name;
    int digits;
    int bits;
    const char *n;
};

static constexpr bench_case kSuite[] = {
    {"c50_0", 50, 165, "43612437589835064856500309665699123187281031158399"},
    {"c60_0", 60, 198, "396605909852628619570247593203289439396487097952865309812189"},
    {"c70_0", 70, 232, "4108464997002776005644709838896910365099852880948222424211044785235001"},
    {"c80_0", 80, 265, "42672702317127155485342014085831325470490141590827624597309845607685204056189839"},
    {"c90_0", 90, 298, "405673751225348532251429111512910035470853752862347194375065619915358101920284925435347781"},
    {"c95_0", 95, 315, "40889367816903624922432231588589658327898447647226000494854289796131469096634342300135021577109"},
    {"rsa100", 100, 330, "1522605027922533360535618378132637429718068114961380688657908494580122963258952897654000350692006139"},
    {"c100_0", 100, 331, "3674998897507298075320497355465584011699548400449425746809482909948007749104278071451976768849297747"},
};

#ifdef SBN4_GNFS_GPU_LA
status gpu_la_cb(void *ctx, const gf2_matrix &mat, const exec &e, uint64_t *deps_out, gf2_solve_result &res,
                 uint64_t seed) noexcept {
    const int dev_id = ctx ? *static_cast<int *>(ctx) : 0;
    gf2_gpu_params blp{};
    blp.device_id = dev_id;
    return gf2_block_lanczos_gpu(mat, e, deps_out, res, blp, seed);
}
#endif

bool match_case(const char *filter, const char *name) {
    if (!filter || !*filter) return true;
    const char *p = filter;
    const size_t nlen = std::strlen(name);
    while (*p) {
        const char *comma = std::strchr(p, ',');
        const size_t len = comma ? size_t(comma - p) : std::strlen(p);
        if (len == nlen && std::memcmp(p, name, len) == 0) return true;
        if (!comma) break;
        p = comma + 1;
    }
    return false;
}

}  // namespace

int main(int argc, char **argv) {
    const char *cases_arg = "c50_0,c60_0,c70_0";
    unsigned threads = 16u;
    bool use_bs = false;
    bool use_gpu_la = false;
    int gpu_dev = 0;
    gnfs_params ov{};
    ov.ropt_effort = 2u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cases") == 0 && i + 1 < argc)
            cases_arg = argv[++i];
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            threads = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--batch-smooth") == 0)
            use_bs = true;
        else if (std::strcmp(argv[i], "--gpu-la") == 0)
            use_gpu_la = true;
        else if (std::strcmp(argv[i], "--ropt") == 0 && i + 1 < argc)
            ov.ropt_effort = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--deg") == 0 && i + 1 < argc)
            ov.degree = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--lim0") == 0 && i + 1 < argc)
            ov.lim0 = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--lim1") == 0 && i + 1 < argc)
            ov.lim1 = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--lpb0") == 0 && i + 1 < argc)
            ov.lpb0 = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--lpb1") == 0 && i + 1 < argc)
            ov.lpb1 = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--mfb0") == 0 && i + 1 < argc)
            ov.mfb0 = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--mfb1") == 0 && i + 1 < argc)
            ov.mfb1 = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--I") == 0 && i + 1 < argc)
            ov.I = unsigned(std::atoi(argv[++i]));
    }

    // Create thread team on available CPUs (prefer 1 thread per physical core if <= 16)
    region reg;
    team_view tv{};
    std::vector<int> cpus;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    }
    if (threads > cpus.size()) threads = unsigned(cpus.size());
    if (threads >= 2u) {
        cpus.resize(threads);
        region_options ropt{};
        ropt.bytes = 16u << 20;
        ropt.team.cpus = cpus.data();
        ropt.team.width = threads;
        auto st = reg.create(ropt);
        if (st.ok() && reg.team()) tv = team_all(reg.team());
    }

    std::printf("GNFS Benchmark (threads=%u, batch_smooth=%d, gpu_la=%d, ropt=%u)\n",
                tv.t ? tv.width : 1u, int(use_bs), int(use_gpu_la), ov.ropt_effort);
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    int failures = 0;
    for (const auto &c : kSuite) {
        if (!match_case(cases_arg, c.name)) continue;

        Integer N;
        (void)sbn4::cxx::from_string(N, c.n, 10);
        std::vector<core::limb> nv(N.limbs(), N.limbs() + N.size());
        gnfs_params gp = ov;
        gp.use_batch_smooth = use_bs;
#ifdef SBN4_GNFS_GPU_LA
        if (use_gpu_la) {
            gp.la_solve_cb = gpu_la_cb;
            gp.la_solve_ctx = &gpu_dev;
        }
#else
        (void)gpu_dev;
#endif
        const unsigned nw = tv.t ? tv.width : 1u;
        const size_t need = gnfs_bytes(nv.data(), nv.size(), gp, nw);
        std::vector<uint8_t> buf(need + (32u << 20));
        frame fr(buf.data(), buf.size());
        exec e{fr, tv};

        std::vector<core::limb> fout(nv.size(), 0);
        factor_result res{};
        gnfs_stats gst{};
        const status st = gnfs_run(e, nv.data(), nv.size(), gp, fout.data(), res, &gst);

        bool exact_ok = false;
        if (st.ok() && res.found && res.factor_limbs > 0) {
            Integer f = Integer::from_limbs(fout.data(), res.factor_limbs, false);
            if (f > Integer(1) && f < N && Integer(N % f).is_zero()) exact_ok = true;
        }
        if (!exact_ok) ++failures;

        const double rels_per_s = gst.sieve_s > 1e-6 ? (double(gst.raw_rels) / gst.sieve_s) : 0.0;
        std::printf(
            "%-7s (%3dd,%3db) %s | d=%u lim=%u/%u lpb=%u/%u I=%u | alpha=%5.2f E=%.2e | "
            "sq=%llu raw=%llu (%.0f/s) uniq=%u mat=%ux%u it=%u | "
            "poly=%.2fs fb=%.2fs sieve=%.2fs filt=%.2fs la=%.2fs sqrt=%.2fs TOT=%.2fs\n",
            c.name, c.digits, c.bits, exact_ok ? "PASS" : "FAIL", gst.degree, gst.lim0, gst.lim1, gst.lpb0, gst.lpb1,
            gst.I, gst.poly_alpha, gst.poly_murphy_e, (unsigned long long)gst.special_qs,
            (unsigned long long)gst.raw_rels, rels_per_s, gst.unique_rels, gst.matrix_rows, gst.matrix_cols,
            gst.lanczos_iters, gst.poly_s, gst.fb_s, gst.sieve_s, gst.filter_s, gst.la_s, gst.sqrt_s, gst.total_s);
        std::fflush(stdout);
    }
    return failures ? 1 : 0;
}
