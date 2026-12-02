// SPDX-License-Identifier: LGPL-3.0-or-later
// End-to-end heterogeneous GPU+CPU GNFS benchmark driver (c50..c100 / RSA-100).
// Built & run via `python3 -B tools/build_gpu.py bench --target gnfs -- --cases c60_0,c70_0,c80_0`.
#include "cxx/integer.hpp"
#include "factor/gnfs.hpp"
#include "factor/gpu/gnfs_gpu.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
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
    {"rsa110", 110, 364, "35794234179725868774991807832568455403003778024228226193532908190484670252364677411513516111204504060317568667"},
    {"rsa120", 120, 397, "227010481295437363334259960947493668895875336466084780038173258247009162675779735389791151574049166747880487470296548479"},
    {"rsa130", 130, 430, "1807082088687404805951656164405905566278102516769401349170127021450056662540244048387341127590812303371781887966563182013214880557"},
};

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
    const char *cases_arg = "c60_0,c70_0,c80_0";
    unsigned threads = 16u;
    gnfs_params ov{};
    ov.ropt_effort = 2u;
    gnfs_gpu_params gp{};
    gp.device_id = 0;
    gp.use_gpu_la = true;
    gp.enable_timing = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cases") == 0 && i + 1 < argc)
            cases_arg = argv[++i];
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            threads = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--ropt") == 0 && i + 1 < argc)
            ov.ropt_effort = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--qbatch") == 0 && i + 1 < argc)
            gp.q_batch = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--qsub") == 0 && i + 1 < argc)
            gp.q_sub = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--k1-mode") == 0 && i + 1 < argc)
            gp.k1_mode = uint8_t(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--small-cut") == 0 && i + 1 < argc)
            gp.small_cut = unsigned(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--no-timing") == 0)
            gp.enable_timing = false;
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
        else if (std::strcmp(argv[i], "--lambda0") == 0 && i + 1 < argc)
            ov.lambda0 = float(std::atof(argv[++i]));
        else if (std::strcmp(argv[i], "--lambda1") == 0 && i + 1 < argc)
            ov.lambda1 = float(std::atof(argv[++i]));
        else if (std::strcmp(argv[i], "--checkpoint") == 0 && i + 1 < argc)
            ov.checkpoint_path = argv[++i];
    }

    gpu::device_info info{};
    if (!gpu::query_device(gp.device_id, info).ok()) {
        std::fprintf(stderr, "No GPU device available!\n");
        return 1;
    }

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

    std::printf("GPU GNFS Benchmark [%s/%s %s mps=%u unified=%d] (cpu_threads=%u, ropt=%u, qbatch=%u)\n",
                info.backend == gpu::backend_kind::hip ? "hip" : "cuda", info.arch, info.name, info.multiprocessors,
                info.integrated_unified ? 1 : 0, tv.t ? tv.width : 1u, ov.ropt_effort, gp.q_batch);
    std::printf("----------------------------------------------------------------------------------------------------------------\n");

    int failures = 0;
    for (const auto &c : kSuite) {
        if (!match_case(cases_arg, c.name)) continue;

        cxx::Integer N;
        (void)cxx::from_string(N, c.n, 10);
        std::vector<core::limb> nv(N.limbs(), N.limbs() + N.size());
        const unsigned nw = tv.t ? tv.width : 1u;
        const size_t need = gnfs_bytes(nv.data(), nv.size(), ov, nw);
        std::vector<uint8_t> buf(need + (32u << 20));
        frame fr(buf.data(), buf.size());
        exec e{fr, tv};

        std::vector<core::limb> fout(nv.size(), 0);
        factor_result res{};
        gnfs_stats st{};
        gnfs_gpu_sieve_stats gst{};
        const status s = gnfs_gpu_run(e, nv.data(), nv.size(), ov, gp, fout.data(), res, &st, &gst);

        bool exact_ok = false;
        if (s.ok() && res.found && res.factor_limbs > 0) {
            cxx::Integer f = cxx::Integer::from_limbs(fout.data(), res.factor_limbs, false);
            if (f > cxx::Integer(1) && f < N && cxx::Integer(N % f).is_zero()) exact_ok = true;
        }
        if (!exact_ok) ++failures;

        const double rels_s = st.sieve_s > 1e-6 ? (double(st.raw_rels) / st.sieve_s) : 0.0;
        const double avg_w = st.matrix_rows > 0 ? (double(st.matrix_nnz) / double(st.matrix_rows)) : 0.0;
        std::printf(
            "%-7s (%3dd,%3db) %s | d=%u lim=%u/%u lpb=%u/%u I=%u Q=%u/%u c=%d%d | alpha=%5.2f E=%.2e | "
            "sq=%llu surv=%llu raw=%llu (%.0f/s) uniq=%u purg=%u mat=%ux%u(w=%.1f) it=%u | "
            "poly=%.2fs sieve=%.2fs[K0=%.2fs K1=%.2fs K2=%.2fs cpu=%.2fs] filt=%.2fs la=%.2fs sqrt=%.2fs "
            "TOT=%.2fs (bad=%llu ovf=%llu)\n",
            c.name, c.digits, c.bits, exact_ok ? "PASS" : "FAIL", st.degree, st.lim0, st.lim1, st.lpb0, st.lpb1, st.I,
            gst.q_batch_used, gst.q_sub_used, int(gst.compact0), int(gst.compact1), st.poly_alpha, st.poly_murphy_e,
            (unsigned long long)st.special_qs, (unsigned long long)st.survivors_raw, (unsigned long long)st.raw_rels,
            rels_s, st.unique_rels, st.purged_rels, st.matrix_rows, st.matrix_cols, avg_w, st.lanczos_iters, st.poly_s,
            st.sieve_s, gst.gpu_k0_ms * 1e-3, gst.gpu_k1_ms * 1e-3, gst.gpu_k2_ms * 1e-3, gst.cpu_drain_ms * 1e-3,
            st.filter_s, st.la_s, st.sqrt_s, st.total_s, (unsigned long long)gst.bad_div_checks,
            (unsigned long long)(gst.bkt_overflows + gst.reg_surv_overflows + gst.global_surv_overflows));
        std::fflush(stdout);
    }
    return failures ? 1 : 0;
}
