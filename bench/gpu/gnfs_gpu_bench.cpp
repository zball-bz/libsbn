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
#include <sys/mman.h>
#include <sys/resource.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::factor;

namespace {

struct mmap_arena {
    void *ptr = nullptr;
    size_t len = 0;

    explicit mmap_arena(size_t bytes) noexcept {
        len = (bytes + 4095u) & ~size_t(4095u);
        void *p = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) ptr = p;
    }
    mmap_arena(const mmap_arena &) = delete;
    mmap_arena &operator=(const mmap_arena &) = delete;
    ~mmap_arena() {
        if (ptr) (void)::munmap(ptr, len);
    }
};

double peak_rss_mib() noexcept {
    struct rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) == 0) return double(ru.ru_maxrss) / 1024.0;
    return 0.0;
}

void bench_reclaim_pages(void * /*ctx*/, void *ptr, size_t bytes) noexcept {
#if defined(__linux__)
    const uintptr_t p0 = (reinterpret_cast<uintptr_t>(ptr) + 4095u) & ~uintptr_t(4095u);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~uintptr_t(4095u);
    if (p1 > p0) (void)::madvise(reinterpret_cast<void *>(p0), size_t(p1 - p0), MADV_DONTNEED);
#else
    (void)ptr;
    (void)bytes;
#endif
}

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
    {"rsa140", 140, 463, "21290246318258757547497882016271517497806703963277216278233383215381949984056495911366573853021918316783107387995317230889569230873441936471"},
    {"rsa150", 150, 496, "155089812478348440509606754370011861770654545830995430655466945774312632703463465954363335027577729025391453996787414027003501631772186840890795964683"},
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
    ov.reclaim_cb = bench_reclaim_pages;
    gnfs_gpu_params gp{};
    gp.device_id = 0;
    gp.use_gpu_la = true;
    gp.enable_timing = true;
    bool quote_only = false;
    const char *merge_spool_src = nullptr;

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
        else if (std::strcmp(argv[i], "--no-gpu-poly") == 0)
            gp.use_gpu_poly = false;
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
        else if (std::strcmp(argv[i], "--qmin") == 0 && i + 1 < argc)
            ov.q_min = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--qmax") == 0 && i + 1 < argc)
            ov.q_max = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--ad-min") == 0 && i + 1 < argc)
            ov.poly_ad_min = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--ad-max") == 0 && i + 1 < argc)
            ov.poly_ad_max = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--checkpoint") == 0 && i + 1 < argc)
            ov.checkpoint_path = argv[++i];
        else if (std::strcmp(argv[i], "--workdir") == 0 && i + 1 < argc)
            ov.work_dir = argv[++i];
        else if (std::strcmp(argv[i], "--poly-file") == 0 && i + 1 < argc)
            ov.poly_file = argv[++i];
        else if (std::strcmp(argv[i], "--resume") == 0)
            ov.resume_workdir = true;
        else if (std::strcmp(argv[i], "--keep-workdir") == 0)
            ov.keep_workdir = true;
        else if (std::strcmp(argv[i], "--poly-only") == 0)
            ov.poly_only = true;
        else if (std::strcmp(argv[i], "--sieve-only") == 0)
            ov.sieve_only = true;
        else if (std::strcmp(argv[i], "--skip-sieve") == 0)
            ov.skip_sieve = true;
        else if (std::strcmp(argv[i], "--merge-spool") == 0 && i + 1 < argc)
            merge_spool_src = argv[++i];
        else if (std::strcmp(argv[i], "--quote-only") == 0)
            quote_only = true;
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

    std::printf("GPU GNFS Benchmark [%s/%s %s mps=%u unified=%d] (cpu_threads=%u, ropt=%u, qbatch=%u, workdir=%s)\n",
                info.backend == gpu::backend_kind::hip ? "hip" : "cuda", info.arch, info.name, info.multiprocessors,
                info.integrated_unified ? 1 : 0, tv.t ? tv.width : 1u, ov.ropt_effort, gp.q_batch,
                ov.work_dir ? ov.work_dir : "(in-RAM)");
    std::printf("----------------------------------------------------------------------------------------------------------------\n");

    int failures = 0;
    for (const auto &c : kSuite) {
        if (!match_case(cases_arg, c.name)) continue;

        cxx::Integer N;
        (void)cxx::from_string(N, c.n, 10);
        std::vector<core::limb> nv(N.limbs(), N.limbs() + N.size());
        const unsigned nw = tv.t ? tv.width : 1u;
        const size_t need = gnfs_bytes(nv.data(), nv.size(), ov, nw);
        if (quote_only) {
            gnfs_params ov_wd = ov;
            ov_wd.work_dir = "build/wd";
            const size_t need_wd = gnfs_bytes(nv.data(), nv.size(), ov_wd, nw);
            gnfs_params ap = ov;
            gnfs_auto_params(unsigned(c.bits), ap);
            std::printf("%-7s (%3dd,%3db) | d=%u lim=%u/%u lpb=%u/%u mfb=%u/%u I=%u | ram_quote=%.2f GiB | spool_quote=%.2f GiB\n",
                        c.name, c.digits, c.bits, ap.degree, ap.lim0, ap.lim1, ap.lpb0, ap.lpb1, ap.mfb0, ap.mfb1,
                        ap.I, double(need) / double(1ull << 30), double(need_wd) / double(1ull << 30));
            continue;
        }
        if (merge_spool_src) {
            if (!ov.work_dir || ov.work_dir[0] == '\0') {
                std::fprintf(stderr, "--merge-spool requires --workdir <dst_dir>\n");
                return 1;
            }
            char poly_path[560]{};
            const char *pp = ov.poly_file;
            if (!pp || pp[0] == '\0') {
                (void)gnfs::gnfs_workdir_join(poly_path, sizeof(poly_path), ov.work_dir, "poly.bin");
                pp = poly_path;
            }
            mmap_arena marena(32u << 20);
            frame mfr(marena.ptr, marena.len);
            exec me{mfr, tv};
            gnfs::gnfs_poly mp{};
            status ms = gnfs::gnfs_poly_load(pp, nv.data(), nv.size(), me, mp);
            if (!ms.ok()) {
                std::fprintf(stderr, "Failed to load polynomial from %s (code=%u)\n", pp, unsigned(ms.c));
                return 1;
            }
            size_t added = 0;
            ms = gnfs::gnfs_spool_merge_dirs(ov.work_dir, merge_spool_src, nv.data(), nv.size(), mp, mfr, &added);
            if (!ms.ok()) {
                std::fprintf(stderr, "Failed to merge spool %s -> %s (code=%u)\n", merge_spool_src, ov.work_dir,
                             unsigned(ms.c));
                return 1;
            }
            std::printf("%-7s (%3dd,%3db) MERGED | %s -> %s (+%zu rels)\n", c.name, c.digits, c.bits, merge_spool_src,
                        ov.work_dir, added);
            if (!ov.resume_workdir && !ov.skip_sieve) continue;
        }
        const size_t alloc_need = ov.poly_only ? (128u << 20) : (need + (32u << 20));
        mmap_arena arena(alloc_need);
        if (!arena.ptr) {
            std::fprintf(stderr, "mmap(%zu bytes) failed for %s\n", alloc_need, c.name);
            ++failures;
            continue;
        }
        frame fr(arena.ptr, arena.len);
        exec e{fr, tv};

        std::vector<core::limb> fout(nv.size(), 0);
        factor_result res{};
        gnfs_stats st{};
        gnfs_gpu_sieve_stats gst{};
        const status s = gnfs_gpu_run(e, nv.data(), nv.size(), ov, gp, fout.data(), res, &st, &gst);

        if (ov.poly_only || ov.sieve_only) {
            if (!s.ok()) ++failures;
            const double rels_s = st.sieve_s > 1e-6 ? (double(st.raw_rels) / st.sieve_s) : 0.0;
            std::printf(
                "%-7s (%3dd,%3db) %s | d=%u lim=%u/%u lpb=%u/%u I=%u Q=%u/%u c=%d%d | alpha=%5.2f E=%.2e | "
                "sq=%llu raw=%llu (%.0f/s) | poly=%.2fs sieve=%.2fs[K0=%.2fs K1=%.2fs K2=%.2fs K3=%.2fs cpu=%.2fs] "
                "TOT=%.2fs | rss=%.0fMiB (bad=%llu ovf=%llu)\n",
                c.name, c.digits, c.bits, s.ok() ? (ov.poly_only ? "POLY_OK" : "SIEVE_OK") : "FAIL", st.degree,
                st.lim0, st.lim1, st.lpb0, st.lpb1, st.I, gst.q_batch_used, gst.q_sub_used, int(gst.compact0),
                int(gst.compact1), st.poly_alpha, st.poly_murphy_e, (unsigned long long)st.special_qs,
                (unsigned long long)st.raw_rels, rels_s, st.poly_s, st.sieve_s, gst.gpu_k0_ms * 1e-3,
                gst.gpu_k1_ms * 1e-3, gst.gpu_k2_ms * 1e-3, gst.gpu_k3_ms * 1e-3, gst.cpu_drain_ms * 1e-3, st.total_s,
                peak_rss_mib(), (unsigned long long)gst.bad_div_checks,
                (unsigned long long)(gst.bkt_overflows + gst.reg_surv_overflows + gst.global_surv_overflows));
            std::fflush(stdout);
            continue;
        }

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
            "poly=%.2fs sieve=%.2fs[K0=%.2fs K1=%.2fs K2=%.2fs K3=%.2fs cpu=%.2fs] filt=%.2fs la=%.2fs sqrt=%.2fs "
            "TOT=%.2fs | quote=%.0fMiB rss=%.0fMiB (bad=%llu ovf=%llu)\n",
            c.name, c.digits, c.bits, exact_ok ? "PASS" : "FAIL", st.degree, st.lim0, st.lim1, st.lpb0, st.lpb1, st.I,
            gst.q_batch_used, gst.q_sub_used, int(gst.compact0), int(gst.compact1), st.poly_alpha, st.poly_murphy_e,
            (unsigned long long)st.special_qs, (unsigned long long)st.survivors_raw, (unsigned long long)st.raw_rels,
            rels_s, st.unique_rels, st.purged_rels, st.matrix_rows, st.matrix_cols, avg_w, st.lanczos_iters, st.poly_s,
            st.sieve_s, gst.gpu_k0_ms * 1e-3, gst.gpu_k1_ms * 1e-3, gst.gpu_k2_ms * 1e-3, gst.gpu_k3_ms * 1e-3,
            gst.cpu_drain_ms * 1e-3,
            st.filter_s, st.la_s, st.sqrt_s, st.total_s, double(need) / double(1u << 20), peak_rss_mib(),
            (unsigned long long)gst.bad_div_checks,
            (unsigned long long)(gst.bkt_overflows + gst.reg_surv_overflows + gst.global_surv_overflows));
        std::fflush(stdout);
    }
    return failures ? 1 : 0;
}
