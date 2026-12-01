// SPDX-License-Identifier: LGPL-3.0-or-later
// Cross-GPU end-to-end SIQS & GF(2) SpMV benchmark driver (AMD Radeon 8060S HIP / NVIDIA RTX 4090 CUDA).
// Runs the exact verified semiprime suite from bench/runs/2026-12-01_siqs_baseline/suite.json.
#include "common/machine.hpp"
#include "factor/gpu/siqs_gpu.hpp"
#include "factor/siqs_internal.hpp"
#include "gpu/runtime.hpp"
#include "team/team.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace sbn4;
using namespace sbn4::factor;
using namespace sbn4::factor::siqs_detail;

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

size_t parse_dec(const char *s, core::limb *out) {
    size_t n = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9') continue;
        uint64_t carry = uint64_t(*s - '0');
        for (size_t i = 0; i < n; ++i) {
            nt::u128 v = nt::u128(out[i]) * 10u + carry;
            out[i] = uint64_t(v);
            carry = uint64_t(v >> 64);
        }
        if (carry) out[n++] = carry;
    }
    return n;
}

bool divides_exact(const core::limb *n, size_t nm, const core::limb *f, size_t fn) {
    if (fn == 0 || (fn == 1 && f[0] <= 1u)) return false;
    if (ucmp(f, fn, n, nm) >= 0) return false;
    if ((f[0] & 1u) == 0u) return (n[0] & 1u) == 0u;
    core::limb q[kMaxLimbs]{}, prod[2u * kMaxLimbs]{};
    const size_t qn = udivexact(q, n, nm, f, fn);
    const size_t pn = umul(prod, q, qn, f, fn);
    return ucmp(prod, pn, n, nm) == 0;
}

double calibrate_tsc_ghz() {
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t c0 = machine::cycles();
    while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < 20.0) {
        asm volatile("" ::: "memory");
    }
    const uint64_t c1 = machine::cycles();
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    return double(c1 - c0) / ns;
}

void bench_spmv_case(uint32_t nrows, uint32_t avg_w, int iters, int dev_id, double &ms_out, double &gbps_out) {
    std::vector<uint32_t> rp(nrows + 1u, 0u);
    std::vector<uint32_t> ci;
    ci.reserve(size_t(nrows) * avg_w);
    uint64_t rng = 0x51a570019e3779b9ull ^ nrows;
    auto next_u64 = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ull;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    for (uint32_t r = 0; r < nrows; ++r) {
        rp[r] = uint32_t(ci.size());
        for (uint32_t j = 0; j < avg_w; ++j) ci.push_back(uint32_t(next_u64() % nrows));
    }
    rp[nrows] = uint32_t(ci.size());
    std::vector<uint64_t> x(nrows), y(nrows, 0ull);
    for (uint32_t i = 0; i < nrows; ++i) x[i] = next_u64();
    ms_out = 0.0;
    (void)gf2_spmv_gpu(rp.data(), ci.data(), nrows, nrows, x.data(), y.data(), iters, dev_id, &ms_out);
    const double bytes = double(ci.size()) * 12.0 + double(nrows) * 16.0;
    gbps_out = ms_out > 0.0 ? (bytes / (ms_out * 1e6)) : 0.0;
}

}  // namespace

int main(int argc, char **argv) {
    std::string cases_filter = "c70_0,c80_0,c90_0,c95_0,rsa100,c100_0";
    std::string json_out;
    unsigned team_w = 16u;
    int bg_override = -1;
    int blog_override = -1;
    int med_cut_override = -1;
    uint32_t sieve_half_override = 0u;
    bool kernel_timing = true;
    bool run_spmv = true;
    int gpu_la_mode = -1;
    int dev_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cases" && i + 1 < argc) cases_filter = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--threads" && i + 1 < argc) team_w = unsigned(std::atoi(argv[++i]));
        else if (a == "--bg-threads" && i + 1 < argc) bg_override = std::atoi(argv[++i]);
        else if (a == "--b-log" && i + 1 < argc) blog_override = std::atoi(argv[++i]);
        else if (a == "--med-cut" && i + 1 < argc) med_cut_override = std::atoi(argv[++i]);
        else if (a == "--sieve-half" && i + 1 < argc) sieve_half_override = uint32_t(std::atoi(argv[++i]));
        else if (a == "--device" && i + 1 < argc) dev_id = std::atoi(argv[++i]);
        else if (a == "--gpu-la") gpu_la_mode = 1;
        else if (a == "--cpu-la") gpu_la_mode = 0;
        else if (a == "--no-timing") kernel_timing = false;
        else if (a == "--no-spmv") run_spmv = false;
    }

    gpu::device_info info{};
    if (!gpu::query_device(dev_id, info).ok()) {
        std::fprintf(stderr, "Failed to query GPU device %d\n", dev_id);
        return 1;
    }
    gpu::arch_profile prof = gpu::default_profile(info);
    if (bg_override > 0) prof.bg_cpu_threads = uint32_t(bg_override);
    if (blog_override >= 2 && blog_override <= 7) prof.b_batch_log = uint32_t(blog_override);
    if (med_cut_override >= 32768) prof.med_cut = uint32_t(med_cut_override);

    const double tsc_ghz = calibrate_tsc_ghz();
    std::printf("=== libsbn_v4 GPU SIQS Benchmark ===\n");
    std::printf("Device : %s (%s, %s, %u MPs, L2=%u MB, VRAM=%.1f GiB)\n", info.name, info.arch,
                info.backend == gpu::backend_kind::hip ? "HIP" : "CUDA", info.multiprocessors,
                info.l2_cache_bytes >> 20, double(info.total_vram_bytes) / double(1ull << 30));
    std::printf("Profile: B=%u med_cut=%u bg_cpu=%u/%u timing=%d tsc=%.3f GHz\n\n", 1u << prof.b_batch_log,
                prof.med_cut, prof.bg_cpu_threads, team_w, kernel_timing ? 1 : 0, tsc_ghz);

    // Prepare CPU team (ranks 0 .. team_w-1)
    std::vector<int> cpus(team_w);
    for (unsigned i = 0; i < team_w; ++i) cpus[i] = int(i);
    team_options topts{};
    topts.cpus = cpus.data();
    topts.width = team_w;
    const size_t tbytes = (team_storage_bytes(topts) + 4095u) & ~size_t(4095u);
    void *tmem = std::aligned_alloc(4096u, tbytes);
    team *tm = nullptr;
    if (team_w > 1u && tmem) (void)team_prepare(&tm, topts, tmem, tbytes);

    // Pre-allocate 3 GiB reusable frame (covers up to c100_0 cleanly)
    const size_t frame_cap = 3072ull << 20;
    void *fmem = std::aligned_alloc(4096u, frame_cap);
    if (!fmem) {
        std::fprintf(stderr, "Failed to allocate 3 GiB host frame\n");
        return 1;
    }

    const bool has_custom = (bg_override > 0) || (blog_override >= 2 && blog_override <= 7) || (med_cut_override >= 32768);
    // Warm up GPU runtime & kernels on c50_0
    {
        core::limb wn[kMaxLimbs]{}, wf[kMaxLimbs]{};
        const size_t wnm = parse_dec(kSuite[0].n, wn);
        frame f(fmem, frame_cap);
        exec e{f, tm ? team_all(tm) : team_view{}};
        siqs_params sp{};
        siqs_gpu_params gp{};
        gp.device_id = dev_id;
        gp.use_custom_profile = has_custom;
        gp.profile = prof;
        factor_result res{};
        (void)siqs_gpu_run(e, wn, wnm, sp, gp, wf, res);
    }

    std::string json = "{\n";
    json += "  \"device\": \"" + std::string(info.name) + "\",\n";
    json += "  \"arch\": \"" + std::string(info.arch) + "\",\n";
    json += "  \"backend\": \"" + std::string(info.backend == gpu::backend_kind::hip ? "hip" : "cuda") + "\",\n";
    json += "  \"multiprocessors\": " + std::to_string(info.multiprocessors) + ",\n";
    json += "  \"b_batch\": " + std::to_string(1u << prof.b_batch_log) + ",\n";
    json += "  \"med_cut\": " + std::to_string(prof.med_cut) + ",\n";
    json += "  \"bg_cpu_threads\": " + std::to_string(prof.bg_cpu_threads) + ",\n";
    json += "  \"team_threads\": " + std::to_string(team_w) + ",\n";
    json += "  \"cases\": [\n";

    std::printf("%-8s %7s %7s %6s %6s %6s | %6s %6s %6s %6s %6s | %7s %7s\n", "case", "wall_s", "sieve_s", "filt_s",
                "la_s", "sqrt_s", "k0_s", "k12_s", "k3_s", "k4_s", "k6_s", "tdiv_s", "us/poly");

    bool first_json = true;
    int fails = 0;
    for (const auto &c : kSuite) {
        if (cases_filter != "all" && cases_filter.find(c.name) == std::string::npos) continue;
        core::limb n[kMaxLimbs]{}, fac[kMaxLimbs]{};
        const size_t nm = parse_dec(c.n, n);
        frame f(fmem, frame_cap);
        exec e{f, tm ? team_all(tm) : team_view{}};
        siqs_params sp{};
        if (sieve_half_override > 0u) sp.sieve_half = sieve_half_override;
        siqs_gpu_params gp{};
        gp.device_id = dev_id;
        gp.use_custom_profile = has_custom;
        gp.profile = prof;
        gp.enable_kernel_timing = kernel_timing;
        gp.use_gpu_la = static_cast<int8_t>(gpu_la_mode);
        factor_result res{};
        siqs_stats st_cpu{};
        siqs_gpu_stats st_gpu{};

        const auto t0 = std::chrono::steady_clock::now();
        status st = siqs_gpu_run(e, n, nm, sp, gp, fac, res, &st_cpu, &st_gpu);
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const bool ok = st.ok() && res.found && divides_exact(n, nm, fac, res.factor_limbs);
        if (!ok) ++fails;

        const double cyc_to_s = 1.0 / (tsc_ghz * 1e9);
        const double fb_s = double(st_cpu.fb_cycles) * cyc_to_s;
        const double sieve_s = st_gpu.gpu_sieve_wall_ms * 1e-3;
        const double filt_s = double(st_cpu.filter_cycles) * cyc_to_s;
        const double la_s = double(st_cpu.la_cycles) * cyc_to_s;
        const double sqrt_s = double(st_cpu.sqrt_cycles) * cyc_to_s;
        const double us_poly = st_cpu.b_polys ? (st_gpu.gpu_sieve_wall_ms * 1e3 / double(st_cpu.b_polys)) : 0.0;

        std::printf("%-8s %7.3f %7.3f %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f %6.3f %6.3f | %7.3f %7.2f %s\n", c.name,
                    wall_s, sieve_s, filt_s, la_s, sqrt_s, st_gpu.k0_ms * 1e-3, st_gpu.k1_ms * 1e-3,
                    st_gpu.k3_ms * 1e-3, st_gpu.k4_ms * 1e-3, st_gpu.k6_ms * 1e-3, st_gpu.cpu_tdiv_wall_ms * 1e-3,
                    us_poly, ok ? "OK" : "FAIL");
        std::fflush(stdout);

        char buf[1280];
        std::snprintf(
            buf, sizeof(buf),
            "%s    {\"name\":\"%s\",\"digits\":%d,\"bits\":%d,\"ok\":%s,\"wall_s\":%.4f,\"fb_s\":%.4f,"
            "\"sieve_s\":%.4f,\"filter_s\":%.4f,\"la_s\":%.4f,\"sqrt_s\":%.4f,\"k0_s\":%.4f,\"k1_s\":%.4f,"
            "\"k2_s\":%.4f,\"k3_s\":%.4f,\"k4_s\":%.4f,\"k6_s\":%.4f,\"gpu_kern_s\":%.4f,\"tdiv_wall_s\":%.4f,"
            "\"us_per_poly\":%.3f,\"k\":%u,\"q2\":%d,\"fb\":%u,\"M\":%u,\"a_polys\":%u,\"b_polys\":%u,"
            "\"full\":%u,\"lp1\":%u,\"lp2\":%u,\"mat_r\":%u,\"mat_c\":%u,\"la_it\":%u,\"survivors\":%llu,"
            "\"filt_rels\":%llu,\"rep_ovf\":%llu}",
            first_json ? "" : ",\n", c.name, c.digits, c.bits, ok ? "true" : "false", wall_s, fb_s, sieve_s, filt_s,
            la_s, sqrt_s, st_gpu.k0_ms * 1e-3, st_gpu.k1_ms * 1e-3, st_gpu.k2_ms * 1e-3, st_gpu.k3_ms * 1e-3,
            st_gpu.k4_ms * 1e-3, st_gpu.k6_ms * 1e-3, st_gpu.gpu_kernel_total_ms * 1e-3, st_gpu.cpu_tdiv_wall_ms * 1e-3,
            us_poly, st_cpu.multiplier, st_cpu.used_q2 ? 1 : 0, st_cpu.fb_size, st_cpu.sieve_half, st_cpu.a_polys,
            st_cpu.b_polys, st_cpu.full_rels, st_cpu.lp1_rels, st_cpu.lp2_rels, st_cpu.matrix_rows, st_cpu.matrix_cols,
            st_cpu.lanczos_iters, (unsigned long long)st_gpu.gpu_survivors,
            (unsigned long long)st_gpu.gpu_filtered_rels, (unsigned long long)st_gpu.gpu_rep_overflows);
        json += buf;
        first_json = false;
    }
    json += "\n  ]";

    if (run_spmv) {
        double ms_113k = 0.0, gbps_113k = 0.0, ms_1m = 0.0, gbps_1m = 0.0;
        bench_spmv_case(113000u, 56u, 50, dev_id, ms_113k, gbps_113k);
        bench_spmv_case(1000000u, 80u, 20, dev_id, ms_1m, gbps_1m);
        std::printf("\nGF(2)^64 CSR SpMV:\n");
        std::printf("  SIQS 113K x 113K (w=56): %.4f ms/iter (%.1f GB/s eff gather-BW)\n", ms_113k, gbps_113k);
        std::printf("  GNFS   1M x   1M (w=80): %.4f ms/iter (%.1f GB/s eff gather-BW)\n", ms_1m, gbps_1m);
        char sbuf[256];
        std::snprintf(sbuf, sizeof(sbuf),
                      ",\n  \"spmv\": {\"siqs_113k_ms\":%.4f,\"siqs_113k_gbps\":%.2f,\"gnfs_1m_ms\":%.4f,"
                      "\"gnfs_1m_gbps\":%.2f}",
                      ms_113k, gbps_113k, ms_1m, gbps_1m);
        json += sbuf;
    }
    json += "\n}\n";

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << json;
        std::printf("\nWrote %s\n", json_out.c_str());
    }

    std::free(fmem);
    if (tm) team_destroy(tm);
    std::free(tmem);
    return fails ? 1 : 0;
}
