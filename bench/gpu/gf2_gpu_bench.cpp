// SPDX-License-Identifier: LGPL-3.0-or-later
// Benchmark: CPU 16T 64-bit vs GPU 128-bit Block Lanczos over GF(2) across SIQS and GNFS scales.
// Measures:
//   1. GF(2)^64 vs GF(2)^128 GPU CSR SpMV microbenchmark (kSub in {8, 16}, stream vs cached)
//   2. Full end-to-end verified Block Lanczos solves (CPU 16T vs GPU 128-bit) on SIQS & GNFS matrices
//      with per-phase GPU kernel breakdown (spmv_m, dense_m, spmv_mt, gram, update, cpu_step, upload, extract).
#include "common/algo.hpp"
#include "factor/gf2.hpp"
#include "factor/gpu/gf2_gpu.hpp"
#include "factor/gpu/siqs_gpu.hpp"
#include "gpu/runtime.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace sbn4;
using namespace sbn4::factor;

namespace {

struct bench_mat_spec {
    const char *name;
    const char *regime;
    uint32_t nrows;
    uint32_t excess;
    uint32_t dense_rows;
    uint32_t avg_w;
    bool full_solve_default;  // false for huge 1M if quick mode requested
};

static constexpr bench_mat_spec kSpecs[] = {
    {"siqs_67k", "SIQS c90", 67000u, 128u, 64u, 56u, true},
    {"siqs_111k", "SIQS c100", 111000u, 128u, 64u, 56u, true},
    {"gnfs_250k", "GNFS ~c125", 250000u, 128u, 64u, 72u, true},
    {"gnfs_500k", "GNFS ~c140", 500000u, 128u, 64u, 80u, true},
    {"gnfs_1m", "GNFS ~c155", 1000000u, 128u, 64u, 80u, false},
};

struct owned_mat {
    std::vector<uint64_t> dense_cols;
    std::vector<uint32_t> row_ptr, row_cols, col_ptr, col_rows;
    gf2_matrix view{};
};

// Realistic filtered SIQS/GNFS sparse+dense GF(2) matrix generator:
//   - Top `dense_rows` rows packed in `dense_cols[ncols]` (~50% density)
//   - Sparse rows ordered heavier-to-lighter (linear taper from 1.6*avg_w down to 0.4*avg_w, matching filter_run)
//   - Exact sorted unique column indices per row and exact CSC transpose.
owned_mat build_matrix(const bench_mat_spec &sp, uint64_t seed) {
    owned_mat m{};
    const uint32_t nr = sp.nrows;
    const uint32_t nc = nr + sp.excess;
    const uint32_t dr = sp.dense_rows;
    const uint32_t sr = nr - dr;

    m.dense_cols.assign(nc, 0ull);
    m.row_ptr.assign(sr + 1u, 0u);
    m.row_cols.reserve(size_t(sr) * sp.avg_w + 1024u);

    uint64_t rng = seed;
    auto nxt = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ull;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };

    const uint64_t dmask = (dr == 64u) ? ~0ull : (dr ? ((1ull << dr) - 1ull) : 0ull);
    for (uint32_t j = 0; j < nc; ++j) m.dense_cols[j] = nxt() & dmask;

    std::vector<uint32_t> col_deg(nc, 0u);
    std::vector<uint32_t> row_tmp;
    row_tmp.reserve(sp.avg_w * 3u);

    for (uint32_t r = 0; r < sr; ++r) {
        m.row_ptr[r] = uint32_t(m.row_cols.size());
        // Linear taper from ~1.6*avg_w at r=0 down to ~0.4*avg_w at r=sr-1 (mean == avg_w)
        const double frac = double(r) / double(sr > 1u ? sr - 1u : 1u);
        const uint32_t target_w = uint32_t(double(sp.avg_w) * (1.6 - 1.2 * frac) + 0.5);
        const uint32_t w = target_w < 8u ? 8u : target_w;
        row_tmp.clear();
        for (uint32_t k = 0; k < w; ++k) row_tmp.push_back(uint32_t(nxt() % nc));
        algo::sort(row_tmp.data(), row_tmp.data() + row_tmp.size());
        uint32_t prev = 0xffffffffu;
        for (uint32_t c : row_tmp) {
            if (c != prev) {
                m.row_cols.push_back(c);
                ++col_deg[c];
                prev = c;
            }
        }
    }
    m.row_ptr[sr] = uint32_t(m.row_cols.size());

    // Exact CSC transpose
    m.col_ptr.assign(nc + 1u, 0u);
    for (uint32_t j = 0; j < nc; ++j) m.col_ptr[j + 1u] = m.col_ptr[j] + col_deg[j];
    m.col_rows.assign(m.row_cols.size(), 0u);
    std::vector<uint32_t> cur = m.col_ptr;
    for (uint32_t r = 0; r < sr; ++r) {
        for (uint32_t k = m.row_ptr[r]; k < m.row_ptr[r + 1u]; ++k) {
            m.col_rows[cur[m.row_cols[k]]++] = r;
        }
    }

    m.view.nrows = nr;
    m.view.ncols = nc;
    m.view.dense_rows = dr;
    m.view.sparse_rows = sr;
    m.view.sparse_nnz = m.row_cols.size();
    m.view.dense_cols = dr ? m.dense_cols.data() : nullptr;
    m.view.row_ptr = m.row_ptr.data();
    m.view.row_cols = m.row_cols.data();
    m.view.col_ptr = m.col_ptr.data();
    m.view.col_rows = m.col_rows.data();
    return m;
}

double elapsed_s(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Measure 16-thread CPU 64-bit CSR+CSC SpMV (M*v + M^T*u) ms/iter using exact equal-NNZ team split
// (used to estimate CPU 16T Block Lanczos runtime on 1M without waiting 4+ minutes for 15,800 full iters).
struct cpu_spmv_probe_ctx {
    const gf2_matrix *M = nullptr;
    const uint64_t *v = nullptr;
    uint64_t *ys = nullptr;
    uint64_t *z = nullptr;
    uint32_t rsplit[team_max_width + 1u]{};
    uint32_t csplit[team_max_width + 1u]{};
    team_view tv{};
    int iters = 20;
};

void cpu_spmv_probe_worker(void *p, unsigned rank, unsigned width) {
    auto &c = *static_cast<cpu_spmv_probe_ctx *>(p);
    const gf2_matrix &M = *c.M;
    const uint32_t rlo = c.rsplit[rank], rhi = c.rsplit[rank + 1u];
    const uint32_t clo = c.csplit[rank], chi = c.csplit[rank + 1u];
    const uint32_t *rp = M.row_ptr, *rc = M.row_cols, *cp = M.col_ptr, *cr = M.col_rows;
    for (int it = 0; it < c.iters; ++it) {
        for (uint32_t i = rlo; i < rhi; ++i) {
            uint32_t k = rp[i], end = rp[i + 1u];
            uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (; k + 4u <= end; k += 4u) {
                a0 ^= c.v[rc[k]]; a1 ^= c.v[rc[k + 1u]]; a2 ^= c.v[rc[k + 2u]]; a3 ^= c.v[rc[k + 3u]];
            }
            uint64_t acc = (a0 ^ a1) ^ (a2 ^ a3);
            for (; k < end; ++k) acc ^= c.v[rc[k]];
            c.ys[i] = acc;
        }
        if (width > 1u) team_barrier(c.tv, rank);
        for (uint32_t j = clo; j < chi; ++j) {
            uint32_t k = cp[j], end = cp[j + 1u];
            uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (; k + 4u <= end; k += 4u) {
                a0 ^= c.ys[cr[k]]; a1 ^= c.ys[cr[k + 1u]]; a2 ^= c.ys[cr[k + 2u]]; a3 ^= c.ys[cr[k + 3u]];
            }
            uint64_t acc = (a0 ^ a1) ^ (a2 ^ a3);
            for (; k < end; ++k) acc ^= c.ys[cr[k]];
            c.z[j] = acc;
        }
        if (width > 1u) team_barrier(c.tv, rank);
    }
}

double bench_cpu_spmv_pair_ms(const gf2_matrix &M, team *tm, unsigned W, int iters) {
    std::vector<uint64_t> v(M.ncols, 0x51a5c0de12345678ull), ys(M.sparse_rows, 0ull), z(M.ncols, 0ull);
    cpu_spmv_probe_ctx ctx{};
    ctx.M = &M;
    ctx.v = v.data();
    ctx.ys = ys.data();
    ctx.z = z.data();
    ctx.tv = tm ? team_all(tm) : team_view{};
    ctx.iters = iters;
    auto part = [](const uint32_t *ptr, uint32_t cnt, unsigned w, uint32_t *sp) {
        sp[0] = 0;
        sp[w] = cnt;
        const uint64_t tot = ptr[cnt];
        for (unsigned r = 1u; r < w; ++r) {
            const uint32_t target = uint32_t((tot * r) / w);
            const uint32_t *it = algo::lower_bound(ptr, ptr + cnt + 1u, target);
            uint32_t idx = uint32_t(it - ptr);
            sp[r] = idx > cnt ? cnt : idx;
        }
    };
    const unsigned ew = (tm && W > 1u) ? W : 1u;
    part(M.row_ptr, M.sparse_rows, ew, ctx.rsplit);
    part(M.col_ptr, M.ncols, ew, ctx.csplit);
    // warmup 2 iters
    ctx.iters = 2;
    if (ew > 1u) team_run(ctx.tv, cpu_spmv_probe_worker, &ctx);
    else cpu_spmv_probe_worker(&ctx, 0, 1);
    ctx.iters = iters;
    const auto t0 = std::chrono::steady_clock::now();
    if (ew > 1u) team_run(ctx.tv, cpu_spmv_probe_worker, &ctx);
    else cpu_spmv_probe_worker(&ctx, 0, 1);
    return elapsed_s(t0) * 1e3 / double(iters);
}

}  // namespace

int main(int argc, char **argv) {
    std::string cases_filter = "all";
    std::string json_out;
    unsigned team_w = 16u;
    int dev_id = 0;
    uint32_t subw_override = 0u;
    uint32_t mode_override = 0u;  // 0=auto, 1=flat32, 2=strip64k(1MB), 3=strip128k(2MB), 4=strip256k(4MB)
    int stream_override = -1;
    uint32_t probe_override = 0u;
    bool full_1m = false;
    bool run_spmv_ab = true;
    bool run_cpu = true;
    bool enable_timing = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cases" && i + 1 < argc) cases_filter = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--threads" && i + 1 < argc) team_w = unsigned(std::atoi(argv[++i]));
        else if (a == "--device" && i + 1 < argc) dev_id = std::atoi(argv[++i]);
        else if (a == "--subw" && i + 1 < argc) subw_override = unsigned(std::atoi(argv[++i]));
        else if (a == "--mode" && i + 1 < argc) mode_override = unsigned(std::atoi(argv[++i]));
        else if (a == "--probe" && i + 1 < argc) probe_override = unsigned(std::atoi(argv[++i]));
        else if (a == "--stream" && i + 1 < argc) stream_override = std::atoi(argv[++i]);
        else if (a == "--full-1m") full_1m = true;
        else if (a == "--no-spmv-ab") run_spmv_ab = false;
        else if (a == "--no-cpu") run_cpu = false;
        else if (a == "--no-timing") enable_timing = false;
    }

    gpu::device_info info{};
    if (!gpu::query_device(dev_id, info).ok()) {
        std::fprintf(stderr, "Failed to query GPU device %d\n", dev_id);
        return 1;
    }

    std::printf("=== libsbn_v4 GF(2) Block Lanczos Benchmark (CPU %uT 64-bit vs GPU 128-bit) ===\n", team_w);
    std::printf("Device: %s (%s, %s, %u MPs, L2=%u MB, VRAM=%.1f GiB)\n\n", info.name, info.arch,
                info.backend == gpu::backend_kind::hip ? "HIP" : "CUDA", info.multiprocessors,
                info.l2_cache_bytes >> 20, double(info.total_vram_bytes) / double(1ull << 30));

    std::vector<int> cpus(team_w);
    for (unsigned i = 0; i < team_w; ++i) cpus[i] = int(i);
    team_options topts{};
    topts.cpus = cpus.data();
    topts.width = team_w;
    const size_t tbytes = (team_storage_bytes(topts) + 4095u) & ~size_t(4095u);
    void *tmem = std::aligned_alloc(4096u, tbytes);
    team *tm = nullptr;
    if (team_w > 1u && tmem) (void)team_prepare(&tm, topts, tmem, tbytes);

    // 512 MiB reusable host frame (covers 1M x 1M comfortably for both CPU & GPU extraction)
    const size_t frame_cap = 512ull << 20;
    void *fmem = std::aligned_alloc(4096u, frame_cap);
    if (!fmem) {
        std::fprintf(stderr, "Failed to allocate 512 MiB host frame\n");
        return 1;
    }

    // Warmup GPU runtime with a tiny solve
    {
        bench_mat_spec wspec{"warm", "warm", 4096u, 128u, 64u, 48u, true};
        auto wm = build_matrix(wspec, 0x1234ull);
        std::vector<uint64_t> deps(wm.view.ncols, 0ull);
        frame f(fmem, frame_cap);
        exec e{f, tm ? team_all(tm) : team_view{}};
        gf2_solve_result r{};
        gf2_gpu_params gp{};
        gp.device_id = dev_id;
        (void)gf2_block_lanczos_gpu(wm.view, e, deps.data(), r, gp);
    }

    std::string json = "{\n";
    json += "  \"device\": \"" + std::string(info.name) + "\",\n";
    json += "  \"arch\": \"" + std::string(info.arch) + "\",\n";
    json += "  \"backend\": \"" + std::string(info.backend == gpu::backend_kind::hip ? "hip" : "cuda") + "\",\n";
    json += "  \"multiprocessors\": " + std::to_string(info.multiprocessors) + ",\n";
    json += "  \"l2_mb\": " + std::to_string(info.l2_cache_bytes >> 20) + ",\n";
    json += "  \"cpu_threads\": " + std::to_string(team_w) + ",\n";
    json += "  \"cases\": [\n";

    bool first_json = true;
    int fails = 0;

    for (const auto &sp : kSpecs) {
        if (cases_filter != "all" && cases_filter.find(sp.name) == std::string::npos) continue;
        std::printf("--- %s (%s): %u x %u (dense=%u, avg_w=%u) ---\n", sp.name, sp.regime, sp.nrows,
                    sp.nrows + sp.excess, sp.dense_rows, sp.avg_w);
        std::fflush(stdout);

        auto om = build_matrix(sp, 0x51a5beef00000001ull ^ sp.nrows);
        const size_t nnz = om.view.sparse_nnz;
        const double real_avg_w = double(nnz) / double(om.view.sparse_rows);

        // Optional SpMV 64b vs 128b microbenchmark (subw 8 vs 16, stream vs cached)
        double spmv64_ms = 0.0, spmv128_s8c_ms = 0.0, spmv128_s8s_ms = 0.0, spmv128_s16c_ms = 0.0, spmv128_s16s_ms = 0.0;
        if (run_spmv_ab) {
            const int siters = (sp.nrows >= 500000u) ? 20 : 50;
            std::vector<uint64_t> x64(om.view.ncols, 0x123456789abcdef0ull), y64(om.view.sparse_rows, 0ull);
            std::vector<gf2_b128> x128(om.view.ncols, {0x123456789abcdef0ull, 0xfedcba9876543210ull}),
                y128(om.view.sparse_rows);
            (void)gf2_spmv_gpu(om.row_ptr.data(), om.row_cols.data(), om.view.sparse_rows, om.view.ncols, x64.data(),
                               y64.data(), siters, dev_id, &spmv64_ms);
            (void)gf2_spmv128_gpu(om.row_ptr.data(), om.row_cols.data(), om.view.sparse_rows, om.view.ncols,
                                  x128.data(), y128.data(), siters, dev_id, 8u, false, &spmv128_s8c_ms);
            (void)gf2_spmv128_gpu(om.row_ptr.data(), om.row_cols.data(), om.view.sparse_rows, om.view.ncols,
                                  x128.data(), y128.data(), siters, dev_id, 8u, true, &spmv128_s8s_ms);
            (void)gf2_spmv128_gpu(om.row_ptr.data(), om.row_cols.data(), om.view.sparse_rows, om.view.ncols,
                                  x128.data(), y128.data(), siters, dev_id, 16u, false, &spmv128_s16c_ms);
            (void)gf2_spmv128_gpu(om.row_ptr.data(), om.row_cols.data(), om.view.sparse_rows, om.view.ncols,
                                  x128.data(), y128.data(), siters, dev_id, 16u, true, &spmv128_s16s_ms);
            const double bytes64 = double(nnz) * 12.0 + double(om.view.sparse_rows) * 16.0;
            const double bytes128 = double(nnz) * 20.0 + double(om.view.sparse_rows) * 24.0;
            const double min128 = std::min(std::min(spmv128_s8c_ms, spmv128_s8s_ms),
                                           std::min(spmv128_s16c_ms, spmv128_s16s_ms));
            std::printf("  SpMV: 64b=%.4fms (%.1f GB/s) | 128b: sub8(c=%.4f s=%.4f) sub16(c=%.4f s=%.4f) -> best=%.4fms (%.1f GB/s eff, %.2fx bits/s vs 64b)\n",
                        spmv64_ms, bytes64 / (spmv64_ms * 1e6), spmv128_s8c_ms, spmv128_s8s_ms, spmv128_s16c_ms,
                        spmv128_s16s_ms, min128, bytes128 / (min128 * 1e6), (2.0 * spmv64_ms) / min128);
            std::fflush(stdout);
        }

        const bool do_full = (probe_override == 0u) && (sp.full_solve_default || full_1m);
        const uint32_t probe_iters = do_full ? 0u : (probe_override ? probe_override : 200u);

        // 1. GPU 128-bit Block Lanczos
        std::vector<uint64_t> deps_gpu(om.view.ncols, 0ull);
        gf2_solve_result res_gpu{};
        gf2_gpu_stats gs{};
        bool gpu_ok = false;
        double gpu_s = 0.0;
        {
            frame f(fmem, frame_cap);
            exec e{f, tm ? team_all(tm) : team_view{}};
            gf2_gpu_params gp{};
            gp.device_id = dev_id;
            gp.subwarp_width = subw_override;
            gp.spmv_mode = static_cast<gf2_spmv_mode>(mode_override);
            gp.stream_indices = static_cast<int8_t>(stream_override);
            gp.enable_timing = enable_timing;
            gp.max_iters_override = probe_iters;
            const auto t0 = std::chrono::steady_clock::now();
            status st = gf2_block_lanczos_gpu(om.view, e, deps_gpu.data(), res_gpu, gp, 0x51a5c0de12345678ull, &gs);
            gpu_s = elapsed_s(t0);
            if (do_full) {
                const uint64_t vm = gf2_verify_deps(om.view, deps_gpu.data(), res_gpu.num_deps, f);
                const uint64_t wm = (res_gpu.num_deps == 64u) ? ~0ull : ((1ull << res_gpu.num_deps) - 1ull);
                gpu_ok = st.ok() && res_gpu.num_deps >= 60u && vm == wm;
            } else {
                gpu_ok = st.ok() && res_gpu.iterations == probe_iters;
            }
        }
        if (!gpu_ok) ++fails;

        const double gpu_ms_per_it = res_gpu.iterations ? (gs.loop_wall_ms / double(res_gpu.iterations)) : 0.0;
        const double est_gpu_full_s =
            do_full ? gpu_s : ((gpu_ms_per_it * (double(sp.nrows) / 127.2) + gs.upload_ms + 250.0) * 1e-3);

        static constexpr const char *kModeNames[] = {"auto", "flat32", "s64k", "s128k", "s256k"};
        const char *mname = kModeNames[unsigned(gs.active_mode) < 5u ? unsigned(gs.active_mode) : 0u];
        std::printf("  GPU 128b [%s %s sub=%u strm=%d]: %s it=%u deps=%u wall=%.3fs (%.3f ms/it)%s\n",
                    do_full ? "FULL" : "PROBE", mname, gs.subwarp_width,
                    gs.used_stream_indices ? 1 : 0, gpu_ok ? "OK" : "FAIL", res_gpu.iterations, res_gpu.num_deps,
                    gpu_s, gpu_ms_per_it, do_full ? "" : " [extrap below]");
        if (enable_timing) {
            std::printf("    breakdown: upload=%.1fms spmv_m=%.1fms dense_m=%.1fms spmv_mt=%.1fms gram=%.1fms upd=%.1fms cpu_step=%.1fms ext=%.1fms\n",
                        gs.upload_ms, gs.spmv_m_ms, gs.dense_m_ms, gs.spmv_mt_ms, gs.gram_ms, gs.update_ms,
                        gs.cpu_step_ms, gs.extract_ms);
        }
        std::fflush(stdout);

        // 2. CPU 16T 64-bit Block Lanczos (full on <=500K; on 1M when !full_1m, measure 20-iter 16T CSR+CSC SpMV pair!)
        double cpu_s = 0.0;
        double cpu_ms_per_it = 0.0;
        gf2_solve_result res_cpu{};
        bool cpu_ok = true;
        if (run_cpu && do_full) {
            std::vector<uint64_t> deps_cpu(om.view.ncols, 0ull);
            frame f(fmem, frame_cap);
            exec e{f, tm ? team_all(tm) : team_view{}};
            const auto t0 = std::chrono::steady_clock::now();
            status st = gf2_block_lanczos(om.view, e, deps_cpu.data(), res_cpu, 0x51a5c0de12345678ull);
            cpu_s = elapsed_s(t0);
            const uint64_t vm = gf2_verify_deps(om.view, deps_cpu.data(), res_cpu.num_deps, f);
            const uint64_t wm = (res_cpu.num_deps == 64u) ? ~0ull : ((1ull << res_cpu.num_deps) - 1ull);
            cpu_ok = st.ok() && res_cpu.num_deps >= 60u && vm == wm;
            if (!cpu_ok) ++fails;
            cpu_ms_per_it = res_cpu.iterations ? (cpu_s * 1e3 / double(res_cpu.iterations)) : 0.0;
            std::printf("  CPU 64b (%uT): %s it=%u deps=%u wall=%.3fs (%.3f ms/it) -> GPU speedup: %.2fx\n", team_w,
                        cpu_ok ? "OK" : "FAIL", res_cpu.iterations, res_cpu.num_deps, cpu_s, cpu_ms_per_it,
                        gpu_s > 0.0 ? (cpu_s / gpu_s) : 0.0);
            std::fflush(stdout);
        } else if (!do_full) {
            if (run_cpu) {
                // Measure exact 16T CSR+CSC SpMV pair (M*v + M^T*u); in real CPU Block Lanczos at 500K+,
                // SpMV+SpMV^T accounts for ~85% of total iteration time (the rest is dense+gram+M4R update).
                const double spmv_pair_ms = bench_cpu_spmv_pair_ms(om.view, tm, team_w, 20);
                cpu_ms_per_it = spmv_pair_ms / 0.88;  // conservative lower bound on total CPU iter time
                cpu_s = (cpu_ms_per_it * (double(sp.nrows) / 63.24)) * 1e-3;
                std::printf("  CPU 64b (%uT) [PROBE SpMV+SpMV^T=%.3f ms/it -> est %.3f ms/it, ~%.0f iters]: est %.2fs -> GPU speedup: %.2fx\n",
                            team_w, spmv_pair_ms, cpu_ms_per_it, double(sp.nrows) / 63.24, cpu_s,
                            est_gpu_full_s > 0.0 ? (cpu_s / est_gpu_full_s) : 0.0);
            }
            std::printf("  GPU 128b est full solve (~%.0f iters): %.2fs\n", double(sp.nrows) / 127.2, est_gpu_full_s);
            std::fflush(stdout);
        }

        char buf[1600];
        std::snprintf(
            buf, sizeof(buf),
            "%s    {\"name\":\"%s\",\"regime\":\"%s\",\"nrows\":%u,\"ncols\":%u,\"dense_rows\":%u,\"nnz\":%zu,"
            "\"avg_w\":%.2f,\"full_solve\":%s,\"gpu_ok\":%s,\"gpu_s\":%.4f,\"gpu_est_full_s\":%.4f,"
            "\"gpu_iters\":%u,\"gpu_deps\":%u,\"gpu_ms_per_it\":%.4f,\"mode\":\"%s\",\"subwarp_w\":%u,\"stream_idx\":%s,"
            "\"upload_ms\":%.2f,\"spmv_m_ms\":%.2f,\"dense_m_ms\":%.2f,\"spmv_mt_ms\":%.2f,\"gram_ms\":%.2f,"
            "\"update_ms\":%.2f,\"cpu_step_ms\":%.2f,\"extract_ms\":%.2f,"
            "\"cpu_ok\":%s,\"cpu_s\":%.4f,\"cpu_iters\":%u,\"cpu_deps\":%u,\"cpu_ms_per_it\":%.4f,"
            "\"speedup\":%.3f,\"spmv64_ms\":%.4f,\"spmv128_s8c_ms\":%.4f,\"spmv128_s8s_ms\":%.4f,"
            "\"spmv128_s16c_ms\":%.4f,\"spmv128_s16s_ms\":%.4f}",
            first_json ? "" : ",\n", sp.name, sp.regime, sp.nrows, om.view.ncols, sp.dense_rows, nnz, real_avg_w,
            do_full ? "true" : "false", gpu_ok ? "true" : "false", gpu_s, est_gpu_full_s, res_gpu.iterations,
            res_gpu.num_deps, gpu_ms_per_it, mname, gs.subwarp_width, gs.used_stream_indices ? "true" : "false",
            gs.upload_ms, gs.spmv_m_ms, gs.dense_m_ms, gs.spmv_mt_ms, gs.gram_ms, gs.update_ms, gs.cpu_step_ms,
            gs.extract_ms, cpu_ok ? "true" : "false", cpu_s, res_cpu.iterations, res_cpu.num_deps, cpu_ms_per_it,
            (run_cpu && est_gpu_full_s > 0.0) ? (cpu_s / est_gpu_full_s) : 0.0, spmv64_ms, spmv128_s8c_ms,
            spmv128_s8s_ms, spmv128_s16c_ms, spmv128_s16s_ms);
        json += buf;
        first_json = false;
    }

    json += "\n  ]\n}\n";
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
