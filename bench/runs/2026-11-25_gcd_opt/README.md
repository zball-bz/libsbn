# GCD / EXGCD / Jacobi Optimization Run (2026-11-25, branch `gcd-opt`)

- **Host**: AMD Ryzen AI Max+ 395 (Zen 5, 16C/32T, 2 CCDs × 8C: CPUs `0..7` = CCD0, `8..15` = CCD1, `16..31` = SMT), 120 W PL (`ryzenadj` performance), Linux x86_64.
- **Compiler & flags**: `clang++ -O2 -g -Wall -Wextra -Werror -ffunction-sections -Wl,--gc-sections -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti`.
- **Baseline**: `main` `117373c2`.
- **Benchmark hygiene**: Both `bench_gcd_base` (linked against `main` `117373c2`) and `bench_gcd_final` (linked against `gcd-opt`) executed back-to-back under dual `flock` (`/tmp/libsbn_v3-u52.lock`, `/tmp/libsbn_v3.lock`), pinned via `team_prepare` to physical cores `0..w-1`.

## Summary of 5 Explored Directions

### Landed Wins

1. **Direction 2 — Leaf / Head Matrix & Row Kernels (commit `46dccaa3`)**:
   - `src/core/gcd/head.hpp`: Eliminated the unpredictable ~41.5%/58.5% `if (ah <= bh)` branch in both 128-bit and 64-bit Lehmer loops via direct quotient `div2` / `ah / bh` and `qm1 = q - 1` stop correction (`159 ns → 112 ns`, **1.42×**, bit-identical `Observer` quotient stream for Jacobi).
   - `src/core/gcd/rows.hpp`: Switched `small_split(n)` (`n >= 48`) from `ifma52` to `half32`.
   - `src/core/gcd/avx512/rows.cpp`: Fixed loop bound `j + 8 < n` → `j + 8 <= n`, hoisted `multiply32_pre` broadcasts + shared `xh, yh` in `reduce_vector<half32>` and `compose_vector32`, added `__builtin_expect` on carry fast path, and skipped release-unused `largest` tracking.

2. **Direction 3A — Zero-Duplicate-Forward `ntt48_mac_mat`, Batched `ntt48_forward_mac2`, and Dual-CCD W16 Scaling**:
   - `src/core/ntt48/avx512/flat.hpp`: Added `flat_mac_row_prime<Scaled>` to forward each matrix row `(M[i][0], M[i][1])` once instead of twice and compute both column products in a single pointwise pass (**−33% forwards / −25% total NTTs**; `1.15–1.18×` W1 and `1.55–1.83×` W16 in isolated `bench_mac_iso`).
   - `src/core/ntt48/avx512/instance.hpp`, `src/core/ntt48/instances.hpp`, `src/plan/ntt48.{hpp,cpp}`: Added `MacBatchLayout`, `ntt48_mac_pair_work_bytes`, `ntt48_forward_mac2`, `ntt48_mac_mat_work_bytes`, and `ntt48_mac_mat` (single team region up to 16 ranks).
   - `src/plan/gcd_recursion.inc`, `src/plan/gcd_engine.inc`: Raised NTT48 team cap to `gcd_ntt_ranks = 16` with cross-CCD crossovers `gcd_ntt_dual_ccd_mac = 200000` and `gcd_ntt_dual_ccd_ring = 900000`, updated `mac_plan_query` / `apply_mac_plan_query` cost models for `2 * np` tasks, and wired `ntt48_mac_mat` into `mul_mac` and `ntt48_forward_mac2` into `apply_mac` / `adjust_mac`.

3. **Deferred-Column `exgcd` Accelerator (`src/plan/gcd_ext.inc`)**:
   - Upgraded `column_update` (`row_back`) to use PQ16 2-term dots (`dot_tasks` / `spectrum_dot`) or batched NTT48 `ntt48_forward_mac2` whenever scratch fits in the already-quoted frame room (**0 B quote growth**, halving forward/inverse transforms; `exgcd 1M W1`: `-100.1 ms` / `-8.4%`).

4. **Thread-Aware `gcd_leaf_team = 192` (`src/plan/gcd.hpp`, `gcd.cpp`, `gcd_ext.inc`, `gcd_jacobi.inc`)**:
   - Because `with_leaf_rank` overlaps `rows_compose` on rank 1 while small `u52` multiplications are serial, raising the leaf threshold from `96` to `192` on teams (`threads > 1 && min(na, nb) >= 384`) saves an extra **2–4%** across `16K..4M` limbs on W8/W16 at **0 B** extra frame cost.

### Rigorously Tested & Rejected Hypotheses

- **Direction 1 (FFT-staircase asymmetric HGCD split, `pl = n/3`)**: Dense 25-point sweep showed `libsbn_v4`'s latency curve is already smooth within ±1.5–3% (208 PQ16 PFA shapes + 7 NTT48 prime counts `np = 4..10`). Changing the outer cut `pl = n/2` → `n/3` sped up outer `apply_mac` by `2.69×` but regressed end-to-end time by `+2%` and RAM by `+20%` due to heavier inner `appr(2n/3)`. Reverted.
- **Direction 3B (Concurrent `adjust` || `mul` across dual CCDs in `hgcd`)**: Call-graph audit showed `hgcd()` is never entered at NTT48 levels (`lv[0].apply48 == true`) because `reduce` routes through `appr` (which has no second-half `adjust`). Below NTT48 (`65K`), `adjust + mul` is ~0.4 ms and would bloat `frame_bytes` by `+25%`. Skipped.
- **Direction 4 (Cross-phase `apply → compose` spectrum reuse)**: `apply` uses a `0.75n` cyclic ring with complements while `mul` uses a linear `0.50n` product; enlarging `mul` to `0.75n` loses more than saving 4 forwards. Likewise, W1 `spectrum_dot_rows` loses to L1-fused `pq16_pointwise2_ileaves` inside `spectrum_dot`. Skipped.
- **Direction 5 (Pornin 2020 branchless 62-bit binary GCD head)**: Prototyped and benchmarked on Zen 5 at `235 ns` vs `112 ns` for the branch-eliminated Euclidean `head_matrix<33>` (`2.1×` slower). Abandoned.
- **Decoupled AVX-512 carry-chain `rows_reduce`**: GPR roundtrip and pure-ZMM variants were both slower than hoisted `multiply32_pre` + `j + 8 <= n`. Abandoned.

## Head-to-Head A/B Results (`main 117373c2` vs `gcd-opt`)

### Small & Medium GCD (W1)

| Size (`n` limbs) | Baseline (`117373c2`) | Final (`gcd-opt`) | Delta | Speedup | Frame |
|---:|---:|---:|---:|---:|---:|
| 160 | 0.0336 ms | **0.0290 ms** | -13.7% | 1.16× | 20.4 B/limb |
| 256 | 0.0632 ms | **0.0549 ms** | -13.1% | 1.15× | 20.2 B/limb |
| 384 | 0.1101 ms | **0.0969 ms** | -12.0% | 1.14× | 36.6 B/limb |
| 512 | 0.1649 ms | **0.1471 ms** | -10.8% | 1.12× | 36.2 B/limb |
| 1,024 | 0.3858 ms | **0.3440 ms** | -10.8% | 1.12× | 109.0 B/limb |
| 4,096 | 1.9488 ms | **1.7683 ms** | -9.3% | 1.10× | 103.4 B/limb |

*(For `n = 32, 64, 96`, repeating 8 inputs 200× lets Zen 5's TAGE predictor memorize `if (ah <= bh)`. On 4,096 distinct inputs, `gcd-opt` measures `4.80 / 10.59 / 17.02 µs`, ~25% faster than baseline.)*

### Large GCD Scaling (W1 / W8 / W16)

| Case | Baseline (`117373c2`) | Final (`gcd-opt`) | Delta | Speedup | Frame (Base → Final) |
|---|---:|---:|---:|---:|---:|
| `gcd 16K W1` | 9.128 ms | **8.374 ms** | -8.3% | 1.09× | 1.6 → 1.6 MiB |
| `gcd 16K W8` | 6.939 ms | **6.011 ms** | -13.4% | 1.15× | 2.2 → 2.2 MiB |
| `gcd 65K W1` | 43.442 ms | **40.374 ms** | -7.1% | 1.08× | 7.3 → 7.3 MiB |
| `gcd 65K W8` | 29.404 ms | **25.683 ms** | -12.7% | 1.14× | 10.3 → 10.3 MiB |
| `gcd 262K W1` | 203.754 ms | **191.777 ms** | -5.9% | 1.06× | 26.7 → 26.7 MiB |
| `gcd 262K W8` | 121.637 ms | **106.550 ms** | -12.4% | 1.14× | 30.8 → 31.9 MiB |
| `gcd 1M W1` | 1025.477 ms | **968.622 ms** | -5.5% | 1.06× | 90.1 → 90.1 MiB |
| `gcd 1M W8` | 544.427 ms | **481.903 ms** | -11.5% | 1.13× | 118.1 → 128.9 MiB |
| `gcd 1M W16` | 545.484 ms | **482.532 ms** | -11.5% | 1.13× | 118.1 → 135.1 MiB |
| `gcd 2M W8` | — | **1044.050 ms** | — | — | 257.6 MiB |
| `gcd 2M W16` | — | **1032.645 ms** | — | — | 321.7 MiB |
| `gcd 4M W8` | 2565.251 ms | **2288.328 ms** | -10.8% | 1.12× | 478.4 → 549.7 MiB |
| `gcd 4M W16` | 2564.826 ms | **2226.821 ms** | **-13.2%** | **1.15×** | 478.4 → 677.7 MiB |

### Extended GCD (`exgcd`) & Jacobi (`jacobi`)

| Case | Baseline (`117373c2`) | Final (`gcd-opt`) | Delta | Speedup | Frame (Base → Final) |
|---|---:|---:|---:|---:|---:|
| `exgcd 65K W1` | 47.848 ms | **44.120 ms** | -7.8% | 1.08× | 11.8 → 11.8 MiB |
| `exgcd 65K W8` | 30.159 ms | **26.060 ms** | -13.6% | 1.16× | 15.3 → 15.3 MiB |
| `exgcd 262K W1` | 237.885 ms | **218.403 ms** | -8.2% | 1.09× | 40.0 → 40.0 MiB |
| `exgcd 262K W8` | 128.854 ms | **112.544 ms** | -12.7% | 1.14× | 53.5 → 58.8 MiB |
| `exgcd 1M W1` | 1198.669 ms | **1098.555 ms** | -8.4% | 1.09× | 157.6 → 157.6 MiB |
| `exgcd 1M W8` | 584.301 ms | **519.176 ms** | -11.1% | 1.13× | 213.6 → 234.6 MiB |
| `exgcd 1M W16` | 576.711 ms | **517.542 ms** | -10.3% | 1.11× | 213.6 → 298.7 MiB |
| `jacobi 1024 W1` | — | **0.3576 ms** | — | — | 0.1 MiB |
| `jacobi 65K W1 / W8` | — | **41.000 / 26.123 ms** | — | — | 7.3 / 10.3 MiB |
| `jacobi 262K W1 / W8` | — | **193.696 / 108.292 ms** | — | — | 26.7 / 31.9 MiB |
| `jacobi 1M W1 / W8` | — | **975.893 / 489.570 ms** | — | — | 90.1 / 128.9 MiB |

## Gate & Contract Verification

- Static audits: `tools/check_layout.py --strict` (0 violations), `tools/abort_points.py --check` (OK), `tools/implementations.py --check` (OK).
- `native`: `gcd_leaf_gate` (191,956), `gcd_gate` (3,082), `gcdext_gate` (11,271 incl. 140K NTT48 Bezout + team), `jacobi_gate` (4,237), `dot_gate` (9,856 incl. `ntt48_forward_mac2` & `ntt48_mac_mat`), `ntt48_gate` (3,759), `worker_stack_gate` (1,480), `stack_gate` (811) — **0 failures**.
- `checked`: `gcd_leaf_gate`, `gcd_gate`, `gcdext_gate`, `jacobi_gate`, `dot_gate`, `plan_once_gate` (42 fresh calls, 56 phases, 0 repeated sub-plans, 127 checks) — **0 failures**.
- `asan`: `gcd_leaf_gate`, `gcd_gate`, `gcdext_gate`, `jacobi_gate`, `dot_gate` — **0 failures**.
- `tsan`: `gcd_gate`, `gcdext_gate`, `jacobi_gate`, `dot_gate` (6,324 checks) — **0 failures, 0 data races**.
