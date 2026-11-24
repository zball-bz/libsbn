# Phase 2 Performance Optimization (`367e9ef0..504dbece`)

Paired 6-layout ABBA comparison of `504dbece` (Phase 2) against the signed-off Phase 1 baseline `367e9ef0`, pinned to CPU 3 (`znver5`, `clang++ -O2 -march=x86-64-v4 ... -mtune=znver5`).

## Changes Covered

1. **`ce482227` — Elementary inner loops (`src/core/fp/exp_parts.hpp`, `src/plan/fexp_parts.cpp`)**:
   - Replaced 4-way 2-pass `div_2by1` in `xp::div1` with 5-way parallel unshifted `mod_1s_2p` (Pass 1) + 5-way parallel bottom-up Hensel exact division (Pass 2) (`#pragma clang loop vectorize(disable) unroll(full)` to preserve scalar `mulx`).
   - Used `core::mulhigh` directly in `hmul` for `n <= 288` (`n <= 448` squaring), early zero return when `na + nb <= n`, and leading-zero pruning when `na > m && nb > m`.
   - Replaced the runtime `std::log2` loop in `reduce_primes` with a `constexpr` table.
2. **`cbb9a0d0` — PQ16 & FP query paths (`src/core/pq16/avx512/pq16.cpp`, `src/plan/{mul,mulmid,spectrum}.{hpp,cpp}`, `src/plan/fp_parts.hpp`, `src/plan/fp_inv.cpp`)**:
   - Added an O(1) constant fast path in `pq16::table_bytes` for `root_bank`-covered branches `[128..131072]` (`radix in {1, 3, 5, 7}`).
   - Replaced binary search in `envelope_entry`, `fold_admitted`, and `rest_admitted` with compile-time direct-indexed LUTs (1120 B each, `static_assert`-verified against all generated entries).
   - Computed fold deficit directly in `fill_plan` and `spectrum_use_bytes` instead of re-running `admits()`.
   - Added route-only `mul_route_pq16` and `mulmid_route_spec` so `km_spec_plan` and `inv_spec` avoid redundant `folded_need`/`mullo_need` frame calculations, unified `inv_spec`'s two `mulmid_query` calls into one, and passed per-use spare rooms into `spectrum_query`/`spectrum_query_on` so `spec_level_bytes` reuses `sp.apply_bytes`.
3. **`504dbece` — Scopeless `Ball` elementary ops & boundary gate (`src/cxx/ball.cpp`, `tests/gate/cxx_boundary_gate.cpp`)**:
   - In `pow`, `root`, `atan2`, and `apply`, when `!current_scope && w.need > plan::fp_inline_max + 2`, enter `run_elem_cold` directly to skip the doomed empty-frame short-room query.
   - Sampled `idle_ball` and `idle_int` inside each team scope immediately before `cx::mul` (R1c review note #1).

## Plan & Table Equivalence Check

Checked bit-for-bit FNV-64 digest across all 196 envelope shapes + non-envelope edge shapes (`pq16_table_bytes`, `pq16_supported`, `pq16_fold_range`, `pq16_ring_rest`) and across `fp_div_query`, `fp_sqrt_query`, and `fp_inv_query` for `k in {1..65536}`, `nb in {1, 2, 3, k/2, k, k+2}`, `threads in {1, 2, 4, 8, 16}`:

- `367e9ef0`: `pq=7548d571ae3d0ce3 fp=24749ffd3ebf015a`
- `504dbece`: `pq=7548d571ae3d0ce3 fp=24749ffd3ebf015a` (100% bit-identical)

## Paired 6-Layout ABBA Results (`504dbece / 367e9ef0`, CPU 3)

Each layout `L0..L5` inserts `16 * L` bytes of `.text` padding before the driver and runs `A B B A` on `taskset -c 3`; medians and `min..max` across the 6 layouts are shown.

### Elementary `fp::*` (in-scope)

| Benchmark | Base (ns) | New (ns) | Med Ratio | Min..Max |
|---|---:|---:|---:|---:|
| `fp_exp_8` | 252.6 | 252.6 | 1.0053 | 0.976..1.021 |
| `fp_log_8` | 204.0 | 204.0 | 0.9962 | 0.983..1.009 |
| `fp_sin_8` | 514.1 | 510.0 | 0.9913 | 0.978..1.012 |
| `fp_atan_8` | 247.3 | 247.9 | 0.9993 | 0.880..1.007 |
| `fp_exp_32` | 1262.1 | 1269.9 | 1.0036 | 0.818..1.020 |
| `fp_log_32` | 1586.0 | 1574.2 | 0.9920 | 0.985..1.000 |
| `fp_sin_32` | 4313.9 | 4316.2 | 0.9991 | 0.996..1.010 |
| `fp_atan_32` | 1842.5 | 1830.7 | 0.9927 | 0.989..1.004 |
| `fp_exp_128` | 7696.9 | 7448.0 | 0.9687 | 0.967..0.972 |
| `fp_log_128` | 7172.7 | 6925.0 | 0.9663 | 0.956..0.973 |
| `fp_sin_128` | 24328.6 | 23897.1 | 0.9822 | 0.968..0.988 |
| `fp_atan_128` | 13335.7 | 13102.9 | 0.9836 | 0.962..0.990 |
| `fp_exp_480` | 71744.1 | 69952.1 | 0.9758 | 0.973..0.977 |
| `fp_log_480` | 64061.7 | 62540.6 | 0.9759 | 0.965..0.985 |
| `fp_sin_480` | 205569.2 | 200549.7 | 0.9792 | 0.963..0.988 |
| `fp_atan_480` | 114601.4 | 116423.5 | 1.0068 | 0.948..1.025 |
| `fp_exp_505` | 82053.4 | 79857.6 | 0.9723 | 0.971..0.977 |
| `fp_log_505` | 69991.2 | 68600.5 | 0.9805 | 0.968..0.986 |
| `fp_sin_505` | 395842.2 | 387966.4 | 0.9808 | 0.976..0.982 |
| `fp_atan_505` | 407490.1 | 393884.8 | 0.9663 | 0.963..0.974 |
| `fp_exp_512` | 82763.5 | 80567.3 | 0.9737 | 0.971..0.976 |
| `fp_log_512` | 110354.7 | 106581.1 | 0.9633 | 0.959..0.968 |
| `fp_sin_512` | 405490.1 | 396530.2 | 0.9784 | 0.972..0.981 |
| `fp_atan_512` | 415866.7 | 401925.1 | 0.9662 | 0.957..0.974 |
| `fp_exp_513` | 125903.4 | 118033.1 | **0.9362** | 0.920..0.941 |
| `fp_log_513` | 110099.6 | 106096.4 | **0.9614** | 0.951..0.971 |
| `fp_sin_513` | 406670.2 | 397106.0 | 0.9780 | 0.972..0.981 |
| `fp_atan_513` | 416651.6 | 403135.7 | 0.9676 | 0.960..0.975 |
| `fp_exp_600` | 161025.2 | 150272.2 | **0.9317** | 0.918..0.941 |
| `fp_log_600` | 139311.4 | 133258.0 | **0.9544** | 0.950..0.966 |
| `fp_sin_600` | 499929.2 | 491351.6 | 0.9821 | 0.978..0.986 |
| `fp_atan_600` | 509717.6 | 492535.5 | 0.9678 | 0.962..0.970 |
| `fp_exp_768` | 243301.7 | 221665.9 | **0.9099** | 0.900..0.927 |
| `fp_log_768` | 200749.6 | 192154.9 | **0.9542** | 0.945..0.960 |
| `fp_sin_768` | 720600.1 | 712907.6 | 0.9906 | 0.980..0.999 |
| `fp_atan_768` | 734389.1 | 708798.2 | 0.9647 | 0.959..0.968 |
| `fp_exp_1024` | 396190.7 | 357854.7 | **0.9016** | 0.892..0.918 |
| `fp_log_1024` | 283940.5 | 282963.0 | 0.9965 | 0.990..1.000 |
| `fp_sin_1024` | 1013549.5 | 1000813.2 | 0.9878 | 0.983..0.992 |
| `fp_atan_1024` | 1025288.5 | 1004592.4 | 0.9798 | 0.975..0.981 |
| `fp_exp_2048` | 779849.2 | 764638.1 | 0.9813 | 0.974..0.992 |
| `fp_log_2048` | 738634.9 | 727314.2 | 0.9848 | 0.982..0.990 |
| `fp_sin_2048` | 2514095.8 | 2486780.7 | 0.9895 | 0.988..0.993 |
| `fp_atan_2048` | 2559091.5 | 2512691.8 | 0.9825 | 0.981..0.986 |

### FP Query Paths (`fp_div_query`, `fp_sqrt_query`, `fp_inv_query`)

| Benchmark | Base (ns) | New (ns) | Med Ratio | Min..Max |
|---|---:|---:|---:|---:|
| `fp_div_query_512` | 8.7 | 8.7 | 1.0046 | 1.002..1.077 |
| `fp_sqrt_query_512` | 6.8 | 6.8 | 1.0063 | 1.001..1.034 |
| `fp_inv_query_512` | 5.2 | 5.2 | 1.0024 | 1.001..1.005 |
| `fp_div_query_700` | 185.4 | 158.5 | **0.8552** | 0.824..0.864 |
| `fp_sqrt_query_700` | 77.6 | 74.1 | 0.9617 | 0.935..1.091 |
| `fp_inv_query_700` | 252.8 | 133.0 | **0.5249** | 0.520..0.541 |
| `fp_div_query_1024` | 250.0 | 219.5 | **0.8798** | 0.859..0.890 |
| `fp_sqrt_query_1024` | 394.3 | 346.7 | **0.8861** | 0.853..0.921 |
| `fp_inv_query_1024` | 317.7 | 195.7 | **0.6155** | 0.609..0.618 |
| `fp_div_query_2048` | 555.0 | 357.0 | **0.6431** | 0.608..0.653 |
| `fp_sqrt_query_2048` | 522.0 | 385.3 | **0.7398** | 0.720..0.761 |
| `fp_inv_query_2048` | 563.6 | 324.5 | **0.5749** | 0.570..0.578 |
| `fp_div_query_4096` | 806.9 | 486.8 | **0.5995** | 0.583..0.605 |
| `fp_sqrt_query_4096` | 726.9 | 563.4 | **0.7714** | 0.765..0.792 |
| `fp_inv_query_4096` | 812.8 | 457.3 | **0.5592** | 0.557..0.565 |
| `fp_div_query_16384` | 1309.5 | 739.0 | **0.5643** | 0.558..0.569 |
| `fp_sqrt_query_16384` | 1072.1 | 787.6 | **0.7361** | 0.697..0.760 |
| `fp_inv_query_16384` | 1304.0 | 713.0 | **0.5417** | 0.536..0.549 |

### Scopeless `cxx::Ball` Elementary & Basic Ops

| Benchmark | Base (ns) | New (ns) | Med Ratio | Min..Max |
|---|---:|---:|---:|---:|
| `ball_noscope_exp_4` | 200.8 | 199.6 | 0.9945 | 0.992..1.001 |
| `ball_noscope_log_4` | 178.2 | 177.9 | 0.9972 | 0.943..1.001 |
| `ball_noscope_atan2_4` | 236.4 | 235.2 | 0.9968 | 0.990..1.002 |
| `ball_noscope_pow_4` | 1039.1 | 1041.2 | 0.9988 | 0.986..1.015 |
| `ball_noscope_exp_32` | 1454.0 | 1428.0 | 0.9844 | 0.946..1.000 |
| `ball_noscope_log_32` | 1686.9 | 1658.9 | 0.9834 | 0.971..1.001 |
| `ball_noscope_atan2_32` | 2456.1 | 2471.8 | 1.0060 | 1.002..1.011 |
| `ball_noscope_pow_32` | 4203.5 | 4147.9 | 0.9888 | 0.966..1.007 |
| `ball_noscope_exp_128` | 8080.7 | 7822.2 | 0.9685 | 0.955..0.975 |
| `ball_noscope_log_128` | 7255.5 | 7014.4 | 0.9665 | 0.964..0.972 |
| `ball_noscope_atan2_128` | 14149.1 | 13646.4 | 0.9663 | 0.956..1.004 |
| `ball_noscope_pow_128` | 17189.7 | 16642.6 | 0.9673 | 0.966..0.970 |
| `ball_noscope_exp_520` | 133593.8 | 123212.4 | **0.9230** | 0.912..0.932 |
| `ball_noscope_log_520` | 118477.6 | 111073.2 | **0.9350** | 0.932..0.955 |
| `ball_noscope_atan2_520` | 434071.3 | 416074.2 | **0.9574** | 0.955..0.967 |
| `ball_noscope_pow_520` | 266331.2 | 246652.3 | **0.9246** | 0.916..0.941 |
| `ball_noscope_exp_600` | 167650.2 | 157505.0 | **0.9371** | 0.923..0.949 |
| `ball_noscope_log_600` | 148517.1 | 137985.7 | **0.9287** | 0.918..0.940 |
| `ball_noscope_atan2_600` | 519869.8 | 499204.0 | **0.9613** | 0.946..0.967 |
| `ball_noscope_pow_600` | 332919.1 | 304989.9 | **0.9162** | 0.903..0.921 |
| `ball_noscope_exp_1024` | 403787.0 | 361527.7 | **0.8960** | 0.889..0.903 |
| `ball_noscope_log_1024` | 291087.6 | 286299.5 | 0.9816 | 0.973..0.990 |
| `ball_noscope_atan2_1024` | 1046173.7 | 1021087.4 | 0.9756 | 0.971..0.982 |
| `ball_noscope_pow_1024` | 718805.1 | 672388.2 | **0.9355** | 0.928..0.938 |
| `ball_noscope_mul_4` | 27.0 | 27.2 | 1.0082 | 0.990..1.014 |
| `ball_noscope_div_4` | 54.3 | 54.3 | 0.9998 | 0.999..1.000 |
| `ball_noscope_sqrt_4` | 61.8 | 61.8 | 1.0000 | 0.996..1.003 |
| `ball_noscope_mul_200` | 966.8 | 966.0 | 0.9983 | 0.996..1.008 |
| `ball_noscope_div_200` | 1463.9 | 1466.3 | 1.0007 | 0.983..1.007 |
| `ball_noscope_sqrt_200` | 1468.5 | 1455.3 | 0.9934 | 0.988..1.035 |
| `ball_noscope_mul_1024` | 8498.5 | 8440.3 | 0.9968 | 0.968..1.003 |
| `ball_noscope_div_1024` | 18848.3 | 18745.2 | 0.9969 | 0.974..1.003 |
| `ball_noscope_sqrt_1024` | 20680.9 | 20507.7 | 0.9932 | 0.987..0.998 |
