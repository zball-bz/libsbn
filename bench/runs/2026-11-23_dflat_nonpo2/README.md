# Dual-Rank-per-Prime Flat NTT48 & Non-Power-of-Two Thread Scaling (2026-11-23)

Host: Ryzen 9 9950X (16C/32T Zen 5, 2 CCDs of 8 cores / 32 MiB L3 each).
Baseline: `f116513b` (`refactor`).

## Summary of Changes

1. **Dual-rank-per-prime Flat NTT48 (`DualFlatTeamRun`, `flat_dual_prime`)**:
   - `src/core/ntt48/avx512/rows.hpp`: factored `colpass_fwd_range` and `colpass_fwdT_range` out of `colpass_fwd` and `colpass_fwdT` so column passes can be split across two cooperating ranks without duplicating template instances.
   - `src/core/ntt48/avx512/flat.hpp`: added `flat_decode_range`, `FlatPairSync` / `flat_pair_sync` (with `_mm_pause` + `team::yield()` backoff for oversubscribed teams), `flat_store_slice` (streaming threshold matched to `flat_store_plane` using `lbw` for linear/square and `g.Zw` for middle), and `flat_dual_prime<Kind, Scaled>` for `Kind = 0` (linear mul / full ring), `Kind = 1` (sqr), and `Kind = 2` (middle product `ARM_TMP`).
   - `src/core/ntt48/avx512/instance.hpp`: added `DualFlatTeamRun` / `dual_flat_team_rank`, activated when `fw >= 2 * PN && g.M2 > CR_BLK_MIN && !cached && !c.decoded && (g.full || g.lbv > g.M2 / 2)`. Adjacent rank pairs `(2q, 2q+1)` cooperate on prime `q` using their existing page-aligned per-worker spans (`A` and `Y`, claimed through `frame::take` for ASan poisoning safety and zero extra `work_bytes`), followed by the existing `team_barrier` and parallel `emit_fn`.

2. **Non-power-of-two thread scaling (`src/plan/ntt48.cpp`, `src/plan/mulmid.cpp`, `src/plan/mul.cpp`)**:
   - `src/plan/ntt48.cpp`: decoupled NTT48 execution width from the power-of-two rule classes `{2, 4, 8, 16, 32}` for physical counts `< 16`, while keeping `threads >= 16` capped at `16` (avoiding SMT regressions on 16C/32T for `17..31` and `32+`).
     - Bailey scales across physical non-po2 thread counts `< 16` both inside and above `ntt48_team_rule_last_total`; for `9..11` threads, Bailey widens only once `total >= 1048576` (past 1-CCD L3 spill) so fill-first `8+1`/`8+2` layouts never regress below 1M total.
     - Single-CCD Flat matches prime count to width on `W3` (`np=6, w=3` up to `800K`) and `W5..7` (`np=w`). Dual-CCD widths (`>= 8`) keep 1-CCD `Flat W8` until Bailey takes over, ensuring zero regression on fill-first (`8+k`) as well as split (`5+5`/`6+6`) CCD layouts. Direct callers requesting `width >= 2 * np` on Flat plans use `DualFlatTeamRun`.
   - `src/plan/mulmid.cpp`: enabled non-po2 widths for `ntt48_middle_bailey`, `ntt48_middle`, `ntt48_ring`, and `mulmid_query_method`, capping `mid_threads` at `16` for all `threads >= 16`.
     - `W3` / `W5..7`: single-round Flat (`np=6`/`np=w`) up to `an <= 400000`, Bailey above `400000`.
     - `W10..11`: 1-CCD Flat W8 up to `an <= 500000`, Bailey on all `threads` above `500000`.
     - `W12..15`: 1-CCD Flat W8 up to `an <= 455389` (the `M2 = 65536` L3-spill boundary in `tuning_mulmid_w8`), Bailey on all `threads` above `455389`.
     - `W9` and `W16`: follow the table's Flat W8 / Bailey split (`W9` widens on Bailey above `720869`; `W16` is unchanged from `f116513b`).
     - Stored-spectrum routing (`mulmid_route_spec` with `for_spectrum = true`) keeps the table's Flat/Bailey split without non-po2 Bailey promotion.
   - `src/plan/mul.cpp`: harmonic throughput interpolation in `mul_cost_ns` between adjacent measured anchor widths `{1, 2, 4, 8, 16}` for non-po2 `threads` in the NTT48 team range (bit-identical for power-of-two widths and capped at `16` for `threads >= 16`).

## Microarchitectural Notes: Dual-CCD Layouts & `e.stack` Frame Reuse

- Standalone Dual-Flat (`ntt48_query_middle(..., w=16, bailey=false)`) beats 1-CCD `Flat W8` by 1.07–1.84× and `Bailey W16` by 1.14–1.30× at `bn = 32K–327K`. However, on fill-first topologies (`8+k`), `Flat W8` already fits inside a single 8-core CCD's 32 MiB L3, so crossing CCDs with cached worker frames below the L3-spill boundary regresses fill-first layouts (and interleaving 1-CCD `W8` steps with dual-CCD `Dual-Flat` steps on `e.stack` ping-pongs dirty frames across Infinity Fabric).
- Automatic routing therefore keeps dual-CCD widths (`W9..16`) on 1-CCD `Flat W8` below the universal L3-spill boundary where NT-store `Bailey` beats `Flat W8` on **both** fill-first (`8+2`/`8+4`/`8+6`) and split (`5+5`/`6+6`) layouts, while `DualFlatTeamRun` remains available for explicit `width >= 2 * np` Flat plans and future topologies with smaller CCDs.

## Interleaved ABBA Benchmark Results (`f116513b` vs HEAD)

Compiled with identical `-O2 -DNDEBUG` `native` flags; per-suite interleaved A-B-B-A passes; each point is the mean of two medians (5–15 iterations each).

### Single-CCD Non-Power-of-Two: `W3` (`{12, 13, 14}`) & `W6` (`{12..15, 8, 9}`)

| `n` (limbs) | `W3` `mul` / `sqr` / `mid(2n,n)` ratio | `W6` `mul` / `sqr` / `mid(2n,n)` ratio |
|---:|---:|---:|
| 32768 | 1.002 / 1.012 / **0.862** | 0.977 / 0.980 / 0.981 |
| 65536 | 1.010 / 1.008 / **0.688** | **0.666** / **0.667** / **0.670** |
| 98304 | **0.676** / **0.684** / — | **0.646** / **0.646** / — |
| 131072 | **0.682** / **0.690** / **0.767** | **0.678** / **0.671** / **0.859** |
| 196608 | **0.677** / **0.676** / **0.695** | **0.647** / **0.644** / **0.799** |
| 262144 | **0.708** / **0.682** / **0.897** | **0.698** / **0.673** / **0.892** |
| 327680 | **0.730** / **0.745** / **0.885** | **0.868** / **0.869** / **0.855** |
| 524288 | 0.997 / 1.000 / **0.752** | **0.751** / **0.723** / **0.683** |
| 1048576 | **0.696** / **0.708** / **0.696** | **0.768** / **0.755** / **0.744** |
| 2097152 | **0.695** / **0.698** / — | **0.733** / **0.735** / — |

### `W12` — Fill-First `8+4` (`{12..15, 8..11, 0..3}`) & Split `6+6` (`{12..15, 8, 9, 0..5}`)

| `n` (limbs) | `8+4` `mul` / `sqr` / `mid(2n,n)` ratio | `6+6` `mul` / `sqr` / `mid(2n,n)` ratio |
|---:|---:|---:|
| 32768 | 1.011 / 1.018 / 1.012 | 1.008 / 1.001 / 1.067 |
| 65536 | 1.004 / 1.008 / 0.987 | 1.019 / 1.010 / 0.960 |
| 131072 | 0.998 / 1.008 / 0.968 | 0.998 / 1.005 / 0.974 |
| 196608 | 0.996 / 1.012 / 0.997 | 1.005 / 1.004 / 0.984 |
| 262144 | 1.023 / 1.012 / **0.872** | 1.013 / 1.003 / **0.766** |
| 327680 | **0.824** / 0.984 / **0.781** | **0.693** / **0.753** / **0.839** |
| 524288 | **0.692** / **0.756** / **0.633** | **0.617** / **0.658** / **0.614** |
| 1048576 | **0.670** / **0.717** / **0.640** | **0.761** / **0.794** / **0.750** |
| 2097152 | **0.651** / **0.688** / — | **0.777** / **0.772** / — |

`W12` `fp` at `1048576` limbs:
- Fill-first `8+4`: `fp_inv` `10.214 -> 9.505 ms` (**0.931×**), `fp_div` `13.490 -> 11.993 ms` (**0.889×**), `fp_sqrt` `14.064 -> 13.187 ms` (**0.938×**).
- Split `6+6`: `fp_inv` `11.679 -> 10.900 ms` (**0.933×**), `fp_div` `14.528 -> 12.384 ms` (**0.852×**), `fp_sqrt` `15.909 -> 12.881 ms` (**0.810×**).

### `W10` (`8+2` Fill-First & `5+5` Split) and `W14` (`8+6` Fill-First)

| `n` (limbs) | `W10 8+2` `mul` / `sqr` / `mid` | `W10 5+5` `mul` / `sqr` / `mid` | `W14 8+6` `mul` / `sqr` / `mid` |
|---:|---:|---:|---:|
| 65536 | 0.996 / 1.003 / 1.004 | 0.999 / 0.996 / 0.968 | 1.016 / 1.003 / 0.987 |
| 131072 | 0.994 / 0.999 / 1.010 | 0.992 / 0.992 / 0.986 | 1.007 / 1.010 / 0.957 |
| 196608 | 1.018 / 1.013 / 1.037 | 1.010 / 0.990 / 1.034 | 1.009 / 1.005 / 0.964 |
| 262144 | 0.999 / 1.011 / 0.975 | 1.008 / 1.002 / **0.846** | 1.009 / 1.009 / **0.778** |
| 327680 | 0.997 / 1.008 / **0.909** | 1.001 / 1.000 / 0.967 | **0.802** / **0.843** / **0.746** |
| 524288 | **0.839** / **0.902** / **0.759** | **0.686** / **0.741** / **0.668** | **0.595** / **0.748** / **0.586** |
| 1048576 | **0.779** / **0.851** / **0.759** | **0.901** / **0.892** / **0.860** | **0.571** / **0.637** / **0.585** |
| 2097152 | **0.750** / **0.777** / — | **0.853** / **0.867** / — | **0.598** / **0.640** / — |

### `W8`, `W16`, & `W24` (SMT Cap) Parity Check

- `W8` (`32K..2M` `mul`/`sqr`, `32K..1M` `mid`): **0.985–1.023×** (all 28 rows; identical plans to `f116513b`).
- `W16` (`32K..2M` `mul`/`sqr`, `32K..1M` `mid`, `65K..1M` `fp`): **0.961–1.032×** across all 43 rows (`fp_inv` `0.999–1.032×`, `fp_div` `0.993–1.024×`, `fp_sqrt` `0.999–1.019×`).
- `W24` (`16C + 8 SMT`, `32K..2M` `mul`/`sqr`, `32K..1M` `mid`, `65K..1M` `fp`): **0.933–1.027×** across 42 of 43 rows (`sqr 327K` `1.045×` within run noise; identical `width <= 16` plans to `f116513b`).

## Verification

- `python3 tools/check_layout.py --strict`: 0 violations.
- `python3 tools/abort_points.py --check`: clean (646 points in 123 files).
- `python3 tools/build.py check` across all four variants (`native`, `checked`, `asan`, `tsan`): all gates pass with 0 failures, including Dual-Flat (`mul`, `sqr`, full ring, middle, cached fallback, exact `PROT_NONE` frame quotes) and non-po2 `ntt48_query` / `mulmid_query` / `mul_cost_ns` tests (including `W9..15` fill-first guards and `>= 16` cap checks).
