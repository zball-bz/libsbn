# Dual-Rank-per-Prime Flat NTT48 & Non-Power-of-Two Thread Scaling (2026-11-23)

Host: Ryzen 9 9950X (16C/32T Zen 5, 2 CCDs of 8 cores / 32 MiB L3 each).
Baseline: `f116513b` (`refactor`).

## Summary of Changes

1. **Dual-rank-per-prime Flat NTT48 (`DualFlatTeamRun`, `flat_dual_prime`)**:
   - `src/core/ntt48/avx512/rows.hpp`: factored `colpass_fwd_range` and `colpass_fwdT_range` out of `colpass_fwd` and `colpass_fwdT` so column passes can be split across two cooperating ranks without duplicating template instances.
   - `src/core/ntt48/avx512/flat.hpp`: added `flat_decode_range`, `FlatPairSync` / `flat_pair_sync` (with `_mm_pause` + `team::yield()` backoff for oversubscribed teams), `flat_store_slice` (streaming threshold matched to `flat_store_plane` using `lbw` for linear/square and `g.Zw` for middle), and `flat_dual_prime<Kind, Scaled>` for `Kind = 0` (linear mul / full ring), `Kind = 1` (sqr), and `Kind = 2` (middle product `ARM_TMP`).
   - `src/core/ntt48/avx512/instance.hpp`: added `DualFlatTeamRun` / `dual_flat_team_rank`, activated when `fw >= 2 * PN && g.M2 > CR_BLK_MIN && !cached && !c.decoded && (g.full || g.lbv > g.M2 / 2)`. Adjacent rank pairs `(2q, 2q+1)` cooperate on prime `q` using their existing page-aligned per-worker spans (`A` and `Y`, claimed through `frame::take` for ASan poisoning safety and zero extra `work_bytes`), followed by the existing `team_barrier` and parallel `emit_fn`.

2. **Non-power-of-two thread scaling (`src/plan/ntt48.cpp`, `src/plan/mulmid.cpp`, `src/plan/mul.cpp`)**:
   - `src/plan/ntt48.cpp`: decoupled NTT48 execution width from the power-of-two rule classes `{2, 4, 8, 16, 32}` for physical counts `< 16`, while keeping `threads >= 16` capped at `16` (100% byte-identical plans to `f116513b` for all `threads` in `{1, 2, 4, 8, 16..}` — avoiding SMT regressions on 16C/32T).
     - Single-CCD non-po2 (`W3`, `W5..7`): match prime count to width on Flat (`np=6, w=3` up to `800K` for `W3`; `np=w` for `W5..7`) and scale Bailey to `threads` both inside and above `ntt48_team_rule_last_total`.
     - Dual-CCD non-po2 (`W9..15`): stay on 1-CCD `W8` below `total = 1048576` (past 1-CCD L3 spill, ensuring fill-first `8+k` ladders including `fp_div`/`fp_sqrt` never regress from cross-CCD traffic below 1M) and widen Bailey to `threads` from `total >= 1048576` upward. Direct callers requesting `width >= 2 * np` on Flat plans use `DualFlatTeamRun`.
   - `src/plan/mulmid.cpp`: enabled non-po2 widths for `ntt48_middle_bailey`, `ntt48_middle`, `ntt48_ring`, and `mulmid_query_method`, capping `mid_threads` at `16` for all `threads >= 16`.
     - Single-CCD non-po2 (`W3`, `W5..7`): single-round Flat (`np=6`/`np=w`) up to `an <= 400000`, Bailey above `400000`.
     - Dual-CCD non-po2 (`W9..15`): keep the table's Flat W8 / Bailey split and guard `ntt48_middle_bailey` at `W8` until `an >= 1048576`, widening to `rule_threads` from `an >= 1048576` (matching `ntt48.cpp`'s 1M threshold).
     - Stored-spectrum routing (`mulmid_route_spec` with `for_spectrum = true`) keeps the table's Flat/Bailey split without non-po2 Bailey promotion (and applies the same 1M guard on `W9..15` Bailey).
   - `src/plan/mul.cpp`: harmonic throughput interpolation in `mul_cost_ns` between adjacent measured anchor widths `{1, 2, 4, 8, 16}` for non-po2 `threads` in the NTT48 team range (capped at `16` for `threads >= 16`, and matching the `W8` route below `T = 1048576` for `W9..15`).

## Microarchitectural Notes: Dual-CCD Layouts & `e.stack` Frame Reuse

- Standalone Dual-Flat (`ntt48_query_middle(..., w=16, bailey=false)`) beats 1-CCD `Flat W8` by 1.07–1.84× and `Bailey W16` by 1.14–1.30× at `bn = 32K–327K`. However, on fill-first topologies (`8+k`), `Flat W8` already fits inside a single 8-core CCD's 32 MiB L3, so crossing CCDs below the 1M-limb L3-spill boundary regresses fill-first `fp_inv`/`fp_div`/`fp_sqrt` ladders (interleaving 1-CCD `W8` steps with dual-CCD steps on `e.stack`).
- Automatic routing therefore applies a unified `1048576`-limb threshold for `W9..15` across `ntt48_query`, `mulmid_query`, and `mul_cost_ns`, keeping plans identical to `f116513b` below 1M and widening cleanly to full physical thread count from 1M upward on both fill-first (`8+k`) and split (`5+5`/`6+6`) layouts. `DualFlatTeamRun` remains active for explicit `width >= 2 * np` Flat plans and future topologies with smaller CCDs.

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

### Dual-CCD Non-Power-of-Two (`W10`, `W12`, `W14` from 1M limbs upward; identical W8 plans below 1M)

| `n` (limbs) | `W10 8+2` `mul` / `sqr` / `mid` | `W10 5+5` `mul` / `sqr` / `mid` | `W12 8+4` `mul` / `sqr` / `mid` | `W12 6+6` `mul` / `sqr` / `mid` | `W14 8+6` `mul` / `sqr` / `mid` |
|---:|---:|---:|---:|---:|---:|
| 524288 | **0.839** / **0.902** / **0.759** | **0.686** / **0.741** / **0.668** | **0.692** / **0.756** / **0.633** | **0.617** / **0.658** / **0.614** | **0.595** / **0.748** / **0.586** |
| 1048576 | **0.779** / **0.851** / **0.759** | **0.901** / **0.892** / **0.860** | **0.670** / **0.717** / **0.640** | **0.761** / **0.794** / **0.750** | **0.571** / **0.637** / **0.585** |
| 2097152 | **0.750** / **0.777** / — | **0.853** / **0.867** / — | **0.651** / **0.688** / — | **0.777** / **0.772** / — | **0.598** / **0.640** / — |

### `fp_inv` / `fp_div` / `fp_sqrt` Across Fill-First (`8+2`, `8+4`, `8+6`, `8+7`) & Split (`6+6`)

Below `k = 1048576`, `W9..15` run identical `W8` plans to `f116513b` (ratios `0.95–1.02` across `470K..800K`); from `k = 1048576` upward, the top-level Bailey steps widen to all physical ranks:

| Layout | `k = 524288` `inv` / `div` / `sqrt` | `k = 720000` `inv` / `div` / `sqrt` | `k = 800000` `inv` / `div` / `sqrt` | `k = 1048576` `inv` / `div` / `sqrt` |
|---|---:|---:|---:|---:|
| `W10 8+2` | 1.008 / 0.994 / 0.980 | 1.026 / 0.957 / 1.006 | 1.009 / 1.009 / 0.997 | 0.991 / 0.962 / 0.960 |
| `W12 8+4` | 1.005 / 1.009 / 0.999 | 1.000 / 1.002 / 1.006 | 1.035 / 1.000 / 1.005 | **0.948** / **0.890** / **0.909** |
| `W14 8+6` | 1.003 / 1.003 / 0.991 | 1.026 / 0.957 / 0.996 | 1.005 / 1.009 / 1.003 | **0.946** / **0.879** / **0.911** |
| `W15 8+7` | 1.007 / 1.006 / 1.001 | 1.032 / 0.948 / 1.000 | 1.005 / 1.005 / 0.995 | **0.946** / **0.763** / **0.852** |
| `W12 6+6` | 1.011 / 1.009 / 1.007 | 0.999 / 1.010 / 1.006 | 1.004 / 0.998 / 1.007 | **0.895** / **0.808** / **0.800** |

### `W8`, `W16`, & `W24` (SMT Cap) Parity Check

- `W8` (`32K..2M` `mul`/`sqr`, `32K..1M` `mid`): **0.985–1.023×** (all 28 rows; identical plans to `f116513b`).
- `W16` (`32K..2M` `mul`/`sqr`, `32K..1M` `mid`, `65K..1M` `fp`): **0.961–1.032×** across all 43 rows (identical plans to `f116513b`).
- `W24` (`16C + 8 SMT`, `32K..2M` `mul`/`sqr`, `32K..1M` `mid`, `65K..1M` `fp`): **0.933–1.027×** across 42 of 43 rows (identical `width <= 16` plans to `f116513b`).

## Verification

- `python3 tools/check_layout.py --strict`: 0 violations.
- `python3 tools/abort_points.py --check`: clean (646 points in 123 files).
- `python3 tools/build.py check` across all four variants (`native`, `checked`, `asan`, `tsan`): all gates pass with 0 failures (`ntt48_gate` under TSan: 4.48 s of 5 s), including Dual-Flat (`mul`, `sqr`, full ring, middle, cached fallback, exact `PROT_NONE` frame quotes) and non-po2 `ntt48_query` / `mulmid_query` / `mul_cost_ns` tests (including unified 1M fill-first guards and `>= 16` cap checks).
