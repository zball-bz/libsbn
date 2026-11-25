# 2026-11-26 Division & Root Optimization (`div-opt`)

Branch: `div-opt` (based on `main` `5a8a51fd`)

## Summary of Changes

### Stage 3A: Floating-Point `inv` / `fdiv` / `fsqrt` & NTT48 Stored/Virtual-Zero Paths
- **Virtual high zeros (`actual_an`)**:
  - `SBN4_NTT48_DECLARE` in `src/core/ntt48/instances.hpp`, `execute` / `execute_lean` in `src/core/ntt48/avx512/instance.hpp`, `ntt48_execute` / `ntt48_apply` in `src/plan/ntt48.{hpp,cpp}`, `spectrum_apply` in `src/plan/spectrum.{hpp,cpp}`, and `mulmid_fresh` in `src/plan/mulmid.{hpp,cpp}` accept `actual_an`.
  - `xpose_rev_fn` (`src/core/ntt48/avx512/engine.hpp`) skips zero vectors via `memset` when `b_lo >= end8`; `flat_decode` / `flat_decode_all` (`src/core/ntt48/avx512/flat.hpp`) skip decoded positions when `offset >= lead + limbs`.
  - Eliminated temporary zero-padding copies in `inv_run` (`src/plan/fp_inv.cpp`), `km_spec_top` (`src/plan/fp_km.cpp`), and `div_run` (`src/plan/fp_km.cpp`).
- **Cached-spectrum `DualFlatTeamRun` & L2-aware `M2` threshold**:
  - Added `c.cached[0][q]` cooperative dual-rank cached-spectrum paths in `flat_dual_prime<0, Scaled>` (`g.full` and `!g.full`) and `flat_dual_prime<2, Scaled>` (`g.mrow_unnorm` and `!g.mrow_unnorm`) in `src/core/ntt48/avx512/flat.hpp`.
  - Enabled `DualFlatTeamRun` for cached inputs only when `g.M2` clears L2 ping-pong thresholds (`(!cached || g.M2 >= 32768)` for Flat middle, `(!cached || g.M2 >= 16384)` for Flat linear/ring in `src/core/ntt48/avx512/instance.hpp`).
- **Bailey middle `rows_stored = 1` & Flat `storable` rings**:
  - Enabled Bailey middle `rows_stored = 1` (`c.frontier[0] = cached != nullptr && !p.rows_stored`, `!p.rows_stored || !p.flat`, `inv_spec` in `src/plan/fp_inv.cpp`, `mulmid_route_ntt48` in `src/plan/fp_km.cpp`).
  - Enabled Flat rings in `storable` (`p.flat && !p.square`) and added `spectrum_from_ntt48_linear` / `mulmid_spec_route` (`ntt48_plan ntt{}`) reuse so queried `ntt48_plan` routes are wrapped without re-querying (`fp_inv.cpp`, `fp_km.cpp`, `mulmid.cpp`).
  - Shrunk `km_spec_limbs` for middle NTT48 from `3*h+3` to `h+2` (`fp_km.cpp`). (Exploratory `h x h` linear `km_spec` was reverted after showing +1.5..+5.8% regression vs `(2h+1) x h` middle NTT48.)

### Stage 3B: Integer `residue` / `sqrtrem` / `divrem` / `div` / `divexact`
- **Multi-use stored NTT48 rings in `residue` (`src/plan/residue.{hpp,cpp}`, `src/plan/div.cpp`)**:
  - Replaced `reserved[2]` with `uint8_t stored; uint8_t reserved;` in `residue_plan`.
  - Added `p.stored` NTT48 ring spectrum support (`residue_hold_bytes`, `residue_prepare_bytes`, `residue_prepare`, `residue_of`), enabled from `blocks_quote` (`div.cpp`) via `residue_plan_for(..., multi_use)` when `s0_extra > 0 || t >= 3 || (t == 2 && residue_want(p.want) == residue_want::remainder)`.
  - Fixed `residue_ring` (`src/plan/residue.cpp`) by removing `square ||` so multi-threaded `sqrtrem` PQ16 rings get team-splittable shapes, and passed `p.threads` from `residue_plan_for` (`src/plan/sqrt.cpp`).
  - Placed split-ring `Xl` in `X + c` (removing `limbs_bytes(p.low)` from `residue_step_bytes`).
- **Team parallelization & Bailey `estimate_plan`**:
  - Parallelized `fold_ring` (`exec_add_on`), `residue_of` subtractions (`exec_sub_on` / `exec_rsub_on`), `fold_bnm1_team` (`src/plan/residue.cpp`), and `settle_residue` (`exec_copy` + `exec_add_on` in `src/plan/div.cpp`).
  - Extended `estimate_plan` (`src/plan/div.cpp`) to NTT48 middle `(2s+5) x (s+3)` with Bailey `rows_stored = 1`, omitting `P` (`2s+6`) and applying directly into `Qe` via `actual_an = sj + 2`.
- **Stage 3C decision (`src/plan/bdiv.cpp`)**:
  - `divexact` (`halves` / `bdiv_q`) already ties/beats `div` on W8 (`2M/1M: 12.32 vs 12.87 ms`) and gains `-5.04%` (W8 `2M/1M`), `-6.92%` (W14 `2M/1M`), and `-8.35%` (W16 `8M/4M`) directly from Stage 3A `fdiv`/`inv` speedups; no `bdiv.cpp` modifications required.

## Verification

- **Full `native` gate suite** (`taskset -c 2-5 python3 -B tools/build.py check --variant native`):
  `98` gates exited 0 with `0 failures` (`check_layout: 0 violations in 0 files`, `archive build/native/libsbn4.a sha256 a153f8204ca19ffe`; note `hugetlb` region guard in `backstop_gate` did not run because huge pages are not reserved on this host).
- **Targeted 4-variant gate runs** (`native`, `checked`, `asan`, `tsan`):
  `div_gate`, `div_short_gate`, `sqrt_gate`, `ntt48_gate`, `ntt48_spectrum_gate`, `spectrum_gate`, `fold_gate`, `fp_div_gate`, `fp_div_large_gate`, `fp_inv_large_gate`, `fp_sqrt_forced_gate`, `fp_sqrt_large_gate`, `fp_team_gate`, `mulmid_team_gate`, `plan_once_gate` — all exited 0 with 0 failures.
- **8-CPU `ntt48_spectrum_gate`** (`taskset -c 8-15`):
  Passed with 0 failures under `checked` and `tsan` (`30 on a team of 8` under `tsan`; `1317 checks, 0 failures, 54 on a team of 8` during Stage 3A `checked` and `native`).
- **Abort points audit** (`docs/audit/abort-points.md`):
  Regenerated with `python3 -B tools/abort_points.py` (`698 points in 124 files`).

## Benchmarks (vs `main` `5a8a51fd` baseline)

### Stage 3A: `fpbench` (`4.55 GHz` pin, `MODES=hot`)

- **W1 (`--cpu 3`, c/l)**:
  - `fdiv`: `32K +0.51% (117.94 -> 118.54)`, `131K -1.94% (169.83 -> 166.54)`, `262K -2.92% (196.05 -> 190.34)`, `524K -3.38% (230.38 -> 222.58)`, `1M -4.06% (250.02 -> 239.88)`, `2M -3.61% (273.33 -> 263.46)`
  - `fsqrt`: `32K -1.04% (135.53 -> 134.11)`, `131K -1.75% (185.25 -> 182.01)`, `262K -2.83% (217.40 -> 211.26)`, `524K -2.69% (253.57 -> 246.75)`, `1M -2.29% (272.58 -> 266.32)`, `2M -1.72% (296.35 -> 291.26)`
  - `inv`: `32K +0.83% (87.96 -> 88.69)`, `131K -0.85% (125.46 -> 124.39)`, `262K -2.50% (147.09 -> 143.41)`, `524K -2.31% (171.17 -> 167.22)`, `1M -2.74% (189.09 -> 183.90)`, `2M -2.78% (208.23 -> 202.43)`

- **W8 (`--cpus 8-15`, us)**:
  - `fdiv`: `32K -1.09% (280.92 -> 277.85)`, `131K -9.00% (1035.88 -> 942.66)`, `262K -7.34% (2132.63 -> 1976.14)`, `524K -8.67% (6297.54 -> 5751.76)`, `1M -5.02% (13432.44 -> 12758.62)`, `2M -8.82% (29065.19 -> 26503.03)`, `4M +0.51% (53440.90 -> 53711.99)`
  - `fsqrt`: `32K +0.37% (335.35 -> 336.59)`, `131K -4.66% (1226.38 -> 1169.25)`, `262K -4.80% (2381.05 -> 2266.71)`, `524K -4.34% (6546.58 -> 6262.53)`, `1M -2.71% (14017.12 -> 13637.49)`, `2M -6.82% (31711.62 -> 29548.85)`, `4M -4.76% (65186.57 -> 62084.09)`
  - `inv`: `32K -3.41% (235.59 -> 227.55)`, `131K -7.34% (792.87 -> 734.71)`, `262K -6.80% (1567.21 -> 1460.70)`, `524K -3.99% (4470.09 -> 4291.78)`, `1M -4.20% (10033.77 -> 9612.62)`, `2M -4.31% (21268.63 -> 20351.65)`, `4M -2.26% (42797.80 -> 41829.22)`

- **W14 cross-CCD (`--cpus 1-7,9-15`, `131K..4M`)**:
  - `fdiv`: `-16.43%`, `-17.61%`, `-14.19%`, `-15.95%`, `-13.36%`, `-12.55%`
  - `fsqrt`: `-10.25%`, `-10.31%`, `-4.92%`, `-6.49%`, `-6.62%`, `-3.87%`
  - `inv`: `-14.29%`, `-14.28%`, `-14.13%`, `-11.23%`, `-12.91%`, `-14.98%`

- **Bailey `rows_stored = 0 -> 1` (1 fwd + 2 apply)**:
  - W4 (`--cpus 12-15`): `n=1048576 (np=9): 15.35 -> 14.86 ms (-3.2%)`, `n=2097152 (np=9): 32.05 -> 31.19 ms (-2.7%)`
  - W8 (`--cpus 8-15`): `n=2097152 (np=10): 22.18 -> 19.71 ms (-11.1%)`, `n=4194304 (np=8): 43.92 -> 40.58 ms (-7.6%)`

- **Large-`k` Bailey probe**:
  - W1 (`--cpu 3`, `16777216`): `inv 1060.23 -> 971.66 ms (-8.35%)`, `div 1340.47 -> 1251.44 ms (-6.64%)`, `sqrt 1403.14 -> 1356.92 ms (-3.29%)`
  - W16 (`taskset -c 0-15`):
    - `8M`: `inv 60.09 -> 50.77 ms (-15.5%)`, `div 74.51 -> 64.72 ms (-13.1%)`, `sqrt 80.87 -> 76.67 ms (-5.2%)`
    - `16M`: `inv 119.23 -> 109.57 ms (-8.1%)`, `div 147.41 -> 128.16 ms (-13.1%)`, `sqrt 161.19 -> 153.82 ms (-4.6%)`
    - `26M`: `inv 187.65 -> 150.37 ms (-19.9%)`, `div 226.23 -> 191.60 ms (-15.3%)`, `sqrt 250.18 -> 233.99 ms (-6.5%)`

### Stage 3B: `divrem / div / divexact / sqrtrem`

- **W1 (`--cpu 3`)**:
  - `divrem`: `512K/256K -6.60% (16.323 -> 15.247 ms)`, `768K/256K -8.90% (26.715 -> 24.339 ms)`, `1M/256K -11.90% (37.531 -> 33.066 ms)`, `1.5M/1M -4.08% (42.961 -> 41.208 ms)`, `2M/1M -9.55% (81.981 -> 74.149 ms)`, `3M/1M -13.90% (130.504 -> 112.362 ms)`
  - `div`: `768K/256K -8.05%`, `1M/256K -11.07%`, `3M/1M -12.56%`
  - `divexact`: `768K/256K -9.22%`, `1M/256K -10.76%`, `2M/1M -1.53%`, `3M/1M -12.10%`
  - `sqrtrem`: `16K: 0.263 -> 0.269 ms`, `64K -0.59%`, `262K -1.48%`, `524K -2.01%`, `1M -0.36%`, `2M -2.42%`

- **W8 (`--cpus 8-15`)**:
  - `sqrtrem`: `16K -19.24% (0.1819 -> 0.1469 ms)`, `32K -26.13% (0.3230 -> 0.2386 ms)`, `64K -3.98%`, `128K -5.89%`, `256K -6.43%`, `512K -8.97%`, `1M -4.73%`, `2M -5.30%`, `4M -6.53% (44.4228 -> 41.5208 ms)`
  - `divrem` (`96K/64K..4M/1M`): `-6.17%` to `-18.18%` (`256K/64K`), `4M/1M: -17.45% (45.6474 -> 37.6840 ms)`
  - `div`: `-6.59%` to `-18.82%` (`2M/1M: +0.25%`)
  - `divexact`: `-1.53%` to `-19.17%` (`3M/1M: -11.10%`, `4M/1M: -14.63%`, `halves 2M/1M: -5.04%`)

- **W14 cross-CCD (`--cpus 1-7,9-15`)**:
  - `divrem`: `-8.37%` (`96K/64K`) to `-22.62%` (`1M/256K: 11.9020 -> 9.2099 ms`), `4M/1M: -20.25% (40.5901 -> 32.3690 ms)`
  - `div`: `-12.62%` to `-18.52%`
  - `divexact`: `-2.25%` (`128K/64K`), `halves 2M/1M: -6.92%`, others `-13.16%` to `-19.33%`
  - `sqrtrem`: `16K..2M -1.87% .. -10.68%`, `4M: 34.9847 -> 34.9961 ms (+0.03%)`

- **W16 (`taskset -c 0-15`)**:
  - `divrem`: `2M/1M -11.07%`, `3M/1M -15.82%`, `4M/1M -19.01% (38.3088 -> 31.0254 ms)`, `8M/4M -15.97%`, `12M/4M -17.92% (139.9663 -> 114.8896 ms)`
  - `div`: `3M/1M -14.28%`, `12M/4M -14.27%`
  - `divexact`: `3M/1M -14.81%`, `8M/4M (halves) -8.35%`, `12M/4M -19.26% (111.8823 -> 90.3345 ms)`
  - `sqrtrem`: `4M -7.96% (35.5462 -> 32.7156 ms)`, `8M -4.15% (72.2935 -> 69.2952 ms)`
