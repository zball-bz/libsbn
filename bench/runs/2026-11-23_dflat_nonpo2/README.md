# Dual-Rank-per-Prime Flat NTT48 & Non-Power-of-Two Thread Scaling (2026-11-23)

Host: Ryzen 9 9950X (16C/32T Zen 5, 2 CCDs of 8 cores / 32 MiB L3 each).
Baseline: `f116513b` (`refactor`).

## Summary of Changes

1. **Dual-rank-per-prime Flat NTT48 (`DualFlatTeamRun`, `flat_dual_prime`)**:
   - `src/core/ntt48/avx512/rows.hpp`: factored `colpass_fwd_range` and `colpass_fwdT_range` out of `colpass_fwd` and `colpass_fwdT` so column passes can be split across two cooperating ranks without duplicating template instances.
   - `src/core/ntt48/avx512/flat.hpp`: added `flat_decode_range`, `FlatPairSync` / `flat_pair_sync` (with `_mm_pause` + `team::yield()` backoff for oversubscribed teams), `flat_store_slice`, and `flat_dual_prime<Kind, Scaled>` for `Kind = 0` (linear mul / full ring), `Kind = 1` (sqr), and `Kind = 2` (middle product `ARM_TMP`).
   - `src/core/ntt48/avx512/instance.hpp`: added `DualFlatTeamRun` / `dual_flat_team_rank`, activated when `fw >= 2 * PN && g.M2 > CR_BLK_MIN && !cached && !c.decoded && (g.full || g.lbv > g.M2 / 2)`. Adjacent rank pairs `(2q, 2q+1)` share one CCD and cooperate on prime `q` using their existing page-aligned per-worker spans (`A` and `Y`, claimed through `frame::take` for ASan poisoning safety and zero extra `work_bytes`), followed by the existing `team_barrier` and parallel `emit_fn`.

2. **Non-power-of-two thread scaling (`src/plan/ntt48.cpp`, `src/plan/mulmid.cpp`, `src/plan/mul.cpp`)**:
   - `src/plan/ntt48.cpp`: decoupled NTT48 execution width from the power-of-two rule classes `{2, 4, 8, 16, 32}` while keeping SMT class `>= 32` capped at `16`.
     - Bailey scales across all physical `threads` (up to `ntt48_max_width`) both inside and above `ntt48_team_rule_last_total`.
     - Flat matches prime count to width on `W3` (`np=6, w=3` up to `800K`) and `W5..7` (`np=w`), uses Dual-Flat (`np = threads/2, w = 2*np`) on `W12..15` (`total >= 65536` for `mul`, `[65536, 325545]` for `sqr`), and promotes `W10..11` (`>= 262144`) and `W12..15` `sqr` (`>= 325546`) to Bailey.
   - `src/plan/mulmid.cpp`: enabled non-po2 widths for `ntt48_middle_bailey`, `ntt48_middle`, `ntt48_ring`, and `mulmid_query_method`.
     - `W3` / `W5..7`: single-round Flat (`np=6`/`np=w`) up to `an <= 400000`, Bailey above `400000` (avoiding `M2 >= 65536` L3 spill).
     - `W10..11`: Flat W8 up to `360420`, Bailey on all `threads` above `360420`.
     - `W12..15`: Dual-Flat (`np = threads/2, w = 2*np`) for `an in [65536, 220000]`, Bailey on all `threads` above `220000`.
     - Stored-spectrum routing (`mulmid_route_spec` with `for_spectrum = true`) keeps single-rank-per-prime Flat widths and never overrides Bailey, since stored-spectrum `ntt48_apply` transforms only one operand per prime.
   - `src/plan/mul.cpp`: harmonic throughput interpolation in `mul_cost_ns` between adjacent measured anchor widths `{1, 2, 4, 8, 16}` for non-po2 `threads` in the NTT48 team range (bit-identical for power-of-two widths).

## Key Microarchitectural Finding: Dual-CCD `e.stack` Frame Ping-Pong on `W16`

Standalone Dual-Flat `W16` (`ntt48_query_middle(..., w=16, bailey=false)`) beats 1-CCD `Flat W8` by 1.07–1.84× and `Bailey W16` by 1.14–1.30× at `bn = 32K–327K` (`M2 = 4096–32768`). However, when routed automatically inside `sbn4::mulmid` on `W16`, alternating 1-CCD `W8` operations (`inv_into`, `km_spec_top`) with dual-CCD `Dual-Flat W16` on the same `e.stack` bump allocator ping-ponged 8–32 MiB of cached dirty worker spans across Infinity Fabric (`2x mulmid(131075, 65536)`: `W8+W8 = 0.344 ms` vs `W8+W16 = 0.702 ms`), regressing `fp_div`/`fp_sqrt` at `65K–524K` by 1.10–1.38×. By contrast, `Bailey W16` uses non-temporal stores (`c.nts = true` for `width > 8`), avoiding CCD0 L3 pollution. Therefore `W16` automatic routing preserves its tuned 1-CCD `Flat W8` / NT-store `Bailey W16` split, while `DualFlatTeamRun` remains active for `W12..15` (where 8 cores already cross CCDs on 6+6 topologies) and for direct callers requesting `width >= 2 * np` on Flat plans.

## Interleaved ABBA Benchmark Results (`f116513b` vs HEAD)

Compiled with identical `-O2 -DNDEBUG` `native` flags; 2× interleaved A-B-B-A passes per configuration; each point is the median of 5–15 iterations.

### `W6` (6 cores, 1 CCD: CPUs `{12..15, 8, 9}`)

| `n` (limbs) | `mul` base / head (ratio) | `sqr` base / head (ratio) | `mid(2n,n)` base / head (ratio) |
|---:|---:|---:|---:|
| 32768 | 0.131 / 0.139 (1.063) | 0.094 / 0.099 (1.054) | 0.184 / 0.174 (**0.945**) |
| 65536 | 0.329 / 0.220 (**0.670**) | 0.249 / 0.166 (**0.666**) | 0.322 / 0.218 (**0.676**) |
| 98304 | 0.545 / 0.346 (**0.635**) | 0.400 / 0.256 (**0.641**) | 0.538 / 0.344 (**0.640**) |
| 131072 | 0.704 / 0.476 (**0.676**) | 0.536 / 0.347 (**0.648**) | 0.678 / 0.583 (**0.860**) |
| 196608 | 1.239 / 0.771 (**0.622**) | 0.894 / 0.559 (**0.625**) | 1.181 / 0.941 (**0.797**) |
| 262144 | 1.611 / 1.091 (**0.677**) | 1.167 / 0.764 (**0.655**) | 1.535 / 1.411 (**0.919**) |
| 524288 | 3.836 / 2.976 (**0.776**) | 2.787 / 2.013 (**0.722**) | 4.229 / 2.917 (**0.690**) |
| 1048576 | 8.159 / 6.295 (**0.772**) | 5.745 / 4.338 (**0.755**) | 8.145 / 6.024 (**0.740**) |
| 2097152 | 16.960 / 12.518 (**0.738**) | 11.857 / 8.744 (**0.737**) | — |

### `W12` (6+6 dual-CCD, Ryzen 9 9900X layout: CPUs `{12..15, 8, 9, 0..5}`)

| `n` (limbs) | `mul` base / head (ratio) | `sqr` base / head (ratio) | `mid(2n,n)` base / head (ratio) |
|---:|---:|---:|---:|
| 32768 | 0.133 / 0.121 (**0.905**) | 0.109 / 0.105 (**0.967**) | 0.109 / 0.101 (**0.927**) |
| 65536 | 0.243 / 0.215 (**0.882**) | 0.198 / 0.194 (**0.977**) | 0.210 / 0.177 (**0.843**) |
| 98304 | 0.390 / 0.322 (**0.827**) | 0.313 / 0.282 (**0.901**) | 0.343 / 0.274 (**0.798**) |
| 131072 | 0.468 / 0.413 (**0.882**) | 0.374 / 0.360 (**0.964**) | 0.416 / 0.423 (1.017) |
| 196608 | 0.792 / 0.743 (**0.938**) | 0.625 / 0.523 (**0.837**) | 0.754 / 0.632 (**0.839**) |
| 262144 | 1.020 / 0.895 (**0.878**) | 0.777 / 0.678 (**0.872**) | 1.063 / 0.834 (**0.784**) |
| 524288 | 2.648 / 1.631 (**0.616**) | 1.810 / 1.205 (**0.666**) | 2.631 / 1.618 (**0.615**) |
| 1048576 | 4.556 / 3.426 (**0.752**) | 3.199 / 2.548 (**0.796**) | 4.415 / 3.313 (**0.750**) |
| 2097152 | 9.010 / 6.817 (**0.757**) | 6.265 / 4.865 (**0.777**) | — |

`W12` `fp` at `1048576` limbs: `fp_inv` `12.009 -> 10.834 ms (0.902×)`, `fp_div` `14.415 -> 11.933 ms (0.828×)`, `fp_sqrt` `16.319 -> 12.565 ms (0.770×)`.

### `W10` (5+5 dual-CCD: CPUs `{12..15, 8, 0..4}`)

| `n` (limbs) | `mul` base / head (ratio) | `sqr` base / head (ratio) | `mid(2n,n)` base / head (ratio) |
|---:|---:|---:|---:|
| 65536 | 0.250 / 0.253 (1.011) | 0.208 / 0.210 (1.008) | 0.218 / 0.221 (1.014) |
| 131072 | 0.487 / 0.485 (0.996) | 0.399 / 0.357 (**0.896**) | 0.436 / 0.456 (1.046) |
| 196608 | 0.833 / 0.730 (**0.876**) | 0.671 / 0.540 (**0.804**) | 0.765 / 0.726 (**0.949**) |
| 262144 | 1.054 / 0.974 (**0.924**) | 0.826 / 0.682 (**0.825**) | 1.103 / 0.957 (**0.867**) |
| 524288 | 2.673 / 1.866 (**0.698**) | 1.798 / 1.355 (**0.753**) | 2.647 / 1.775 (**0.671**) |
| 1048576 | 4.369 / 3.965 (**0.907**) | 3.126 / 2.871 (**0.918**) | 4.279 / 3.805 (**0.889**) |
| 2097152 | 8.744 / 7.596 (**0.869**) | 6.249 / 5.689 (**0.910**) | — |

### `W8` & `W16` Parity Check (No Regressions)

- `W8` (`32K..2M` `mul`/`sqr`, `24K..1M` `mid`): **0.980–1.012×** across all 29 rows.
- `W16` (`32K..4M` `mul`/`sqr`, `24K..1M` `mid`, `65K..1M` `fp_inv`/`fp_div`/`fp_sqrt`): **0.959–1.024×** across all 49 rows (`fp_inv` `0.988–1.020×`, `fp_div` `1.000–1.008×`, `fp_sqrt` `0.998–1.009×`).

## Verification

- `python3 tools/check_layout.py --strict`: 0 violations.
- `python3 tools/abort_points.py --check`: clean (646 points in 123 files).
- `python3 tools/build.py check` across all four variants (`native`, `checked`, `asan`, `tsan`): all gates pass with 0 failures, including 12-rank and 16-rank oversubscribed Dual-Flat tests (`mul`, `sqr`, full ring, middle, exact `PROT_NONE` frame quotes) and non-po2 `ntt48_query` / `mulmid_query` / `mul_cost_ns` tests.
