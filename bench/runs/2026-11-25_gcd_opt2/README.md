# GCD / EXGCD / Jacobi Round-2 Optimization Run (2026-11-25, branch `gcd-opt`)

- **Host**: AMD Ryzen AI Max+ 395 (Zen 5, 16C/32T, 2 CCDs × 8C: CPUs `0..7` = CCD0, `8..15` = CCD1, `16..31` = SMT), 120 W PL (`ryzenadj` performance), Linux x86_64.
- **Compiler & flags**: `clang++ -O2 -g -Wall -Wextra -Werror -ffunction-sections -Wl,--gc-sections -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti`.
- **Compare targets**:
  - Original pre-optimization baseline: `main` `117373c2` (`bench_gcd_base`)
  - Round-1 baseline: `gcd-opt` `8398343d` (`bench_gcd_prev`, archived in `bench/runs/2026-11-25_gcd_opt/README.md`)
  - Round-2 final: `gcd-opt` `3f0b7d93` (`bench_gcd_final`)
- **Benchmark hygiene**: `bench_gcd_base`, `bench_gcd_prev`, and `bench_gcd_final` executed quietly back-to-back under dual `flock` (`/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock`, `/home/dev/bigint/libsbn_v3/build/benchmark.lock`), pinned via `team_prepare` to physical cores `0..w-1`.

## Landed Phases in Round 2

1. **Phase 1 (commit `c26b8dd9`) — Cache-Isolated Leaf Ring, Parallel `u52` Matrices, Fused W6 PQ16 Tail & Parallel `reduce` Copy**:
   - `src/plan/gcd_recursion.inc`: Cache-line-isolated `leaf_ring` (`alignas(64)` caller-owned `produced`, `tail`, `stop`, and `slots[64]`) eliminating false-sharing RFO traffic on `mul_1` pushes.
   - `src/plan/gcd_engine.inc`: Parallelized `mul()` (8-way `core::mul_u52`) and `adjust()` (4-way `core::mul_u52`) for `24..768`-limb medium matrices, added `fused_tail` (`nfull <= 2048 && cols == 1 && nf == 6`) capped at `min(dot_ranks(), 6u)` ranks to eliminate the second barrier in `dot_tasks_run`, and parallelized `reduce()` `exec_copy` on `(A, B)`.
   - `src/plan/gcd.cpp`, `src/plan/gcd_ext.inc`, `src/plan/gcd_jacobi.inc`: Thread-aware leaf threshold passed consistently via `gcd_default_leaf(n, threads)`.
   - Isolated Phase-1 A/B impact (`ab_p1_prev` → `ab_p1_curr`): **−7.2% to −8.4%** across `16K..4M` GCD/EXGCD/Jacobi on W8/W16 with **0 B/limb** extra frame memory.

2. **Phase 2.2 (commit `53774027`) — 2-Window Cyclic Middle-Product `apply` Inside `appr`**:
   - `src/plan/gcd_engine.inc`: Added `ring_corr` and `apply_two_win` inside `appr()` to compute only the exact slice needed by `appr()`'s second half over two half-size PQ16 cyclic middle-product windows, avoiding full-length `apply` whenever `q.ring` drops significantly (or fits `lv[k].apply` on NTT48 levels), with parallel 4-way `ring_corr` when `team_dot(q) && c >= 512`.
   - `src/plan/gcd_recursion.inc`: Raised `plan_memo::size` from `32` to `64` so `plan_once_gate` stays at 0 repeated sub-plans.
   - Isolated Phase-2.2 A/B impact (`ab_p2_prev` → `ab_p2_curr`): additional **−1.9% to −2.5%** on W8/W16 across `65K..4M` limbs.

3. **Phase 3 (commit `59cb9dca`) — Bailey NTT48 `MAC2` (`ARM_LIN` + `ARM_CYC`) & Fused CCD0 `apply_finish`**:
   - `src/core/ntt48/plan.hpp`, `src/core/ntt48/avx512/instance.hpp`, `src/plan/ntt48.{hpp,cpp}`: Implemented Bailey 2-pass `ntt48_forward_mac2` and `ntt48_mac_mat` (`ARM_LIN` linear batch + `ARM_CYC` ring batch) with `work_bytes` sizing that cuts peak NTT48 workspace on `>= 1M` limbs.
   - `src/plan/gcd_engine.inc`: Wired Bailey selection thresholds (`mac_plan_query` at `w <= 8 ? 900000 : 1300000`; `apply_mac_plan_query` at `w <= 8 ? 780000 : 1000000`; `gcd_ntt_dual_ccd_ring = 900000`) and fused `apply_finish` onto `<= 8` CCD0 ranks with single-region `chunk_corr` + carry propagation + parallel copy.
   - `tests/gate/dot_gate.cpp`: Extended checks covering Bailey `ntt48_forward_mac2` and `ntt48_mac_mat` across linear and cyclic ring modes.
   - Isolated Phase-3 A/B impact (`ab_p3v2_prev` → `ab_p3v2_curr`): `gcd 4M W8` `2082.85 → 2032.32 ms` (**−2.43%**, frame **549.7 → 403.6 MiB**, **−26.6%**), `gcd 4M W16` `2004.83 → 1992.31 ms` (frame **677.7 → 518.6 MiB**, **−23.5%**), `exgcd 1M W8` frame **234.6 → 182.0 MiB** (**−22.4%**), `exgcd 1M W16` frame **298.7 → 233.9 MiB** (**−21.7%**), zero regressions on `262K/1M W16`.

4. **Phase 4 (commit `3f0b7d93`) — Batched `B=12, K=13` Stripe-Parallel Leaf**:
   - `src/core/gcd/rows.hpp`, `src/core/gcd/avx512/rows.cpp`: Added `rows_reduce_stripe` returning `(ca_out, cb_out)` carry-outs for disjoint 8-limb-aligned stripes; kept `reduce_scalar_pass` and `reduce_vector32_body` `[[gnu::always_inline]]` so existing `rows_reduce` keeps zero out-of-line ZMM spills (`subq $0x48, %rsp`).
   - `src/plan/gcd.hpp`: Added `gcd_leaf_stripe = 320` (`threads >= 4 && n >= 640 -> 320`, `threads > 1 && n >= 384 -> 192`, else `96`).
   - `src/plan/gcd_recursion.inc`, `src/plan/gcd_engine.inc`: Added `update_signed_carry`, `stitch_signed_carry` (13-limb two's-complement carry accumulation, exact for `<= 12` `head_matrix<33>` steps), `leaf_stripe_batch` (`B=12, K=13`), `[[gnu::always_inline]] extract_head`, and `[[gnu::noinline]] with_stripe_leaf<Appr>` (`2 + P = 4` CCD0 ranks: Rank 0 computes up to 12 Lehmer heads on top `>= 32` limbs + stitches batch carries under exact guard check `(ahi[m_cur-4]+1) > 1 && (bhi[m_cur-4]+1) > 1`, Rank 1 composes `M` via `leaf_ring`, Ranks `2..3` execute disjoint low stripes). Guarded `divide()` with `ring ? exec{e.stack, team_view{}} : e` against nested team entry inside active leaves.
   - `tests/gate/gcd_leaf_gate.cpp`: Added `stripe_stitch_checks()` verifying exact `B^n` cancellation and bit-exact equivalence to serial `rows_reduce` across adversarial lengths/patterns (`391,956` total checks in `gcd_leaf_gate`).
   - Isolated Phase-4A A/B impact (`ab_p4a_prev` → `ab_p4a_curr`): **−3.45% to −5.85%** across all W8/W16 `16K..4M` GCD, `65K..1M` EXGCD, and `65K..1M` Jacobi workloads, with **0% W1 regression** and **0 B** extra frame memory.

## Evaluated & Rejected Hypotheses

- **Phase 2.1 — Branchless `q <= 7/15` `head_matrix<33>`**: Microbenchmarked in `bench_head_q7` across multiple branchless small-quotient paths (`142.24..194.29 ns/call`); baseline [src/core/gcd/head.hpp](file:///home/dev/bigint/libsbn_v4/src/core/gcd/head.hpp) measured `105.52 ns/call` and stayed untouched.
- **Phase 3 intermediate cross-CCD W16 `apply_finish` and lower Bailey thresholds (`gcd_ntt_dual_ccd_ring = 780000`, W16 Bailey `900000`)**: Regressed `262K/1M W16` due to cross-CCD copy overhead and Bailey setup cost; corrected before committing `59cb9dca`.
- **Phase 4B — Persistent CCD0 `subtree_pool` (`2048` / `4096`)**: Eliminated nested `team_run` regions across medium subtrees (`worker_stack_gate` `gcd` `team_regions`: `10,719 → 902`), but busy-spinning 7 idle cores during serial `step` / `subdiv` / `apply_two_win` prep burned package power within the 120 W PL and lost on every row vs `MONITORX/MWAITX` in `team_run` (e.g., `65K W8`: `21.935` vs `22.022`/`22.058 ms`; `262K W8`: `90.242` vs `90.510`/`90.712 ms`; `4M W16`: `1918.14` vs `1924.54`/`1923.31 ms`). Stripped cleanly before committing `3f0b7d93`.

## Head-to-Head A/B/C Results (`117373c2` vs `8398343d` vs `3f0b7d93`)

### Distinct-Input & Small/Medium GCD (W1)

| Case | Base (`117373c2`) | Round-1 (`8398343d`) | Final (`3f0b7d93`) | Round-2 Delta | Cumulative Delta | Frame |
|---|---:|---:|---:|---:|---:|---:|
| `gcd_distinct 32` | — | 4.792 µs | **4.836 µs** | +0.92% | — | — |
| `gcd_distinct 64` | — | 10.593 µs | **10.628 µs** | +0.33% | — | — |
| `gcd_distinct 96` | — | 17.098 µs | **17.128 µs** | +0.18% | — | — |
| `gcd_distinct 160` | — | 32.699 µs | **32.538 µs** | -0.49% | — | — |
| `gcd_distinct 256` | — | 58.327 µs | **58.357 µs** | +0.05% | — | — |
| `gcd 160 W1` | 0.0337 ms | 0.0290 ms | **0.0290 ms** | +0.00% | **-13.95%** (1.16×) | 20.4 B/limb |
| `gcd 256 W1` | 0.0634 ms | 0.0550 ms | **0.0550 ms** | +0.00% | **-13.25%** (1.15×) | 20.2 B/limb |
| `gcd 384 W1` | 0.1098 ms | 0.0971 ms | **0.0973 ms** | +0.21% | **-11.38%** (1.13×) | 36.6 B/limb |
| `gcd 512 W1` | 0.1652 ms | 0.1471 ms | **0.1475 ms** | +0.27% | **-10.71%** (1.12×) | 36.2 B/limb |
| `gcd 1,024 W1` | 0.3864 ms | 0.3455 ms | **0.3448 ms** | -0.20% | **-10.77%** (1.12×) | 109.0 B/limb |
| `gcd 4,096 W1` | 1.9533 ms | 1.7846 ms | **1.7802 ms** | -0.25% | **-8.86%** (1.10×) | 103.4 B/limb |

*(For repeated small inputs at `n = 32, 64, 96`, `bench_gcd_base` measures `0.0032 / 0.0074 / 0.0125 ms` due to TAGE branch memorization across 200× repetitions of 8 fixed pairs; on 4,096 distinct inputs, both `8398343d` and `3f0b7d93` sustain ~25% speedup over `117373c2`.)*

### Large GCD Scaling (W1 / W8 / W16)

| Case | Base (`117373c2`) | Round-1 (`8398343d`) | Final (`3f0b7d93`) | Round-2 Delta | Cumulative Delta | Frame (Base → R1 → Final) |
|---|---:|---:|---:|---:|---:|---|
| `gcd 16K W1` | 9.151 ms | 8.419 ms | **8.445 ms** | +0.30% | -7.72% (1.08×) | 1.6 → 1.6 → 1.6 MiB |
| `gcd 16K W8` | 6.949 ms | 6.036 ms | **5.190 ms** | **-14.01%** | **-25.31% (1.34×)** | 2.2 → 2.2 → 2.2 MiB |
| `gcd 16K W16` | 6.959 ms | 6.035 ms | **5.185 ms** | **-14.08%** | **-25.48% (1.34×)** | 2.2 → 2.2 → 2.2 MiB |
| `gcd 65K W1` | 43.517 ms | 40.616 ms | **40.775 ms** | +0.39% | -6.30% (1.07×) | 7.3 → 7.3 → 7.3 MiB |
| `gcd 65K W8` | 29.524 ms | 25.791 ms | **22.050 ms** | **-14.50%** | **-25.31% (1.34×)** | 10.3 → 10.3 → 10.3 MiB |
| `gcd 65K W16` | 29.579 ms | 25.876 ms | **22.104 ms** | **-14.58%** | **-25.27% (1.34×)** | 10.3 → 10.3 → 10.3 MiB |
| `gcd 262K W1` | 204.041 ms | 192.759 ms | **193.207 ms** | +0.23% | -5.31% (1.06×) | 26.7 → 26.7 → 26.7 MiB |
| `gcd 262K W8` | 121.964 ms | 107.314 ms | **90.661 ms** | **-15.52%** | **-25.67% (1.35×)** | 30.8 → 31.9 → 31.9 MiB |
| `gcd 262K W16` | 122.106 ms | 107.566 ms | **90.793 ms** | **-15.59%** | **-25.64% (1.34×)** | 30.8 → 31.9 → 31.9 MiB |
| `gcd 1M W1` | 1028.570 ms | 972.238 ms | **973.327 ms** | +0.11% | -5.37% (1.06×) | 90.1 → 90.1 → 90.1 MiB |
| `gcd 1M W8` | 545.210 ms | 484.352 ms | **415.299 ms** | **-14.26%** | **-23.83% (1.31×)** | 118.1 → 128.9 → **118.1 MiB** |
| `gcd 1M W16` | 545.248 ms | 484.688 ms | **416.158 ms** | **-14.14%** | **-23.68% (1.31×)** | 118.1 → 135.1 → 135.1 MiB |
| `gcd 2M W8` | — | 1050.112 ms | **906.549 ms** | **-13.67%** (1.16×) | — | — → 257.6 → **211.3 MiB** |
| `gcd 2M W16` | — | 1036.377 ms | **898.733 ms** | **-13.28%** (1.15×) | — | — → 321.7 → **270.0 MiB** |
| `gcd 4M W8` | 2564.949 ms | 2292.610 ms | **1963.912 ms** | **-14.34%** | **-23.43% (1.31×)** | 478.4 → 549.7 → **403.6 MiB** |
| `gcd 4M W16` | 2565.291 ms | 2214.606 ms | **1926.208 ms** | **-13.02%** | **-24.91% (1.33×)** | 478.4 → 677.7 → **518.6 MiB** |

### Extended GCD (`exgcd`) & Jacobi (`jacobi`)

| Case | Base (`117373c2`) | Round-1 (`8398343d`) | Final (`3f0b7d93`) | Round-2 Delta | Cumulative Delta | Frame (Base → R1 → Final) |
|---|---:|---:|---:|---:|---:|---|
| `exgcd 65K W1` | 47.865 ms | 44.494 ms | **44.486 ms** | -0.02% | -7.06% (1.08×) | 11.8 → 11.8 → 11.8 MiB |
| `exgcd 65K W8` | 30.129 ms | 26.193 ms | **22.212 ms** | **-15.20%** | **-26.28% (1.36×)** | 15.3 → 15.3 → 15.3 MiB |
| `exgcd 65K W16` | 30.260 ms | 26.229 ms | **22.207 ms** | **-15.33%** | **-26.61% (1.36×)** | 15.3 → 15.3 → 15.3 MiB |
| `exgcd 262K W1` | 238.234 ms | 219.094 ms | **220.003 ms** | +0.41% | -7.65% (1.08×) | 40.0 → 40.0 → 40.0 MiB |
| `exgcd 262K W8` | 128.808 ms | 113.052 ms | **96.295 ms** | **-14.82%** | **-25.24% (1.34×)** | 53.5 → 58.8 → 58.8 MiB |
| `exgcd 262K W16` | 128.962 ms | 113.202 ms | **96.621 ms** | **-14.65%** | **-25.08% (1.33×)** | 53.5 → 58.8 → 58.8 MiB |
| `exgcd 1M W1` | 1201.069 ms | 1103.385 ms | **1107.052 ms** | +0.33% | -7.83% (1.08×) | 157.6 → 157.6 → 157.6 MiB |
| `exgcd 1M W8` | 583.529 ms | 522.399 ms | **451.189 ms** | **-13.63%** | **-22.68% (1.29×)** | 213.6 → 234.6 → **182.0 MiB** |
| `exgcd 1M W16` | 576.062 ms | 520.410 ms | **450.932 ms** | **-13.35%** | **-21.72% (1.28×)** | 213.6 → 298.7 → **233.9 MiB** |
| `jacobi 1024 W1` | — | 0.3592 ms | **0.3600 ms** | +0.22% | — | — → 0.1 → 0.1 MiB |
| `jacobi 65K W1` | — | 41.404 ms | **41.460 ms** | +0.13% | — | — → 7.3 → 7.3 MiB |
| `jacobi 65K W8` | — | 26.376 ms | **22.531 ms** | **-14.58%** (1.17×) | — | — → 10.3 → 10.3 MiB |
| `jacobi 262K W1` | — | 195.175 ms | **195.300 ms** | +0.06% | — | — → 26.7 → 26.7 MiB |
| `jacobi 262K W8` | — | 109.274 ms | **92.272 ms** | **-15.56%** (1.18×) | — | — → 31.9 → 31.9 MiB |
| `jacobi 1M W1` | — | 981.484 ms | **981.546 ms** | +0.01% | — | — → 90.1 → 90.1 MiB |
| `jacobi 1M W8` | — | 490.001 ms | **420.969 ms** | **-14.09%** (1.16×) | — | — → 128.9 → **118.1 MiB** |

## Gate & Contract Verification (`3f0b7d93`)

- Static audits: `tools/check_layout.py --strict` (`0 violations in 0 files`), `tools/abort_points.py --check` (`688 points in 124 files`), `tools/implementations.py --check` (`OK`).
- `native`: `worker_stack_gate` (1,480), `stack_gate` (811), `gcd_leaf_gate` (391,956), `gcd_gate` (3,082), `gcdext_gate` (11,271), `jacobi_gate` (4,237), `dot_gate` (10,180), `ntt48_gate` (3,759) — **0 failures**.
- `checked`: `plan_once_gate` (42 fresh calls, 56 phases, 0 repeated sub-plans, 127 checks), `gcd_leaf_gate` (391,956), `gcd_gate` (3,082), `gcdext_gate` (11,271), `jacobi_gate` (4,237), `dot_gate` (10,180) — **0 failures**.
- `asan`: `gcd_leaf_gate` (391,956), `gcd_gate` (3,020), `gcdext_gate` (10,513), `jacobi_gate` (4,227), `dot_gate` (6,486) — **0 failures**.
- `tsan`: `gcd_leaf_gate` (211,500), `gcd_gate` (2,460), `gcdext_gate` (10,291), `jacobi_gate` (4,227), `dot_gate` (6,486) — **0 failures, 0 data races**.
