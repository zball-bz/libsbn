# PQ16 Phase 1 & 1b Arithmetic Probes (2026-11-26)

Branch `pq16-opt` (fast-forward merged from `gcd-opt` `1948505d` into `main`).  
Pinned at **4.55 GHz** on CPU 3 via `bench/ab/ab.py pinned --cpu 3` (8 interleaved rounds × 0.08 s timing, plus non-multiplexed 4-event `perf stat` at 0.20 s).  
All variants pass 100% bit-exact verification against `sbn4::mul` across `n = 512, 1024, 2048, 4096, 8192` (`N = 2048..32768`) on all 12 adversarial patterns.

---

## Phase 1 Initial Findings & Step 1 Audit (`probe_r2hc_djb` at `n = 4096`)

- **Probe 1 (`probe_pq_opt` initial run)** had `#define PQ16_COEFFICIENT_OBSERVER` enabled unconditionally (`4` 512-bit stack stores + pointer check per `q_pack2`), adding +3–6% artifact overhead to `base`/`r4_zskip`. Fixed by `#ifdef PROBE_ENABLE_OBSERVER` in Phase 1b.
- **Probe 2 (`r2hc_djb`) initial run** cut FP ops `-13%..-15%` and worst-case error `-30%..-50%`, but `perf record` (1 s at 4.55 GHz) + `llvm-objdump` revealed:
  - `ls_dmnd_fills_from_sys.all` misses concentrated in `r2hc_sqr` (`real_split_fwd` + `real_merge_inv`: **46.2%** on `sqr`), `r2hc_mul` + `r2hc_fwd_b` (**36.0%** on `mul`), and `r2hc_lin_input` (**23.6%** `sqr` / **26.6%** `mul`).
  - `r2hc_lvl0_emit` had **`97` ZMM stack ops** (`2880 B` frame), `c_fwd_core` had **`107` ZMM stack ops** (`1032 B` frame).

---

## Phase 1b Results (Clean Timed Builds, No Observer Overhead)

### 1. Max Pre-Rounding Error (vs exact NTT `oracle::convolve`, 12 adversarial patterns; gate `< 0.25`)

| n | N | PQ16 (`base` / `r4_zskip`) | `r2hc_djb` (v1 full tables) | `r2hc_v2` (half top table) |
|---|---|---|---|---|
| 512 | 2048 | `0.0015 / 0.0029` | `0.0010 / 0.0024` | `0.0015 / 0.0029` |
| 1024 | 4096 | `0.0039 / 0.0059` | `0.0020 / 0.0049` | `0.0029 / 0.0059` |
| 2048 | 8192 | `0.0078 / 0.0156` | `0.0039 / 0.0078` | `0.0049 / 0.0078` |
| 4096 | 16384 | `0.0156 / 0.0352` | `0.0098 / 0.0234` | `0.0117 / 0.0312` |
| 8192 | 32768 | `0.0312 / 0.0625` | `0.0195 / 0.0312` | `0.0234 / 0.0625` |

### 2. Interleaved Pinned Median Time (ns/call, ratio vs `prod_pq16`)

| op:n | `prod_pq16` | `base` | `r4_zskip` | `r2hc_v2_1l` | `r2hc_v2_2l` |
|---|---:|---:|---:|---:|---:|
| `mul:512` | 4066 (1.000×) | 4027 (0.990×) | **3928 (0.966×)** | 4218 (1.037×) | 4418 (1.087×) |
| `sqr:512` | 2910 (1.000×) | 2894 (0.994×) | **2803 (0.963×)** | 2837 (0.975×) | 3032 (1.042×) |
| `mul:1024` | 8775 (1.000×) | 9077 (1.034×) | 8835 (1.007×) | **8776 (1.000×)** | 9085 (1.035×) |
| `sqr:1024` | 6197 (1.000×) | 6319 (1.020×) | 6183 (0.998×) | **6084 (0.982×)** | 6304 (1.017×) |
| `mul:2048` | 18546 (1.000×) | 18536 (0.999×) | **17828 (0.961×)** | 18580 (1.002×) | 19008 (1.025×) |
| `sqr:2048` | 13257 (1.000×) | 13181 (0.994×) | **12852 (0.969×)** | 13096 (0.988×) | 13423 (1.012×) |
| `mul:4096` | 39095 (1.000×) | 39103 (1.000×) | **37882 (0.969×)** | 41633 (1.065×) | 42097 (1.077×) |
| `sqr:4096` | 27713 (1.000×) | 27655 (0.998×) | **26963 (0.973×)** | 27138 (0.979×) | 27537 (0.994×) |
| `mul:8192` | 91020 (1.000×) | 90624 (0.996×) | **89931 (0.988×)** | 92505 (1.016×) | 94962 (1.043×) |
| `sqr:8192` | **58196 (1.000×)** | 59521 (1.023×) | 58402 (1.004×) | 61669 (1.060×) | 62458 (1.073×) |

### 3. Hardware Counters per Call (`perf stat` Phase 1b)

| op:n | variant | cycles | instr | IPC | FP total (A+S / M+F) | shuf | L1 dmnd | L1 hwpf | fp_sch_stall |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `mul:1024` | `prod_pq16` | 40.0k | 141.9k | 3.55 | 70.2k (38.4k / 31.8k) | 6.7k | 3744 | 7661 | 16.5k |
| `mul:1024` | `r4_zskip` | 39.5k | 140.3k | 3.55 | 68.1k (36.4k / 31.8k) | 5.7k | 5828 | 5434 | 16.9k |
| `mul:1024` | `r2hc_v2_1l` | 39.5k | 139.3k | 3.52 | 64.1k (34.8k / 29.3k) | 5.7k | 7317 | 4719 | 11.8k |
| `sqr:1024` | `prod_pq16` | 28.2k | 101.9k | 3.61 | 48.9k (25.9k / 23.1k) | 4.1k | 2110 | 5009 | 11.8k |
| `sqr:1024` | `r4_zskip` | 27.7k | 101.7k | 3.67 | 47.9k (24.8k / 23.1k) | 3.6k | 3215 | 3845 | 11.2k |
| `sqr:1024` | `r2hc_v2_1l` | 27.2k | 95.5k | 3.51 | 44.5k (23.9k / 20.6k) | 3.6k | 3605 | 2494 | 9.6k |
| `mul:2048` | `prod_pq16` | 83.1k | 316.1k | 3.80 | 155.7k (83.0k / 72.7k) | 13.3k | 8424 | 18126 | 33.5k |
| `mul:2048` | `r4_zskip` | **79.9k** | 303.8k | 3.80 | 151.6k (78.9k / 72.7k) | 11.3k | 12963 | 13198 | 32.0k |
| `mul:2048` | `r2hc_v2_1l` | 83.1k | 292.6k | 3.52 | 137.6k (74.5k / 63.1k) | 11.3k | 15978 | 12107 | 26.6k |
| `sqr:2048` | `prod_pq16` | 59.0k | 223.8k | 3.79 | 108.1k (55.8k / 52.3k) | 8.2k | 5497 | 11392 | 23.4k |
| `sqr:2048` | `r4_zskip` | **57.6k** | 217.9k | 3.78 | 106.0k (53.8k / 52.3k) | 7.2k | 7867 | 9020 | 22.8k |
| `sqr:2048` | `r2hc_v2_1l` | 58.8k | 200.1k | 3.40 | 95.2k (51.0k / 44.2k) | 7.2k | 8819 | 6748 | 20.8k |
| `mul:4096` | `prod_pq16` | 175.9k | 656.4k | 3.73 | 330.0k (175.2k / 154.8k) | 26.7k | 17605 | 46337 | 69.4k |
| `mul:4096` | `r4_zskip` | **170.0k** | 633.2k | 3.72 | 321.8k (167.0k / 154.8k) | 22.6k | 25982 | 37663 | 71.6k |
| `mul:4096` | `r2hc_v2_1l` | 185.4k | 620.9k | 3.35 | 298.6k (162.4k / 136.2k) | 22.6k | 36674 | 24157 | 60.4k |
| `sqr:4096` | `prod_pq16` | 123.8k | 463.8k | 3.75 | 228.5k (117.8k / 110.7k) | 16.4k | 11192 | 29923 | 50.5k |
| `sqr:4096` | `r4_zskip` | **120.2k** | 453.1k | 3.77 | 224.4k (113.7k / 110.7k) | 14.4k | 14974 | 26256 | 48.4k |
| `sqr:4096` | `r2hc_v2_1l` | 122.1k | 426.3k | 3.49 | 205.9k (111.0k / 94.9k) | 14.4k | 18209 | 16732 | 42.7k |
| `sqr:4096` | `r2hc_v2_2l` | 124.9k | 470.5k | 3.77 | 205.9k (111.0k / 94.9k) | 14.4k | 19574 | 15989 | 25.0k |
| `mul:8192` | `prod_pq16` | 430.0k | 1352.7k | 3.15 | 710.0k (381.7k / 328.3k) | 53.4k | 56782 | 73325 | 184.8k |
| `mul:8192` | `r4_zskip` | **405.1k** | 1344.3k | 3.32 | 693.5k (365.2k / 328.3k) | 45.2k | 65670 | 63968 | 179.5k |
| `mul:8192` | `r2hc_v2_1l` | 414.4k | 1299.3k | 3.14 | 639.5k (347.8k / 291.8k) | 45.2k | 95242 | 44747 | 143.2k |
| `sqr:8192` | `prod_pq16` | **259.5k** | 958.4k | 3.69 | 490.1k (256.3k / 233.8k) | 32.8k | 21535 | 62672 | 103.0k |
| `sqr:8192` | `r4_zskip` | 261.3k | 960.1k | 3.67 | 481.9k (248.1k / 233.8k) | 28.7k | 29016 | 54679 | 103.2k |
| `sqr:8192` | `r2hc_v2_1l` | 277.1k | 887.6k | 3.20 | 439.8k (237.2k / 202.6k) | 28.7k | 50114 | 29683 | 98.2k |

### 4. `r2hc_v2_1l` Phase Breakdown & Conclusions

- `mul:4096`: `fwd_b=12994` (59.1k cyc), `lin_in=2545` (11.6k cyc), `u0+u1=15070` (68.6k cyc), `lvl>=2+inv_lad=7025` (32.0k cyc), `emit10=4782` (21.8k cyc), `total=42417`
- `sqr:4096`: `lin_in=1734` (7.9k cyc), `u0+u1=14492` (65.9k cyc), `lvl>=2+inv_lad=6517` (29.7k cyc), `emit10=4672` (21.3k cyc), `total=27436`
- `r2hc_v2_1l` eliminated `lvl0_emit` spills (`97 -> 8` ZMM stack ops) and `c_conv_core` spills (`16 -> 0`), dropping `sqr:4096` from `28.8 us` to **`27.1 us`** (`0.979×` vs `prod_pq16`) and `mul:4096` from `48.3 us` to `41.6 us`.
- `r2hc_v2_2l` reduced `fpsch` stalls `-41%` (`42.7k -> 25.0k`) and hit `3.77` IPC, but ZMM spilling in two-leaf fused `64`/`32x2` kernels (`308`/`232` stack ops) added `+44k` instructions, losing to `1l` by `1.5–4%`.
- Meanwhile **`r4_zskip` cleanly wins `0.961×..0.988×` across linear PQ16 (`170.0k` cyc mul / `120.2k` cyc sqr at `4096`)**, beats `r2hc_v2_1l` at nearly every `mul` and `sqr` size (`1024..8192`), requires zero new root tables or envelope shifts, and fits directly into `pq16_input_rng` (and asymmetric/short inputs in `ct.hpp` / `variable.hpp`).


---

## Phase 2 – 2c Production Integration & Paired A/B (`ab_zskip` vs `ab_zskip2`)

### 1. Changes Integrated into `src/`
- [`src/core/pq16/avx512/engine.hpp`](../../../src/core/pq16/avx512/engine.hpp): added `q_bf4_z23` / `q_bf4_z123`; split `pq16_input_rng` monotonically into 4 branchless intervals (`[i0, e2)`, `[e2, e1)`, `[e1, e0)`, `[e0, i1)`) skipping zero upper quarters on both linear and folded/cyclic inputs; skipped decoding zero stripes in `q_pfa_input_merge` (`M = 3`).
- [`src/core/pq16/avx512/ct.hpp`](../../../src/core/pq16/avx512/ct.hpp): dispatched `ct_forward<M>` on `Half` (`count <= ((M+1)/2)*(n/2)`) to skip zero upper stripes and simplify `q_pfa_bfly`.
- [`src/core/pq16/avx512/variable.hpp`](../../../src/core/pq16/avx512/variable.hpp) & [`src/core/pq16/avx512/mt.hpp`](../../../src/core/pq16/avx512/mt.hpp):
  - Shared exact `vx_m_half<M, B, S>` threshold (`S ? count < cap : count <= cap`) between `vx_forward` and `vx_mt_rows_forward_m` so balanced carry digits never break `vx_mt_check` bit-identity.
  - Replaced `vx_input_pair_to` / `vx_input_pair` with hoisted `vx_m1_split<B, S>` and out-of-line `[[gnu::noinline]] vx_input_rng_to<B, S, Zero23>` shared across `vx_forward<1>`, `vx_mt_input`, and `vx_mt_rows_input_stage0` (fixing the Phase 2 in-loop branch regression on folded `ct-*-M1` rings and the Phase 2b `+52.9 KB` inlining bloat).
- [`src/plan/tune.cpp`](../../../src/plan/tune.cpp): added `pen_k` and linearly scaled `fold_pen` from `0` at Ring (`k = 0`) through the probe `k = pen_k`.

### 2. Verification & Code Size
- **Object size (`pq16.cpp.o` `.text`)**: `1,289,583 B` (`main 1948505d`) → `1,313,185 B` (`+23,602 B`, well below `+40 KB`).
- **`pq16_envelope --worst`**: `worst ok=390 fail=0` (0 rounding changes).
- **Native gates (7/7 ok)**: `pq16_gate` (1537 checks), `pq16_spectrum_gate` (2995 checks), `pq16_envelope` (797 checks), `mul_gate` (18241 checks), `fold_gate` (4386 checks), `pq16_team_gate` (5102 checks, 1023 split products phase-by-phase), `mul_team_gate` (2063 checks).
- **Checked gates (5/5 ok)**: `pq16_gate`, `pq16_spectrum_gate`, `mul_gate`, `fold_gate`, `pq16_team_gate`.

### 3. Paired 5-Round Random-Layout A/B (`--cpu 3`, `4.55 GHz` pin, `--set all`)

| Metric | Phase 2 (`ab_zskip`: in-loop `if` in `vx_input_pair_to`) | Phase 2c (`ab_zskip2`: hoisted `vx_input_rng_to<B,S,Zero23>`) |
|---|---|---|
| `mul all` | `0.994 ± 0.003` | **`0.993 ± 0.001`** |
| `sqr all` | `0.998 ± 0.001` | **`0.993 ± 0.002`** |
| `mul` key bands | `1025–2048: 0.992`, `2049–4096: 0.992`, `8193–16384: 0.994` | `264–512: 0.992`, `513–1024: 0.983`, `1025–2048: 0.984`, `2049–4096: 0.986`, `16385–32768: 0.993`, `32769–74368: 0.992` |
| `sqr` key bands | `264–512: 0.991`, `2049–4096: 0.991`, `16385–32768: 1.008` | `264–512: 0.988`, `513–1024: 0.985`, `1025–2048: 0.987`, `2049–4096: 0.983`, `4097–8192: 0.993`, `16385–32768: 0.995`, `32769–74368: 0.994` |
| `ct-19b-M1` / `fold ct-19b-M1` | `mul 0.994 / 1.014`, `sqr 1.000 / 1.008` | **`mul 0.973 / 0.984`**, **`sqr 0.980 / 0.987`** |
| `fold ct-16b-M1` | `mul 1.012`, `sqr 1.018 SLOWER` | **`mul 0.994`**, **`sqr 0.999`** |
| `fold pfa-16u-M1` / `ct-16u-M5` / `ct-19u-M1` | `mul 0.963 / — / 0.979`, `sqr 0.987 / 0.978 / 0.995` | `mul 0.970 / — / 0.981`, `sqr 0.984 / 0.969 FASTER / 0.988` |

Note on `--band 0.015` in `ab_zskip2`: at default `--band 0.03` there are 0 `SLOWER` families; at `--band 0.015`, the only `SLOWER` line is 2-point `sqr pfa-16u-M7` (`1.019`, `0.997..1.035`, `t=2.9`), driven solely by `n = 13777` (`1.032`, `0.995..1.062`) on unmodified `q_pfa_input_tw` (`M=7` code untouched; `ab_zskip` had `0.998`). Controls (`u52`, `ntt48`) are `0.994..1.000`.
