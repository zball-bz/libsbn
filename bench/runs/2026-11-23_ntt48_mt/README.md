# Phase 3 — Large-Size NTT48 Multithreaded Scaling Optimization (`2026-11-23`)

- **Base commit**: `4a43250c`
- **Hardware**: AMD Strix Halo (Zen 5, 2 CCDs, 8 physical cores / CCD, 1 MiB L2 / core, 32 MiB L3 / CCD), CPUs pinned `{12..15, 8..11, 0..7}` (W1..W8 on CCD 1, W16 across both CCDs), 2 MiB THP (`MADV_HUGEPAGE`).
- **Methodology**: Interleaved ABBA (`base -> head -> head -> base`, median of 3–7 timed calls after warm-up, mean of the two medians per side), verified with 64-bit FNV hashes on every output (100% bit-identical across all cases).

## 1. Roofline & Diagnosis

Raw memory bandwidth on this machine (same CPU pin order):

| Metric | W4 (1 CCD) | W8 (1 CCD) | W16 (2 CCDs) |
|---|---:|---:|---:|
| Seq NT write | ~56 GB/s | 56.9 GB/s | 118.6 GB/s |
| Seq read | ~58 GB/s | 58.5 GB/s | 117.0 GB/s |
| Seq copy | 76.2 GB/s | 75.4 GB/s | 148.2 GB/s |
| Strided 96 KiB NT write | — | 56.7 GB/s | 113.2 GB/s |

Because 4 cores already saturate a single CCD's GMI3 link (~76 GB/s copy), W4->W8 scales ~1.55–1.65x while W8->W16 doubles GMI3 bandwidth and scales ~1.80–1.88x. At 4M–16M limbs, `mul` already operates near ~61–65% of raw `memcpy` speed-of-light including all 8–9 prime FFTs, CRT, and carry propagation.

Sub-phase profiling identified three real bottlenecks:
1. **`xpose_fn` + 16-row `stream_rows` staging (`5–7%` of `mul` time)**: `stream_rows` allocated 16-row transpose buffers (`1.4–5.6 MiB/core`, spilling L2/L3) and ran `xpose_fn` via 3 passes (`a -> run -> obuf -> x.xp`) with runtime `memcpy` loops.
2. **Bailey `mulmid` (`ARM_TMP`)**: used blocked product planes (`c.prm = 0`, strided gathers at `bstride = 50–200 KiB`), `fgate = 4` (capping active gatherers per CCX), `fu.W = 4 * width` (4x seed rows and 4x `fuse_join_mid`), and per-row strided DRAM gathers on the reversed long side (`rows_fn<8, 1>`).
3. **Huge-size (`64M+` limbs) `codec_mode` cliff**: `query` and `query_middle` dropped `p.codec_mode` from `3` (prepared wide decode) to `1` above `g.M2 > 2048`, triggering a ~43% `rows` slowdown at `M2 = 4096` (`64M` limbs).

## 2. Changes

1. **Direct 1-pass AVX-512 transpose + inline 4-row L2-resident sub-strips (`engine.hpp`, `instance.hpp`)**:
   - `xpose_fwd_direct` / `copy_xs` eliminates `run` and `obuf` staging copies on limb-aligned trunks (`(T & 7) == 0 && xs == T`, covering all `np >= 5` large plans), with 4-column `_MM_HINT_T1` lookahead prefetch.
   - `stream_rows` and `stream_rows_mid` shrink `x.xp` 4x to `stream_inner_rows = 4` (updating `worker_bytes`, saving 6–48 MiB of `work_bytes` on W8/W16) and refresh `xp` inline inside `rows_fn` so `dec_init`, `LineAsm`, and `_mm_sfence()` execute once per claimed strip/call instead of once per 4 rows.
2. **Bailey `mulmid` row-major product planes + rolling prefetch + lag-2 tile sync + reversed 1-pass transpose (`engine.hpp`, `fuse.hpp`, `instance.hpp`)**:
   - Enabled `row_major = p.fused` (`c.prm = p.fused`) and lag-2 spare plane recycling (`MiddleTeamRun::done[PN]` on team, `prime_batch` loop on W1), matching linear `mul`/`sqr`.
   - Added `read_run_mid` + 1-prime-ahead rolling prefetch (`CR_ROLL_PF` into `forward_prefixT`) in `irowemit_mid_w`, and reduced `fu.W` from `width * 4` to `width`.
   - Added `xpose_rev_fn` / `stream_rows_mid` for the reversed long side (`c.a * B^c.lead`, `T % 8 == 0`) with 4-row contiguous runs per column.
3. **Raised `codec_mode = 3` cutoff (`instance.hpp`)**:
   - Raised `g.M2 <= 2048` to `g.M2 <= 8192` in `query` and `query_middle`, matching `p.fused`'s `g.M2 <= 8192` envelope.

## 3. Interleaved ABBA Results (`4a43250c` vs HEAD)

### Linear `mul` & `sqr` (`ntt48_query`, bit-identical hashes)

| Op | Limbs | W | Base (ms) | Head (ms) | Ratio | Work (MB) |
|---|---:|---:|---:|---:|---:|---:|
| mul | 1M | 4 | 8.035 | 7.932 | 0.987 | 83 -> 81 |
| mul | 1M | 8 | 5.226 | 5.168 | 0.989 | 83 -> 80 |
| mul | 1M | 16 | 2.851 | 2.812 | 0.986 | 90 -> 84 |
| sqr | 1M | 16 | 1.933 | 1.906 | 0.986 | 56 -> 50 |
| mul | 2M | 8 | 10.928 | 10.772 | 0.986 | 161 -> 158 |
| mul | 2M | 16 | 5.842 | 5.796 | 0.992 | 168 -> 161 |
| sqr | 2M | 8 | 7.217 | 7.112 | 0.985 | 91 -> 88 |
| sqr | 2M | 16 | 3.992 | 3.945 | 0.988 | 98 -> 92 |
| mul | 4M | 8 | 22.691 | 22.499 | 0.992 | 321 -> 315 |
| mul | 4M | 16 | 12.018 | 11.841 | 0.985 | 334 -> 322 |
| sqr | 4M | 8 | 15.364 | 15.016 | 0.977 | 183 -> 177 |
| sqr | 4M | 16 | 8.224 | 8.072 | 0.982 | 195 -> 183 |
| mul | 8M | 8 | 45.870 | 45.334 | 0.988 | 629 -> 623 |
| mul | 8M | 16 | 24.371 | 24.005 | 0.985 | 656 -> 644 |
| sqr | 8M | 8 | 31.735 | 31.274 | 0.985 | 352 -> 346 |
| sqr | 8M | 16 | 17.104 | 16.822 | 0.984 | 375 -> 363 |
| mul | 16M | 8 | 87.486 | 87.230 | 0.997 | 1284 -> 1271 |
| mul | 16M | 16 | 48.606 | 48.225 | 0.992 | 1308 -> 1284 |
| sqr | 16M | 8 | 63.180 | 62.608 | 0.991 | 724 -> 712 |
| sqr | 16M | 16 | 34.295 | 33.761 | 0.984 | 749 -> 725 |
| sqr | 64M | 8 | 283.538 | 269.644 | **0.951** | 2845 -> 2821 |
| sqr | 64M | 16 | 166.431 | 153.406 | **0.922** | 2894 -> 2846 |

W1–W2 across 512K–8M limbs remain neutral (`0.987–1.009`). 32M limbs (`M2 = 2048`) are neutral (`1.001–1.003`) while saving 12–24 MB `work_bytes`.

### Bailey Middle Product (`ntt48_query_middle`, `an = 2*bn`, `np = 8`, bit-identical hashes)

| `bn` (limbs) | W | Base (ms) | Head (ms) | Ratio | Work (MB) |
|---:|---:|---:|---:|---:|---:|
| 1M | 1 | 31.837 | 30.247 | 0.950 | 80 -> 84 |
| 1M | 4 | 8.709 | 7.968 | 0.915 | 83 -> 90 |
| 1M | 8 | 5.757 | 5.277 | 0.917 | 89 -> 92 |
| 1M | 16 | 3.083 | 2.742 | **0.889** | 99 -> 96 |
| 2M | 1 | 66.668 | 63.198 | 0.948 | 158 -> 167 |
| 2M | 4 | 18.347 | 16.966 | 0.925 | 162 -> 177 |
| 2M | 8 | 12.088 | 11.332 | 0.937 | 167 -> 179 |
| 2M | 16 | 6.630 | 5.826 | **0.879** | 177 -> 184 |
| 4M | 1 | 134.940 | 127.108 | 0.942 | 314 -> 333 |
| 4M | 4 | 37.506 | 34.769 | 0.927 | 322 -> 352 |
| 4M | 8 | 24.397 | 22.901 | 0.939 | 332 -> 356 |
| 4M | 16 | 13.470 | 12.014 | **0.892** | 353 -> 364 |
| 8M | 1 | 284.365 | 260.466 | **0.916** | 626 -> 666 |
| 8M | 4 | 76.422 | 71.715 | 0.938 | 634 -> 699 |
| 8M | 8 | 49.079 | 45.945 | 0.936 | 644 -> 704 |
| 8M | 16 | 26.756 | 24.258 | **0.907** | 665 -> 712 |

### End-to-End `sbn4::fp` (`inv`, `div`, `sqrt`, bit-identical hashes)

| Op | `k` (limbs) | W | Base (ms) | Head (ms) | Ratio |
|---|---:|---:|---:|---:|---:|
| `fp::inv` | 2M | 8 | 22.472 | 22.490 | 1.001 |
| `fp::div` | 2M | 8 | 28.877 | 28.737 | 0.995 |
| `fp::sqrt` | 2M | 8 | 33.247 | 31.718 | 0.954 |
| `fp::inv` | 2M | 16 | 16.208 | 15.447 | 0.953 |
| `fp::div` | 2M | 16 | 20.446 | 19.683 | 0.963 |
| `fp::sqrt` | 2M | 16 | 22.324 | 21.710 | 0.972 |
| `fp::inv` | 4M | 8 | 46.392 | 44.067 | **0.950** |
| `fp::div` | 4M | 8 | 59.689 | 55.419 | **0.928** |
| `fp::sqrt` | 4M | 8 | 69.249 | 65.995 | **0.953** |
| `fp::inv` | 4M | 16 | 31.983 | 30.422 | **0.951** |
| `fp::div` | 4M | 16 | 39.985 | 38.147 | **0.954** |
| `fp::sqrt` | 4M | 16 | 44.264 | 42.941 | 0.970 |

Notes from independent Fable 5.2 review (`4a43250c..7e516c61`, fixed 4.55 GHz clocks, shuffled link layouts):
- Confirmed 256M `sqr W16` (`M2 = 8192`) at **0.965** and `128M x 64M` Bailey `mulmid W16` (`M2 = 4096`) at **0.883**.
- At fixed clocks, `fp` end-to-end ratios measured `0.958–0.992` (same direction, narrower than the unlocked-clock run above).
- Bailey `mulmid` memory trade-off: adding 1–2 spare planes and row-major pitch increases `work_bytes` by 4–12% from 0.5M limbs (5–32% at 50K–500K, up to 84% below 50K where absolute size is small), and `ntt48_spectrum_bytes` grows with the row-major plane pitch.

## 4. Tested & Rejected Approaches (Do Not Repeat)

- **Batched tile row-major staging (`batch_cap = 8`)**: 1.03–1.09x slower (852 KiB staging evicted L2 working set).
- **Cached `DRFlush` (`tile_nts = 0`)**: 1.04–1.24x slower (cross-CCD RFO / dirty L3 writebacks on W16).
- **Disabling `CR_TILE_PF = 0`**: 1.02–1.06x slower.
- **Overlapping `st52blk` via `PfCur::side`**: 1.00–1.05x slower (indirect call per butterfly hurt regalloc).
- **Coarse sub-block `st52blk` overlap / per-rank prime staggering / 3-stage `DRFlush`**: neutral (0.993–1.007x; cores already saturate GMI3).
- **2-CCD prime-split (`ccd_split`)**: 1.15–1.31x slower (odd `np = 9` load imbalance + duplicate `rows_pieces`).
- **Reducing `fskew` to `(lo & 7) * 15 us`**: 1.03–1.06x slower at 8M–16M W16.
- **Capping `row_log <= 10` at 16M**: 1.05–1.08x slower.
- **Adding `np = 9` to `ntt48_query` above 16M total**: `np = 8` beat `np = 9` across 16M (W1/W8/W16) and 64M (3–6% faster on W8/W16).
