# `<= 104-bit` 字分解与批量分解优化（Option B）

在分支 `factor-opt` 上实现、验证并用同进程 ABBA 逐项裁决 6 组 `<= 104-bit` 素性判定 / 字分解 / 批量分解候选优化，最终仅保留实测胜出的改动。

## 方法与卫生条件

- **基准环境**：全部实测通过 [run.py](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/run.py) 编译 [probe.cpp](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/probe.cpp)（`-O2 -march=x86-64-v4 -mavx512ifma -mtune=znver5`），持两把 v3 基准锁并绑定 `taskset -c 3` 单核运行。
- **对照与校验**：同进程 ABBA 交替计时；对比本仓基线（`pairs` Stage 2 + 旧 BPSW）以及 EPR 与 FLINT；每次测量均校验分解乘积等于输入（所有 JSONL 记录均为 `bad: 0`）。
- **CPU 忙碌记录**（`*.jsonl.busy`）：全部 11 组运行中 `cpu3` 为 `98.7%–100.0%`，超线程兄弟核 `cpu19` 为 `0.0%–0.1%`，仅 `exp3.jsonl.busy` 中 `cpu22` 达 `2.1%`、`exp6v3.jsonl.busy` 中 `cpu23` 达 `5.1%`（其余运行服务器核均 `<= 1.8%`）。

## 6 组实验设计、实测与裁决

### 1. 交错 BPSW（`exp1.jsonl`，`n >= psi_13`）

- **改动**：[prime_lanes.hpp](file:///home/dev/bigint/libsbn_v4/src/nt/prime_lanes.hpp) 新增 `sprp_lucas_same`，在单条 8-lane IFMA 模乘链中交错推进 8 个 MR 底数 `{2,3,5,7,11,13,17,19}` 与 extra-strong Lucas 链；[prime_word.cpp](file:///home/dev/bigint/libsbn_v4/src/nt/prime_word.cpp) 对 `likely_prime = true`（如 `is_prime_words` 中通过 base-2 MR 的 `n >= 2^64` 候选）先测 `lucas_param`（排除平方数并取参数 `P`）再单遍跑 `sprp_lucas_same`；对 `likely_prime = false` 先跑 1 个向量的 8 底数 MR 再对幸存者跑 Lucas。
- **实测（`new_ns / old_ns`）**：
  - `likely=1` 素数：`82` 位 `1685.92 -> 1059.57 ns`（`0.6285×`），`90` 位 `1847.91 -> 1158.16 ns`（`0.6267×`），`96` 位 `1964.34 -> 1228.05 ns`（`0.6252×`），`103` 位 `2572.39 -> 1619.95 ns`（`0.6297×`），稳定快约 **37%**。
  - `likely=0`：`82..103` 位素数 `0.9747–0.9780×`，半素数 `0.9553–0.9596×`，随机奇数 `0.9626–0.9697×`。
- **裁决**：**保留为默认**。

### 2. 仿射曲线参数 `a24 = A24 / C24` Stage 1（`exp2.jsonl`）

- **改动**：[ecm_lanes.hpp](file:///home/dev/bigint/libsbn_v4/src/nt/ecm_lanes.hpp) 实现无除法二进制扩展 GCD `invmod_odd`、8-lane `batch_inv_8` 及 `xdbl`（`4M+2S -> 3M+2S`）+ `prac_m`；开关 `affine_a24_bits`。
- **实测**：全尺寸（`s = 32..101`）全面落败——随机数 `1.0300–1.1292×`，半素数 `1.0068–1.2512×`（`s=32` 慢 25.1%，`s=52` 慢 4.8%，`s=101` 慢 0.7%）。
- **原因**：`V = 1` 时 `xdbl` 的关键路径延迟均为 `1S + 2M`，射影与仿射链深度完全相同，省掉 `C24 * d2` 仅节省空闲乘法吞吐，却每轮白付一次标量 `invmod_odd`（约 200–500 ns）。
- **裁决**：**默认关闭**（`affine_a24_bits = 255`）。

### 3. 仿射 Stage 2（`1M/pair`）与 `D = 210` 表扩展（`exp3.jsonl`、`exp3v2.jsonl`）

- **改动**：[gen_ecm_tables.py](file:///home/dev/bigint/libsbn_v4/tools/nt/gen_ecm_tables.py) 将 `D = 60` `J_MAX` 扩至 `3000`（`B2 <= 180000`），并生成 `D = 210` 表（24 个 baby、`stage2_210_j_max = 1200`、`B2 <= 252000`）；[factor_word.cpp](file:///home/dev/bigint/libsbn_v4/src/nt/factor_word.cpp) 实现 `batch_inv_array` 驱动的 `KC = 32` 四路累加仿射 Stage 2（`3M -> 1M/pair`）。
- **实测**：
  - `exp3.jsonl`：`affine60` 负于射影 `pairs`（`1.08–1.39×`），因 `D = 60` 每步仅有 8 个 baby、太少 prime pair 不足以摊销每块 `invmod_odd` 与 `G.X * gInv`。而对比固定 `affine210`：在半素数 `56..101` 位显著领先 `affine60`（`0.9029× -> 0.7778×`）。
  - `exp3v2.jsonl`（射影 Stage 1 下比较 `pairs` vs `pairs210` vs `affine210`）：`s = 48, 52` 时 `pairs` 更快；自 `s = 56` 起 `affine210` 反超二者（半素数 vs `pairs`：`s=56: 0.9806×`、`s=64: 0.9421×`、`s=72: 0.9109×`、`s=80: 0.9226×`、`s=88: 0.8949×`、`s=96: 0.8838×`、`s=101: 0.8782×`；随机数 `s=72..101: 0.9505–0.9848×`）。
  - `exp3.jsonl` 同步重扫 `b2_ratio`（`40/60/80`）及 `b1` 缩放（`0.70/0.85/1.15`），确认现有 `b2_ratio = 25` 与逐位 `b1` 表仍为最优。
- **裁决**：**保留 `stage2 = ecm_stage2::affine_auto`、`stage2_d210_b2 = 2500`**（小 `B2` 走 `pairs`，`B2 >= 2500` 切换为单模 `affine210` / 多模 `pairs210`）。

### 4. 52–63 位双模崖（`mont64_ecm_k`，`exp4.jsonl`）

- **改动**：尝试 `mont64_ring<2>` / `mont64_ring<4>` + 仿射曲线标量交错 ECM 替代 `ring8<2, true>` 8-lane IFMA。
- **实测**：在 `s = 52..63.5` 位上 `mont64_ecm_k = 2` 与 `4` 比 8-lane `ring8<2, true>` 慢 **`1.4423–1.5784×`**（半素数）与 **`1.0247–1.1761×`**（随机数）。每次减少为 2/4 条曲线 + 标量寄存器压力远大于 52 位双 digit IFMA 延迟差。
- **裁决**：**默认关闭**（`mont64_ecm_k = 0`）。

### 5. 单字 2-way 交错 Brent-Pollard ρ（`rho_fast`，`exp5.jsonl`）

- **改动**：实现两序列交错步进与零积早停且无回放的双路径 `rho_fast`。
- **实测**：比 naive 标量 ρ 更快，但在 `32..40` 位半素数上仍慢于 8-lane IFMA ECM **`1.4787–2.9176×`**（随机数慢 `1.0673–1.4534×`）。
- **裁决**：**保持 `rho_bits = 26`**（2^32 以下仍主要靠 `td_sqrt` 试除处理）。

### 6. 零堆分配批量分解 `factor_words` 与批量 ρ vs 批量 ECM（`exp6.jsonl` → `exp6v4.jsonl`）

- **演进与关键发现**：
  1. `exp6.jsonl` 初版在多模 `batch_ecm_pack` 中启用了仿射 Stage 1 + 时间轴批量求逆 `batch_inv_lanes_time`（每 32 步都要付 8 次独立标量 `invmod_odd`），导致除少数小随机批次外反慢于逐个循环 `1.2–2.2×`。
  2. `exp6v2.jsonl` 将多模 `batch_ecm_pack` 改为**零求逆射影 Stage 1 + 射影 `pairs`/`pairs210` Stage 2 + `D = 1` 16-lane 双向量交错（`V = 2`）+ 分桶整包清扫 + `nu` 尾折**后：批量 ECM 立即在 `32..96` 位全面领先逐个循环（`0.53–0.91×` 半素数、`0.46–0.92×` 随机数），同时**直接反超同条件下 8/16-lane SIMD `batch_rho_d1`**：`32..52` 位半素数上 `becm` 比 `br44`/`br50` 全胜（如 `bsz=64`: `32` 位 `421.7 vs 486.7 ns`、`36` 位 `619.4 vs 743.0 ns`、`40` 位 `774.5 vs 1058.4 ns`、`48` 位 `1211.9 vs 1216.8 / 1956.5 ns`），随机数在 `36..52` 位亦全胜。唯一缺陷是 `w.round` 未折算批量 8 条曲线，导致 `101` 位 `5` 轮就提前爬升至 `B1 = 1729`。
  3. `exp6v3.jsonl` 修复为 `eff_round = w.round / 8` 后，消除了 `101` 位的 `1.21–1.31×` 回退（降至 `0.9888–0.9915×` 半素数、`0.8717–0.9073×` 随机数）。
  4. `exp6v4.jsonl` 进一步加入：`factor_words_block` 的全小字早退（`nw == 0` 立即返回、`touched` 位图仅排序写回过 work 的项）+ `nu == 1` 尾折用单模 `batch_inv_array` 走 `affine210` + 修正 `probe.cpp` `run_final` 将 `out`/`cnt` 分配移出计时循环。（其间验证了多模 `nu > 1` 在 `B2 >= 10000` 强制切 `batch_inv_lanes_time` 的 `affine210` 会在 `88..101` 位慢 `4–5%`，因为 8 次标量 `invmod_odd` 开销仍高于 `1M vs 3M` 节省，故最终锁定**仅 `nu == 1` 尾折走 `affine210`，`nu > 1` 保持无求逆 `pairs210`**。）

## 最终端到端结果（`final.jsonl` & `exp6v4.jsonl`）

| 位数 `s` | 输入类型 | 旧单字 `old_ns` | 新单字 `new_ns` | `new / old` | 新批量 `batch_ns` | `batch / new` | `exp6v4 bsz=64` | `new / EPR` | `batch / EPR` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | random | 30.02 | 30.22 | 1.0067 | 37.68 | 1.2472 | — | 0.9338 | 1.1646 |
| 16 | semiprime | 13.52 | 13.75 | 1.0172 | 13.64 | 0.9915 | — | 0.0407 | 0.0404 |
| 24 | random | 40.76 | 40.69 | 0.9982 | 47.66 | 1.1713 | — | 0.3881 | 0.4546 |
| 24 | semiprime | 28.22 | 28.42 | 1.0070 | 25.41 | 0.8943 | — | 0.0618 | 0.0553 |
| 32 | random | 97.40 | 97.19 | 0.9979 | 108.90 | 1.1204 | 67.16 | 0.3995 | 0.4476 |
| 32 | semiprime | 833.91 | 836.62 | 1.0032 | 541.86 | 0.6477 | 434.81 | 0.7174 | 0.4647 |
| 40 | random | 281.78 | 281.23 | 0.9980 | 247.86 | 0.8813 | 217.00 | 0.5335 | 0.4702 |
| 40 | semiprime | 1282.69 | 1286.89 | 1.0033 | 873.66 | 0.6789 | 774.57 | 0.5687 | 0.3861 |
| 48 | random | 525.13 | 526.44 | 1.0025 | 458.08 | 0.8701 | 395.73 | 0.5022 | 0.4370 |
| 48 | semiprime | 2230.66 | 2232.78 | 1.0010 | 1559.23 | 0.6983 | 1211.82 | 0.4223 | 0.2949 |
| 52 | random | 834.43 | 838.24 | 1.0046 | 747.29 | 0.8915 | 588.55 | 0.5587 | 0.4981 |
| 52 | semiprime | 8154.99 | 8157.06 | 1.0003 | 5794.92 | 0.7104 | 6173.61 | 1.0480 | 0.7445 |
| 56 | random | 1387.43 | 1394.45 | 1.0051 | 1071.35 | 0.7683 | 1057.53 | 0.6572 | 0.5049 |
| 56 | semiprime | 11573.03 | 11578.02 | 1.0004 | 8153.73 | 0.7042 | 8322.00 | 0.9416 | 0.6631 |
| 64 | random | 3320.13 | 3287.36 | 0.9901 | 2091.87 | 0.6363 | 1630.05 | 0.6793 | 0.4323 |
| 64 | semiprime | 23847.50 | 22496.32 | **0.9433** | 17166.29 | **0.7631** | 19195.69 | 0.2630 | 0.2007 |
| 72 | random | 6802.02 | 6600.51 | 0.9704 | 3968.28 | 0.6012 | 3524.58 | 0.4894 | 0.2942 |
| 72 | semiprime | 50956.80 | 46341.41 | **0.9094** | 38889.22 | **0.8392** | 44358.73 | 0.2277 | 0.1911 |
| 80 | random | 11474.73 | 10983.10 | 0.9572 | 7546.62 | 0.6871 | 7003.12 | 0.4024 | 0.2765 |
| 80 | semiprime | 123014.47 | 110805.55 | **0.9008** | 104813.73 | **0.9459** | 110466.64 | 0.2515 | 0.2379 |
| 88 | random | 17095.38 | 16138.87 | 0.9440 | 13383.31 | 0.8293 | 10446.20 | 0.2744 | 0.2276 |
| 88 | semiprime | 243613.90 | 215056.33 | **0.8828** | 209669.64 | **0.9750** | 219970.37 | 0.2218 | 0.2162 |
| 96 | random | 29348.82 | 26932.59 | **0.9177** | 24016.99 | 0.8917 | 20834.67 | 0.2162 | 0.1928 |
| 96 | semiprime | 464948.86 | 408347.55 | **0.8783** | 405734.04 | 0.9936 | 417369.57 | 0.1764 | 0.1753 |
| 101 | random | 40008.08 | 36541.34 | **0.9133** | 34381.87 | 0.9409 | 34093.88 | 0.2167 | 0.2039 |
| 101 | semiprime | 737459.21 | 644879.58 | **0.8745** | 640113.52 | 0.9926 | 495479.50 | 0.1703 | **0.1690** |

注：52 位双模崖在单字 `factor_word` 上仍是 `1.048× EPR`，而 `factor_words` 凭借 8-lane 多模满载已将 `52` 位半素数压低到 `0.7445× EPR`（`5794.92 vs 7783.47 ns`）；`101` 位半素数单字相对旧版提升 **12.6%**、达到 **5.87× faster than EPR**（批量达到 **5.92× faster than EPR**）。

## 最终锁定的 `defaults_plans`

定义在 [factor_word.cpp](file:///home/dev/bigint/libsbn_v4/src/nt/factor_word.cpp)：
- `rho_bits = 26`，`rho_lanes_bits = 0`，`batch_rho_bits = 0`
- `vectors = 1`，`stage1 = ecm_stage1::prac`
- `stage2 = ecm_stage2::affine_auto`，`stage2_d210_b2 = 2500`，`b2_ratio = 25`
- `affine_a24_bits = 255`，`mont64_ecm_k = 0`
- `ramp_min = 76`，`ramp_start = 40`，`ramp_step = 12`，`ramp_small_max = 0`
- `first_likely = true`，`td_primes = 1899`，`td_sqrt = true`，`pp_filter = true`，`mont_once = true`

## 目录文件清单

- [probe.cpp](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/probe.cpp)、[run.py](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/run.py)：ABBA 探针与锁核运行脚本
- [exp1.jsonl](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/exp1.jsonl) … [exp5.jsonl](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/exp5.jsonl)、[exp3v2.jsonl](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/exp3v2.jsonl)：第 1–5 组实验原始数据与 `.busy`
- [exp6.jsonl](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/exp6.jsonl)、[exp6v2.jsonl](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/exp6v2.jsonl)、[exp6v3.jsonl](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/exp6v3.jsonl)、[exp6v4.jsonl](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/exp6v4.jsonl)：第 6 组批量优化迭代过程与终版数据
- [final.jsonl](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-26_factor_opt/final.jsonl)：最终端到端回归对比数据与 `.busy`
