# `v4.0-milestone-binarysplitting` 基准测试归档（2026-11-24）

本目录记录 `v4.0-milestone-binarysplitting` 里程碑在 4.55 GHz 锁频环境下的 `10^9` 位常数、基数转换与内存预算阶梯实测结果，并与 `y-cruncher v0.8.7` 对照。

## 1. 测试环境

- **CPU**：AMD Zen 5（`znver5`），使用 `longpin.py` 将 CPUs 0–15 锁定至 **4.55 GHz**（`W16` = 16 核）
- **编译器**：`clang++ 21.1.8`，`-O2 -std=c++20 -fno-exceptions -fno-rtti -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5`
- **对照组**：`y-cruncher v0.8.7`（`24-ZN5 ~ Komari`，`Output: "none"`）
- **正确性校验**：全部 `10^9` 位 π 运行均对 `"3." + 10^9 fractional ASCII digits` 计算 SHA-256，一致匹配：
  - SHA-256: `f5b642520190fea7f15589a6dc2d364aa7dac4c70f8b02685ed75d3c4b64e03e`
  - 末 32 位: `28204612755715171395115275045519`

## 2. `10^9` 位 π（W16，4.55 GHz 锁频）对比

| 配置 | 二进帧报价 | 十进帧报价 | Peak RSS | 冷启动总耗时 | 纯计算总耗时 | Binary | Baseconv | 对比 y-cruncher（冷启动 / 纯计算） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `y-cruncher v0.8.7` (`24-ZN5 ~ Komari`) | — | 4.71 GiB (working) | 4.74 GiB | 14.57–14.77 s | 13.70–13.86 s | 12.80 s | 0.99 s | 基准（含 0.85 s 内存提交/锁定） |
| `libsbn_v4` 优化前基线（P1–P3 前） | 8.42 GiB | — | 9.48 GiB | — | — | — | — | 优化前内存基线 |
| `libsbn_v4` 默认（`--mem 0`） | 5.40 GiB | 5.79 GiB | 5.81 GiB | **10.31 s** | **9.41 s** (prefaulted) | 9.30 s / 8.48 s | 0.93 s（热身 **0.781 s**） | **-29.7% / -31.7%** |
| `libsbn_v4` 平衡档（`--mem 5000`, `ntt_lean=4`） | 4.75 GiB | 4.75 GiB | **4.66 GiB** | **11.29 s** | **11.11 s** | 10.18 s | 0.93 s | **-23.0% / -19.4%**（RSS 低于 y-cruncher） |
| `libsbn_v4` 极限档（`--mem 4500`, `ntt_lean=1`） | **4.40 GiB** | **4.40 GiB** | **4.22 GiB** | **13.19 s** | **12.78 s** | — | — | **-10.1% / -7.3%**（RSS -11.0%） |

关键变化拆解：
- **P1–P3 内存优化**：默认模式二进制帧报价下降 `-35.9%`（`8.42 -> 5.40 GiB`），Peak RSS 下降 `-38.7%`（`9.48 -> 5.81 GiB`）。
- **预算阶梯平滑退化**：在 `--mem 5000` 档即可同时在 Peak RSS（`4.66 < 4.74 GiB`）与耗时（`11.29 < 14.57 s`）双维度优于 y-cruncher；在 `--mem 4500` 极限档下工作帧报价进一步降至 `4.40 GiB`（`< 4.71 GiB`）。

## 3. 多常数 `10^9` 位（W16，4.55 GHz 锁频）内存与耗时

| 目标 | 优化前二进帧 | 默认帧报价（`--mem 0`） | 预算下限（floor） | 备注 / 实测耗时 |
|---|---:|---:|---:|---|
| `pi` (Chudnovsky) | 8.42 GiB | 5.40 GiB | 4.40 GiB | 冷启动 `10.31 s`，预缺页 `9.41 s` |
| `e` | 5.42 GiB | 4.25 GiB | 3.92 GiB | 默认降幅 `-21.6%` |
| `log2` | 9.48 GiB | 5.79 GiB | 3.92 GiB | 默认降幅 `-38.9%`，实测 `17.32 s` |
| `zeta(3)` | 10.27 GiB | 6.22 GiB | 3.92 GiB | 默认降幅 `-39.4%`，实测 `30.53 s` |
| `catalan` | 10.54 GiB | 6.45 GiB | 3.92 GiB | 默认降幅 `-38.8%` |
| `radix` (`10^9` 十进制转换) | 4.47 GiB | **3.80 GiB** | **2.50 GiB** | 热身 `format_execute` = **0.781 s** |

## 4. 基数转换 NTT48 频谱复用专项 A/B（`10^9` 位，W16，4.55 GHz）

| 指标 | 优化前（仅 PQ16 频谱 + 未拆作用域） | 优化后（NTT48 存储频谱 + `seam_setup`/`tree_sc` 作用域分离） | 变化 |
|---|---:|---:|---:|
| `format_execute`（热身） | 0.887 s | **0.781 s** | **-11.9%**（比 y-cruncher `0.988 s` 快 **20.9%**） |
| `format_query` 默认帧报价 | 4.08 GiB | **3.80 GiB** | **-6.9%** |
| `format_query` 预算下限 | 2.73 GiB | **2.50 GiB** | **-8.4%** |

## 5. 复现方式

```bash
python3 -B tools/build.py lib --variant native
clang++ -O2 -std=c++20 -fno-exceptions -fno-rtti -Isrc \
  -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 \
  -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 \
  examples/pi_bench.cpp build/native/libsbn4.a -lpthread -o build/pi_bench

# 默认模式 / 平衡档 / 极限预算档（需在 16 核锁频环境下复现绝对数值）
./build/pi_bench 1000000000 --threads 16 --split
./build/pi_bench 1000000000 --threads 16 --mem 5000 --split
./build/pi_bench 1000000000 --threads 16 --mem 4500 --split
```
