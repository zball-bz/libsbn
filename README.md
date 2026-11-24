# libsbn v4

契约先行的任意精度整数、浮点、Ball 区间算术、Binary Splitting 常数、特殊函数与分拆数计算库（Zen 5 / AVX-512 单目标原生构建）。

当前阶段里程碑：**`v4.0-milestone-binarysplitting`**（2026-11-24）。详细变更见 [CHANGELOG.md](CHANGELOG.md)，完整跑分归档见 [bench/runs/2026-11-24_milestone/README.md](bench/runs/2026-11-24_milestone/README.md)。

## 核心架构与契约

libsbn v4 采用严格分层架构（[docs/contracts/README.md](docs/contracts/README.md)、[tools/check_layout.py](tools/check_layout.py) 强制校验）：

```text
common -> cpu, team -> core (S/M/L: scalar/u52/PQ16/NTT48) -> nt -> plan
       -> region -> api -> series -> ball, partitions, special -> cxx
```

- **契约 01（零堆分配与无 TLS）**：`common`、`core`、`plan` 等核心层不使用堆分配或线程局部存储（TLS），全部计算在调用者提供的显式 `frame` 栈缓冲上完成，所有表与缓存均由调用者持有。
- **契约 02–05（纯查询与精确帧记账）**：先通过 `*_query` 纯函数规划算法路线、内存预算阶梯（`memory_bytes`）与精确帧上界 `frame_bytes`，再通过 `*_execute` 在零额外分配下执行。
- **单目标高性能内核**：针对 Zen 5（`x86-64-v4` + `AVX-512 IFMA/VBMI/VBMI2/VPOPCNTDQ/VPCLMULQDQ`）优化的汇编与向量内核，支持 S/M/L 分级乘法、PQ16 与 NTT48（Flat / Bailey / Lean）、team 多核并行与频谱复用。

## 里程碑性能摘要（`10^9` 位 π，16 核，4.55 GHz 锁频）

对比环境：Zen 5，CPUs 0–15 锁定 4.55 GHz；对照组为 `y-cruncher v0.8.7`（`24-ZN5 ~ Komari`，`Output: "none"`）。全部 `10^9` 位 π 输出均逐字节通过 SHA-256 校验（`f5b642520190fea7f15589a6dc2d364aa7dac4c70f8b02685ed75d3c4b64e03e`，末 32 位 `28204612755715171395115275045519`）。

| 模式 | 工作内存 / 帧报价 | Peak RSS | 冷启动总耗时 | 纯计算（Binary + Baseconv） | 对比 y-cruncher（冷启动 / 纯计算） |
|---|---:|---:|---:|---:|---:|
| `y-cruncher v0.8.7` | 4.71 GiB | 4.74 GiB | 14.57–14.77 s | 13.70–13.86 s (12.80 + 0.99 s) | 基准 |
| `libsbn_v4` 默认（`--mem 0`） | 5.40 / 5.79 GiB | 5.81 GiB | **10.31 s** | **9.41 s**（8.48 + 0.93 s；热身基数转换 **0.781 s**） | **-29.7% / -31.7%** |
| `libsbn_v4` 平衡档（`--mem 5000`） | 4.75 GiB (`ntt_lean=4`) | **4.66 GiB** | **11.29 s** | **11.11 s** (10.18 + 0.93 s) | **-23.0% / -19.4%**（RSS 更低） |
| `libsbn_v4` 极限预算（`--mem 4500`） | **4.40 GiB** (`ntt_lean=1`) | **4.22 GiB** | **13.19 s** | **12.78 s** | **-10.1% / -7.3%**（RSS -11.0%） |

- 相比本阶段优化前默认配置，`10^9` 位 π 的二进制帧报价由 `8.42 GiB` 降至 `5.40 GiB`（`-35.9%`），Peak RSS 由 `9.48 GiB` 降至 `5.81 GiB`（`-38.7%`）；十进制基数转换经 NTT48 频谱复用与作用域分离后，热身耗时降至 `0.781 s`（较 y-cruncher `0.988 s` 快 `20.9%`），默认帧报价 `3.80 GiB`、预算下限 `2.50 GiB`。

## 构建与验证

### 环境要求

- Linux x86-64，支持 `x86-64-v4` + `AVX-512 IFMA / VBMI / VBMI2 / VPOPCNTDQ / VPCLMULQDQ`（Zen 5 实测调优表）
- Clang / LLVM 工具链版本 pin：`21.1.8`（`clang`、`clang++`、`llvm-ar`、`llvm-readelf`、`lld`，见 [config/toolchain.json](config/toolchain.json)）
- Python 3

### 编译静态库与运行门禁

```bash
# 构建静态库 build/native/libsbn4.a
python3 -B tools/build.py lib --variant native

# 运行完整门禁套件（支持 native / checked / asan / tsan）
python3 -B tools/build.py check --variant native
python3 -B tools/build.py check --variant checked

# 静态分层、无堆/头文件白名单与审计表校验
python3 -B tools/check_layout.py --strict
python3 -B tools/abort_points.py --check
python3 -B tools/implementations.py --check
```

### 运行示例（独立多常数 / π 基准程序）

`examples/pi_bench.cpp` 演示了如何基于显式 `frame`、`team` 与 `memory_bytes` 预算接口计算高精常数并校验 SHA-256（零第三方依赖）：

```bash
python3 -B tools/build.py lib --variant native
clang++ -O2 -std=c++20 -fno-exceptions -fno-rtti -Isrc \
  -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 \
  -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 \
  examples/pi_bench.cpp build/native/libsbn4.a -lpthread -o build/pi_bench

# 计算 1e7 位 π（16 线程，展示二进计算与十进制转换分项计时）
./build/pi_bench 10000000 --threads 16 --split

# 在 5000 MiB 内存预算下计算 1e9 位 π（16 线程）
./build/pi_bench 1000000000 --threads 16 --mem 5000 --split
```

支持 `--constant pi|e|log2|zeta3|catalan`、`--threads N`、`--mem MiB`、`--prefault`、`--split`。

## 文档索引

- [docs/roadmap.md](docs/roadmap.md)：各阶段进展与后续路线图
- [docs/contracts/README.md](docs/contracts/README.md)：核心契约（01–08）
- [docs/working-notes.md](docs/working-notes.md)：整库设计决策与约束记录
- [CHANGELOG.md](CHANGELOG.md)：版本变更日志
- [bench/runs/2026-11-24_milestone/README.md](bench/runs/2026-11-24_milestone/README.md)：里程碑基准跑分记录

## 许可

原创代码默认采用 **LGPL-3.0-or-later**。从第三方导入的代码保留其原有版权与许可声明。
