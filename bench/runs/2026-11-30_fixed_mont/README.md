# `v4-1130mont` 定宽模运算改造与 `bh` 验证归档（2026-11-30）

- **日期**: 2026-11-30
- **分支 / 基线**: `mod-nt`（基于 `a49fc5b8`，对比 `v4-1127opt`、GMP `6.3.0-zen3`、FLINT `3.7.0-dev-gmpzen3`）
- **库归档（`libsbn4.a`）**: `sha256` `181f44e040d27ea22ab715fcbfe7bb0d257f77825fecf14fbb18c6f12e95dd2a`（`libsbn:v4-1130mont`，`code`: `181f44e040d27ea2`）
- **驱动身份**:
  - [`drivers/perf_mod_v4.json`](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-30_fixed_mont/drivers/perf_mod_v4.json)（`stripped_sha256` `b941927ad1676038d4978165483dffa8dd1664ca6f28d1a0928d03cfb6361b1c`，8 链接布局）
  - 实测结束后驱动二进制已清理，仅保留身份 JSON。

## 1. 核心改造项

1. **标量定宽 Montgomery 填平 `n = 9..16` 断崖与零 prologue 分派**：
   - 扩展 `sbn4_sqr_9..16` 标量平方汇编（[tools/generate_mul_basecase.py](file:///home/dev/bigint/libsbn_v4/tools/generate_mul_basecase.py)、[src/core/x86_64/sqr_small.S](file:///home/dev/bigint/libsbn_v4/src/core/x86_64/sqr_small.S)、[src/core/basecase.cpp](file:///home/dev/bigint/libsbn_v4/src/core/basecase.cpp)），消除 `n = 13..16` 串行平方中的 ZMM→L1D→GPR STLF 延迟惩罚。
   - 新增 ADX/BMI2 滑窗汇编内核 `sbn4_mont_mul_9..12`（6 寄存器滑窗 + red-zone 高位）与 `sbn4_mont_redc_9..16`（7 寄存器滑窗 + 别名安全 + 顶字快速比较分支）（[tools/generate_mont_cios.py](file:///home/dev/bigint/libsbn_v4/tools/generate_mont_cios.py)、[src/core/mont/x86_64/mont_cios.S](file:///home/dev/bigint/libsbn_v4/src/core/mont/x86_64/mont_cios.S)）。
   - 重写 [src/core/mont/x86_64/cios.cpp](file:///home/dev/bigint/libsbn_v4/src/core/mont/x86_64/cios.cpp) 为零 prologue 尾调用跳表，彻底消除 `mul_cios(1..12)` / `sqr_mont(1..4)` / `redc(1..16)` 的栈帧保存开销。
   - 补全 `pow_fixed<N>` 至 `N = 1, 3..16`，统一 `small_mont_max = 16`，移除 [src/plan/mod.cpp](file:///home/dev/bigint/libsbn_v4/src/plan/mod.cpp)、[src/plan/mod_prime.inc](file:///home/dev/bigint/libsbn_v4/src/plan/mod_prime.inc)、[src/plan/mod_roots.inc](file:///home/dev/bigint/libsbn_v4/src/plan/mod_roots.inc) 中全部 6 处 `n = 13..16` `local_buf[24576]` `big_mont` 临时桥接。
2. **128-bit 模幂与零 `__udivti3` / `__umodti3`**：
   - [src/core/div_word.hpp](file:///home/dev/bigint/libsbn_v4/src/core/div_word.hpp)：将 `reciprocal_2by1` 改为 Moller-Granlund 2011 Algorithm 2，静态消除 `cios.cpp.o` / `mont.cpp.o` / `div_short.cpp.o` / `div_school.cpp.o` 中全部 `__udivti3` / `__umodti3` 调用。
   - `pow_mont_2` / `powmod_2` 支持 `<bool Lazy>`（`m[1] < 2^{62}` 免末次条件减法，125b 模幂提速 23%）及 `reciprocal_3by2` 快速初始化；[src/core/mont/mont.cpp](file:///home/dev/bigint/libsbn_v4/src/core/mont/mont.cpp) 补充 `n = 1, 2` 内联 `init` / `add` / `sub` / `neg` / `halve`。
3. **中尺寸 `big_mont::redc` 融合向量化 `mod (2^32 - 1)` 校验**：
   - 将 [src/plan/mod.cpp](file:///home/dev/bigint/libsbn_v4/src/plan/mod.cpp) 中的三次串行 `u128` `mod_bm1` 校验改为单遍可自动向量化的 `mulhigh_needs_carry_m32`（`mod 2^32 - 1`，将 1-bit 修正折叠进末尾 `add_1`），并将 `mulhigh_redc_min` 校准为实测最优交点 `28`，带来 `n = 28..256` 额外 `2.5%–5.3%` 提速且无回退。
4. **8 路 AVX-512 IFMA `ring8_wide<D, Lazy>`（`D = 1..20`）零溢写重构**：
   - [src/core/mont/avx512/ring8_wide.hpp](file:///home/dev/bigint/libsbn_v4/src/core/mont/avx512/ring8_wide.hpp)：无 lambda 全模板展开、循环 `D+1` ZMM 索引、`D >= 6` Comba-Interleaved `sqr`（严格 `3 D^2` IFMA）、`D >= 11` 单缓冲 `add`/`subtract_n`、专用 `D` 步 `from`、新增 `neg` 与 `halve`（同步镜像至 [src/core/mont/ring8_wide.hpp](file:///home/dev/bigint/libsbn_v4/src/core/mont/ring8_wide.hpp)）、`D <= 6` `always_inline` / `D >= 7` `noinline`。
   - `clang++ -O2 -S` 审计：全部 111 个函数中有 **110 个实现 0 ZMM 溢写**（总计由 718 降至 2）。

## 2. `bh cmp` 实测前后对比（`fresh`, 4.55 GHz 锁频, Zen 5, >1.0x 表示 `v4-1130mont` 更快）

| 运算 | 对比对象 | `1..1` | `2..2` | `3..8` | `9..12` | `13..16` | `9..16` | `17..27` | `28..64` / `17..64` | `65..128` | `129..384` | `bh` 视图（`#v=`） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`powmod`** | ÷ `v4-1127opt` | 0.994x | **1.040x** | 1.005x | **1.678x** | **1.322x** | **1.489x** | 1.001x | **1.027x** (`32..64`) | **1.041x** | **1.013x** | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22powmod%3Alibsbn%3Av4-1130mont%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22powmod%3Alibsbn%3Av4-1127opt%22%7D%2C%7B%22k%22%3A%22powmod%3Agmp/mpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22powmod%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C12%5D%2C%5B13%2C16%5D%2C%5B17%2C27%5D%2C%5B28%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`powmod`** | ÷ GMP / FLINT | **1.539x** / **1.567x** | **1.051x** / **1.058x** | **1.365x** / **1.369x** | **1.399x** / **1.402x** | **1.339x** / **1.340x** | **1.369x** / **1.371x** | **1.642x** / **1.641x** | **2.845x** / **2.845x** (`28..64`) | **3.919x** / **3.926x** | `v4` (`384`) | 同上 |
| **`sqrtmod`** | ÷ `v4-1127opt` | 1.000x | **1.074x** | 1.003x | **1.671x** | **1.330x** | **1.491x** | 1.007x | **1.053x** (`32..64`) | — | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22sqrtmod%3Alibsbn%3Av4-1130mont%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22sqrtmod%3Alibsbn%3Av4-1127opt%22%7D%2C%7B%22k%22%3A%22sqrtmod%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C12%5D%2C%5B13%2C16%5D%2C%5B17%2C27%5D%2C%5B28%2C64%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`sqrtmod`** | ÷ FLINT | **1.500x** | **1.048x** | **1.402x** | **1.392x** | **1.463x** | **1.427x** | — | **2.530x** (`17..64`) | — | — | 同上 |
| **`is_prime`** | ÷ `v4-1127opt` | 1.000x | **1.040x** | 0.977x | **1.590x** | **1.271x** | **1.422x** | 1.009x | **1.034x** (`32..64`) | — | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22is_prime%3Alibsbn%3Av4-1130mont%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22is_prime%3Alibsbn%3Av4-1127opt%22%7D%2C%7B%22k%22%3A%22is_prime%3Agmp/mpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22is_prime%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C12%5D%2C%5B13%2C16%5D%2C%5B17%2C27%5D%2C%5B28%2C64%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`is_prime`** | ÷ GMP / FLINT | **6.390x** / 0.736x | **2.993x** / **1.064x** | **2.809x** / **1.663x** | **2.448x** / **1.538x** | **2.387x** / **1.524x** | **2.417x** / **1.531x** | — | **3.837x** / **2.758x** (`17..64`) | — | — | 同上 |
| **`batch_inv`** | ÷ `v4-1127opt` | 1.020x | 1.025x | 1.022x | **1.625x** | **1.228x** | **1.413x** | 0.996x | **1.025x** (`32..64`) | **1.032x** | **1.012x** | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22batch_inv%3Alibsbn%3Av4-1130mont%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22batch_inv%3Alibsbn%3Av4-1127opt%22%7D%2C%7B%22k%22%3A%22batch_inv%3Agmp/mpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C12%5D%2C%5B13%2C16%5D%2C%5B17%2C27%5D%2C%5B28%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C2048%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`batch_inv`** | ÷ GMP | **5.275x** | **8.896x** | **8.172x** | **5.950x** | **5.640x** | **5.793x** | — | **9.542x** (`17..64`) | **10.005x** | **9.078x** (`385..2048`: **10.850x**) | 同上 |

## 3. `kernel::ring8_wide<D, Lazy>` 8 路 IFMA 微基准（CPU 3 串行延迟，ns / 8 lanes）

| `D` | 模式 | `mul`（旧 → 新） | `sqr`（旧 → 新） | `from`（旧 → 新） | `add`（旧 → 新） | ZMM 溢写（旧 → 新） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `4` | Strict (`L=0`) | 37.5 → **19.6 ns** (**1.91x**) | 18.2 → **18.2 ns** (1.00x) | 专用 `D` 步（内联） | 4.3 → 4.3 ns | 0 → **0** |
| `6` | Strict (`L=0`) | 56.4 → **33.9 ns** (**1.67x**) | 50.3 → **31.7 ns** (**1.59x**) | 专用 `D` 步（内联） | 6.1 → 6.1 ns | → **0** |
| `8` | Lazy (`L=1`) | 73.0 → **39.5 ns** (**1.85x**) | 69.5 → **32.4 ns** (**2.15x**) | 64.9 → **26.7 ns** (**2.43x**) | 7.9 → 7.8 ns | → **0** |
| `12` | Lazy (`L=1`) | 137.3 → **71.4 ns** (**1.92x**) | 144.6 → **62.5 ns** (**2.31x**) | 182.5 → **47.4 ns** (**3.85x**) | 14.2 → **11.9 ns** (**1.19x**) | 135+ → **0** |
| `16` | Lazy (`L=1`) | 319.6 → **118.2 ns** (**2.70x**) | 212.7 → **110.1 ns** (**1.93x**) | 321.1 → **76.1 ns** (**4.22x**) | 18.0 → **15.3 ns** (**1.17x**) | → **0** |
| `20` | Lazy (`L=1`) | 393.9 → **180.7 ns** (**2.18x**) | 315.9 → **175.6 ns** (**1.80x**) | 421.8 → **111.9 ns** (**3.77x**) | 31.0 → **29.4 ns** (**1.05x**) | 718 → **0**（`L=0 mul`: 2） |

## 4. 门禁与静态审计验证

- `tools/build.py audit`：`check_layout: 0 violations`，`abort-points.md` / `implementations.md` 一致，`audit: ok`。
- `native` 15 项受影响门禁全部通过（含 `mont_gate` 838 checks、`mod_nt_gate` 2,656 checks、`stack_gate` 811 checks、`limits_gate` 245 checks、`alias_gate` 62 checks、`cxx_integer_gate` 168,201 checks 等）。
- `checked`（`mont_gate` / `mod_nt_gate` / `div_short_gate` / `word_gate` / `plan_once_gate` / `query_gate`）与 `asan`（`mont_gate` / `mod_nt_gate`）全部 `0 failures`。
