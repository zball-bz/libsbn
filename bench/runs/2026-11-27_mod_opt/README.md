# `v4-1127opt` 优化与 `bh` / 冷态对拍验证归档（2026-11-27）

- **日期**: 2026-11-27
- **分支 / 基线**: `mod-nt` @ `a49fc5b8`（对比 `v4-1126mod` 及 `v4-1125opt`）
- **库归档（`libsbn4.a`）**: `sha256` `dd17209705963bcadbc8a58cd95b82637cd765a7319a6e6148511a393bb1aee0`（`libsbn:v4-1127opt`，`code`: `dd17209705963bca`）
- **驱动身份**:
  - [`drivers/perf_mod_v4.json`](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-27_mod_opt/drivers/perf_mod_v4.json)（`stripped_sha256` `0e145d3c08f989d513f6e40a0154c9872895a11245d711bb7246142e6de63f99`，8 链接布局）
  - [`drivers/perf_gcd_v4.json`](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-27_mod_opt/drivers/perf_gcd_v4.json)（`stripped_sha256` `aeef01c116a049cb831d530ff06e3728003c25a462c1aee42838a582afdf8def`，8 链接布局）
  - 实测结束后全部驱动二进制及零时探针已移入回收站（`~/.local/share/Trash/files/`）。

## 1. 实施的 5 项核心优化

1. **寄存器驻留 ADX/BMI2 128b `pow_mont_2` / `powmod_2`**（[src/core/mont/x86_64/cios.cpp](file:///home/dev/bigint/libsbn_v4/src/core/mont/x86_64/cios.cpp)、[src/core/mont/backend.hpp](file:///home/dev/bigint/libsbn_v4/src/core/mont/backend.hpp)、[src/core/mont/mont.hpp](file:///home/dev/bigint/libsbn_v4/src/core/mont/mont.hpp)、[src/core/mont/mont.cpp](file:///home/dev/bigint/libsbn_v4/src/core/mont/mont.cpp#L250)、[src/plan/mod.cpp](file:///home/dev/bigint/libsbn_v4/src/plan/mod.cpp#L713-L716)）：
   - 在 `x86_64/cios.cpp` 内实现内联寄存器驻留 2-limb ADX/BMI2 `mont_sqr2_adx` / `mont_mul2_adx` 与 `kernel::pow_mont_2` / `kernel::powmod_2`，消除 `128b` `powmod` 与 `core::mont::pow(n=2)` 每步跨函数调用保存/恢复寄存器及 `acc[2]` 栈读写，以及外层 `a_full/am/rm[12]` 零填充与冗余拷贝。
   - 支持任意 `m[1] != 0`（含 `lz` 在 `0..63` 范围）、任意指数长度与输出别名（`r` 可与 `a0`/`e`/`m` 重叠）。
2. **清除 `gcdext` / `invmod` 冗余工作与栈初始化**（[src/plan/gcd_ext.inc](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_ext.inc#L286-L300)、[:512-L570](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_ext.inc#L512-L570)、[src/plan/mod.cpp](file:///home/dev/bigint/libsbn_v4/src/plan/mod.cpp#L1189-L1225)）：
   - `gcdext_pair` 在 `h.count == 0 && !need_y` 时跳过 `ca/cb` 拷贝与 `compute_v`（不再执行一次 `n×n` 乘法与精确除法）；`ext_slots_of` 在 `small && !need_y` 时跳过未使用的 `lehmer_mul`/`first` slot 查询；1-limb 快速路径仅在 `y != nullptr` 时计算 `t`。
   - `invmod_one` 去除 `sx.negative` 分支下的 `tmp[gcdext_small_max]{}`（896 B）全零初始化；对于 `nm > gcdext_small_max && a0n == nm` 直接复用已查询的 `gp` 调用 `gcdext_execute`，消除重复 `gcdext_query`。
3. **降低 Lehmer 行约简 AVX-512 向量化阈值**（[src/core/gcd/rows.hpp](file:///home/dev/bigint/libsbn_v4/src/core/gcd/rows.hpp#L28)、[src/plan/gcd_ext.inc](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_ext.inc#L167)）：
   - 将 `rows_vector_from` 从 `48` 下调至 `24`，并在 `gcdext_lehmer` 的 `rows_compose` 处改为 `leaf_split(m)`（从 `16` 起启用 `half32`）。保持 `head_matrix<33>`（[src/core/gcd/head.hpp](file:///home/dev/bigint/libsbn_v4/src/core/gcd/head.hpp)）无分支直商设计不变。
4. **`jacobi` / `kronecker` 128b 切换至 `jacobi_word` / `jacobi_2`**（[src/plan/gcd_jacobi.inc](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_jacobi.inc#L166-L176)、[:207-L220](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_jacobi.inc#L207-L220)）：
   - 移除逐位低效且高分支误预测的 `jacobi_u128_fast`，直接调用已有的 [core/gcd/jacobi.hpp](file:///home/dev/bigint/libsbn_v4/src/core/gcd/jacobi.hpp) 中的 `jacobi_word` 与定向高字消元 `jacobi_2`。
5. **`tzcnt` + `cmov` 消除 `invmod_pornin_u128` 不可预测分支**（[src/plan/mod.cpp](file:///home/dev/bigint/libsbn_v4/src/plan/mod.cpp#L1001-L1048)）：
   - 实验发现纯 1-bit `cmov` 串行循环导致 `invmod(2)` 热态退化至 `286.2 ns`；改用 `tzcnt` + 无分支 `cmov` 交换（每步平均推进 2 位，经反汇编确认 `while` 主循环内无任何数据相关分支），兼顾冷态高吞吐与热态竞争力。

## 2. `bh cmp` 实测前后对比（`fresh`, 4.55 GHz 锁频, Zen 5, >1.0x 表示 `v4-1127opt` 更快）

### 2.1 对上版基线加速比（`old / v4-1127opt`）与对 GMP / FLINT 领先倍数

| 运算 | 对比对象 | `1..1` | `2..2` | `3..8` | `9..16` | `17..64` | `65..128` | `129..384` | `385..2048` | `2049..8192` | `bh` 视图（`#v=`） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`powmod`** | ÷ `v4-1126mod` | 1.000x | **1.202x** | 1.002x | 1.000x | 0.998x | 0.986x | 0.999x | — | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22powmod%3Alibsbn%3Av4-1127opt%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22powmod%3Alibsbn%3Av4-1126mod%22%7D%2C%7B%22k%22%3A%22powmod%3Agmp/mpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22powmod%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`powmod`** | ÷ GMP / FLINT | **1.547x** / **1.576x** | **1.010x** / **1.017x** | **1.358x** / **1.363x** | 0.919x / 0.921x | **2.307x** / **2.306x** | **3.766x** / **3.773x** | `v4` (`384`) | — | — | 同上 |
| **`invmod`** | ÷ `v4-1126mod` | 0.996x | 0.704x\* | **1.094x** | **1.085x** | **1.129x** | **1.097x** | **1.018x** | 1.004x | 1.001x | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22invmod%3Alibsbn%3Av4-1127opt%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22invmod%3Alibsbn%3Av4-1126mod%22%7D%2C%7B%22k%22%3A%22invmod%3Agmp/mpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22invmod%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C2048%5D%2C%5B2049%2C8192%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`invmod`** | ÷ GMP / FLINT | **1.391x** / **1.403x** | **1.258x** / **1.275x** | 0.860x / 0.863x | 0.931x / 0.933x | **1.245x** / **1.242x** | **1.788x** / **1.789x** | **1.979x** / **1.983x** | **2.722x** / **2.726x** | **4.587x** / **4.590x** | 同上 |
| **`batch_inv`** | ÷ `v4-1126mod` | 0.998x | 0.944x | **1.030x** | **1.009x** | **1.018x** | **1.009x** | 0.998x | 1.000x | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22batch_inv%3Alibsbn%3Av4-1127opt%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22batch_inv%3Alibsbn%3Av4-1126mod%22%7D%2C%7B%22k%22%3A%22batch_inv%3Agmp/mpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C2048%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`batch_inv`** | ÷ GMP | **5.172x** | **8.681x** | **7.999x** | **4.101x** | **9.418x** | **9.696x** | **8.971x** | **10.803x** | — | 同上 |
| **`sqrtmod`** | ÷ `v4-1126mod` | 0.996x | **1.083x** | 1.001x | 1.000x | **1.020x** | — | — | — | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22sqrtmod%3Alibsbn%3Av4-1127opt%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22sqrtmod%3Alibsbn%3Av4-1126mod%22%7D%2C%7B%22k%22%3A%22sqrtmod%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`sqrtmod`** | ÷ FLINT | **1.500x** | 0.977x | **1.398x** | 0.957x | **2.447x** | — | — | — | — | 同上 |
| **`is_prime`** | ÷ `v4-1126mod` | 1.000x | **1.052x** | 0.998x | 1.000x | 1.003x | — | — | — | — | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22is_prime%3Alibsbn%3Av4-1127opt%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22is_prime%3Alibsbn%3Av4-1126mod%22%7D%2C%7B%22k%22%3A%22is_prime%3Agmp/mpz%3A6.3.0-zen3%22%7D%2C%7B%22k%22%3A%22is_prime%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`is_prime`** | ÷ GMP / FLINT | **6.387x** / 0.735x | **2.878x** / **1.023x** | **2.874x** / **1.702x** | **1.700x** / **1.077x** | **3.747x** / **2.693x** | — | — | — | — | 同上 |
| **`jacobi`** | ÷ `v4-1125opt` | **1.065x** | **1.015x** | 1.001x | 0.999x | **1.015x** (`24..47: 1.014x`) | **1.021x** | 0.997x | 0.997x | 0.999x | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22jacobi%3Alibsbn%3Av4-1127opt%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22jacobi%3Alibsbn%3Av4-1125opt%22%7D%2C%7B%22k%22%3A%22jacobi%3Agmp/mpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C2048%5D%2C%5B2049%2C8192%5D%5D%2C%22rel%22%3Atrue%7D) |
| **`gcd`** | ÷ `v4-1125opt` | **1.009x** | **1.006x** | 1.006x | 1.001x | **1.009x** (`48..64: 1.018x`) | **1.013x** | 1.002x | 0.999x | 0.997x | [view](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22gcd%3Alibsbn%3Av4-1127opt%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22gcd%3Alibsbn%3Av4-1125opt%22%7D%2C%7B%22k%22%3A%22gcd%3Agmp/mpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C1%5D%2C%5B2%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C128%5D%2C%5B129%2C384%5D%2C%5B385%2C2048%5D%2C%5B2049%2C8192%5D%5D%2C%22rel%22%3Atrue%7D) |

> **注（`invmod` 在 `2..2` 与 `24..112` 分段说明）**：
> - `invmod` 细粒度对比 `v4-1126mod / v4-1127opt` 在 `24..33` = **`1.118x`**（对 GMP 达 `1.000x`，`n = 29..33` 起反超 GMP 达 `1.007x..1.017x`）、`34..47` = **`1.155x`**（对 GMP **`1.501x`**）、`48..64` = **`1.151x`**（对 GMP **`1.712x`**）、`65..112` = **`1.112x`**（对 GMP **`1.786x`**）。
> - `\* invmod(2..2)` 在 `bh` 极小输入池（分支预测器完全记忆模式）下因去掉投机分支从 `~134 ns` 调整为 `~190 ns`（对 `1126mod` `0.704x`，仍快于 GMP **`1.258x`** 与 FLINT **`1.275x`**），而冷态随机输入从 `700.4 ns` 大幅降至 `226.1 ns`（**3.10x 加速**，达 GMP **`2.133x`**）。

## 3. 冷/热态 TAGE 对拍探针（CPU 3，vs GMP `mpz_*`，全部输出 100% 一致）

| 运算 / 尺寸 | 热态 `nin=16` (`v4` vs GMP) | 冷态 `nin=1024/4096` 优化前 | 冷态 `nin=1024/4096` 优化后 (`v4` vs GMP) |
| --- | ---: | ---: | ---: |
| `powmod(2, rand_lz=0)` | **918.8 ns** vs 1066.2 ns (**1.160x**) | 1315.5 ns | **981.0 ns** vs 1449.6 ns (**1.478x**) |
| `powmod(2, rand_lz=1)` | **913.6 ns** vs 1004.1 ns (**1.099x**) | — | **980.4 ns** vs 1044.2 ns (**1.065x**) |
| `invmod(2)` | **189.8 ns** vs 251.9 ns (**1.327x**) | 700.4 ns (`0.257x`) | **226.1 ns** vs 482.1 ns (**2.133x**) |
| `invmod(32)` | **4677.3 ns** vs 4783.5 ns (**1.023x**) | — | **5260.1 ns** vs 8768.4 ns (**1.667x**) |
| `jacobi(1)` / `kronecker(1)` | 60.8 ns / 60.4 ns vs 34.0 ns | 222 ns (`0.58x`) | **63.6 ns / 63.7 ns** vs 132.0 ns (**2.074x**) |
| `jacobi(2)` / `kronecker(2)` | 120.6 ns / 120.8 ns vs 83.2 ns | 518.0 ns (`0.558x`) | **231.0 ns / 230.8 ns** vs 290.5 ns (**1.258x**) |
| `gcd(24)` | — | — | **3406.8 ns** vs 5828.2 ns (**1.711x**) |

## 4. 静态检查与单元测试验证（均在最终修改后通过）

- **静态检查**：`tools/check_layout.py --strict`（`0` 违规）、`tools/abort_points.py --check`（OK）、`tools/implementations.py --check`（OK）。
- **Gate 测试**：
  - 最终编辑后（`native`）：`mod_nt_gate`（2,656）、`mont_gate`（838）、`gcd_leaf_gate`（391,956）、`gcd_gate`（3,393）、`gcdext_gate`（11,539）、`jacobi_gate`（38,274）、`stack_gate`（811）、`worker_stack_gate`（1,480）、`query_gate`（1,000）、`limits_gate`（245）、`alias_gate`（62）——全部 `0 failures`。
  - 最终编辑后（`checked`）：`mod_nt_gate`（2,656）、`plan_once_gate`（127 checks，42 fresh calls `0` 重复 query，56 phases `0` 重复 sub-plan）——`0 failures`。
