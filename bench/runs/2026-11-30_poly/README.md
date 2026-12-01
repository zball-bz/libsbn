# 2026-11-30 Modular Univariate Polynomial (`src/poly/`, `v4-1130poly`) vs FLINT 3.7

## 1. 目标与测试条件

在 $(\mathbb{Z}/N\mathbb{Z})[x]$（任意奇数模数 $N \ge 2$，含合数与素数）上新建零堆分配、零 TLS 的一元模多项式库 [`src/poly/`](../../../src/poly/) + [`src/api/poly.hpp`](../../../src/api/poly.hpp)，并以 FLINT `3.7.0-dev-gmpzen3`（64-bit 用 `nmod_poly_mul`，多字用 `fmpz_mod_poly_*`）在 `bh` 中建立同类可比基线。

- **版本**：`libsbn:v4-1130poly`（`libsbn4.a` code `2f8666a873673209`）vs `flint:3.7.0-dev-gmpzen3`
- **硬件与条件**：`dev-nucboxevox2`（Zen 5 AVX-512 IFMA），`fresh`，`perfrun-v3`（CPU 3 锁频 4.55 GHz），8 份随机链接布局（`.L1`–`.L8`），`point_procs = 3`，无 `cond_differs`
- **正确性校验**：`oracle = residue`（独立 `sbn4::mul` / `sbn4::divrem` Freivalds / Horner 数学认证，零 FLINT oracle）；`v4.*` 全部 `allocation_free = true`
- **门禁与审计**：`poly_gate` 在 `native` / `checked` / `asan` 全部通过（14,486 checks, 0 failures），`tools/build.py audit` 0 违规

## 2. 架构与关键优化摘要

1. **粗粒度可扩展 NTT 端口（`ntt_port`）**：
   - 统一抽象批量 multi-mod、1D NTT/TFT/ITFT、频域点乘（支持 `mulmid` / 牛顿求逆 / 双子合并复用频谱）与 explicit CRT 重构；后端支持 64 素数 `p48` 家族（AVX-512 IFMA `p48_ifma` + 标量回退 `p48_portable`），未来接入 `ntt62` / `fmannt48` 时高层算法无需改写。
2. **四层乘法路由与低阶防断崖**：
   - `T0`（64b）：1-limb 标量 schoolbook / Karatsuba；
   - `T1`（$2 \le nm \le 16$ 小阶）：ADX 延迟 REDC 标量 schoolbook / Karatsuba（绕开 AoS↔planar 转换开销）；
   - `T2`（主流 CRT-NTT/TFT）：`p48` 64 素数家族 + 2-bit 紧凑松弛（64b 仅需 3 素数）+ 10-digit **零 ZMM 溢写** GEMM 内核（`crt_gemm_strip<T, DoQ, Full8>` 经 `llvm-objdump` 验证循环体 0 栈溢写）+ `nm == 1` 流式 AVX-512 路径；
   - `T3`（大模数 $N$ 超出 64 素数范围，如 2048-bit）：Harvey KS2（奇偶交错两路 Kronecker 打包）与防溢出 KS1 回退。
3. **ECM / EECM Stage 2 复合算子**：
   - **幂级数求逆 `poly_inv_series`**：小阶延迟 REDC 基例 + 频域融合牛顿步 `crt_ntt_inv_step`（共享 `multi_mod(g)` 与 `forward(g)`，只对高 $d$ 项执行 `explicit_crt`）；
   - **根乘积与乘积树 `poly_product_roots` / `poly_product_tree_build`**：底层叶节点 `count <= 16` 走 Mont 域直接乘法，`count >= 32` 走 `ring8_wide` 8 路并行批量展开，树根预存倒数 `inv_root`；
   - **多点求值 `poly_eval_multipoint` / `poly_eval_multipoint_tree`**：小规模走 Mont 域直接 Horner，大规模走 Bostan–Lecerf–Schost（BLS）自顶向下中积树遍历，并以 `poly_mulmid_pair` 共享父节点一次 `multi_mod + forward`。

## 3. `bh cmp` 加速比汇总（`FLINT 3.7 / v4-1130poly`，`> 1.00x` 表示 `v4` 更快）

### 3.1 多项式乘法（不同模数位宽）

| 运算（对比 FLINT 接口） | 4..7 | 8..15 | 16..31 | 32..63 | 64..127 | 128..255 | 256..511 | 512..1023 | 1024..2047 | 2048..4095 | 4096..8191 | `bh` 对比页 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `poly_mul_64` (`nmod_poly_mul`) | **1.02x** | 0.75x | 0.75x | **1.58x** | **1.87x** | **2.00x** | **1.71x** | **1.69x** | **1.66x** | **1.71x** | **1.54x** | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_64%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_mul_64%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |
| `poly_mul_256` (`fmpz_mod_poly_mul`) | **1.62x** | **1.26x** | **1.41x** | **2.44x** | **2.98x** | **3.13x** | **3.34x** | **3.51x** | **3.47x** | **3.54x** | — | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_256%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |
| `poly_mul_512` (`fmpz_mod_poly_mul`) | **1.49x** | **1.28x** | **1.84x** | **3.16x** | **3.05x** | **3.28x** | **3.52x** | **3.59x** | **3.44x** | **3.69x** | — | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_512%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |
| `poly_mul_1024` (`fmpz_mod_poly_mul`) | **1.03x** | **1.29x** | **2.22x** | **2.89x** | **3.00x** | **3.21x** | **3.34x** | **3.34x** | **3.62x** | — | — | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_1024%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |
| `poly_mul_2048` (Harvey KS2 vs FLINT) | **1.53x** | **1.91x** | **2.43x** | **2.45x** | **2.42x** | **2.40x** | **2.37x** | **2.39x** | — | — | — | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_2048%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_mul_2048%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |

### 3.2 ECM / EECM Stage 2 复合运算（512-bit 模数）

| 运算（对比 FLINT 接口） | 4..7 | 8..15 | 16..31 | 32..63 | 64..127 | 128..255 | 256..511 | 512..1023 | 1024..2047 | `bh` 对比页 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `poly_inv_512` (`inv_series`) | **1.04x** | **1.15x** | 0.98x | **1.57x** | **2.66x** | **3.17x** | **3.45x** | **3.69x** | **4.50x** | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_inv_512%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_inv_512%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |
| `poly_roots_512` (`product_roots`) | **1.37x** | **1.93x** | **1.45x** | **1.56x** | **1.86x** | **2.08x** | **2.33x** | **2.49x** | **2.77x** | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_roots_512%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_roots_512%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |
| `poly_eval_512` (`evaluate_fmpz_vec`) | **2.00x** | **2.43x** | **2.68x** | **1.38x** | **1.66x** | **2.25x** | **2.86x** | **3.43x** | **3.72x** | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_eval_512%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_eval_512%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |
| `poly_eval_precomp_512` (`evaluate_fast_precomp`) | **2.49x** | **2.27x** | **1.78x** | **1.82x** | **2.44x** | **3.37x** | **4.29x** | **5.14x** | **5.57x** | [查看曲线](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_eval_precomp_512%3Aflint%3A3.7.0-dev-gmpzen3%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22poly_eval_precomp_512%3Alibsbn%3Av4-1130poly%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D) |

## 4. 观察与后续可挖空间

- **全区间碾压多字 `fmpz_mod_poly`**：256/512/1024/2048-bit 乘法全区间 **1.03x–3.69x**，无任何低阶断崖；512-bit 幂级数求逆在 `len = 1024` 达 **4.50x**，预建树多点求值达 **5.57x**（`2.23 ms` vs FLINT `12.41 ms`）。
- **64-bit `nmod_poly_mul`**：`len >= 32` 凭借 3-素数 AVX-512 IFMA CRT-NTT + TFT 领先 **1.54x–2.00x**；仅在 `len = 8..31`（FLINT 走手写 `nmod_poly_mul_KS` 位打包单次 `mpn_mul_n`）略慢（0.75x），后续若需要可针对 `nm == 1` 的 `len = 8..28` 补一条轻量 KS1 路径直接反超。
- **驱动清理**：已归档全部 9 份驱动身份 JSON 至 [`drivers/`](drivers/)，并清理 `build/native/bench/perf_poly_v4*` 可执行二进制。
