# 2026-12-01 `src/poly/` 向量化 CRT 引擎（单字 Montgomery Explicit-CRT + 幂表分块 Multi-Mod）（`v4-1201poly4`）

## 概述与改动摘要

针对此前 `n = 512` CRT-NTT 乘法中 CRT 层（`p48_multi_mod` + `p48_explicit_crt`）占总耗时 **59%–67%** 的核心瓶颈（逐系数标量 `ring.reduce_n_plus_1` / `div_2by1` + 标量 `limbs_to_u52_1`/`u52_to_limbs_1` 转置 + 4 路 Horner 归约 + 2 次幂素数流步长导致的 L1D 组相联冲突），在 [src/poly/avx512/crt_ifma.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/avx512/crt_ifma.cpp) 与 [src/poly/ops.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/ops.cpp) 中完成以下优化：

1. **全向量化单字 52-bit Montgomery Explicit-CRT**（覆盖所有奇数模数 `nm >= 2, D <= 32`，零标量除法）：
   - 在 `p48_crt_init` 中预乘缩放因子 $\alpha'_r = 2^{52}\alpha_r \bmod N$、$\mu'_{\text{neg}} = 2^{52}\mu_{\text{neg}} \bmod N$，并预存 `n_u52`、`n2_u52`（$2N$）、`n4_u52`（$4N$）与 `n0inv`（$-N^{-1} \bmod 2^{52}$）；
   - 重构和 $S' = \sum u_r \alpha'_r + q \mu'_{\text{neg}} \equiv 2^{52} x \pmod N$ 只需做 **1 轮 52-bit 向量化 Montgomery REDC** $T = (S' + q_0 N) / 2^{52} < (1 + m/16)N$，随后 1–3 次内联 `{1to8}` 广播无分支条件减法 `u52_csub_scalar`（$m \le 15$ 仅需 1 次 `csub(N)`，$m \le 47$ 需 `csub(2N)+csub(N)`，$m \le 64$ 需 `csub(4N)+csub(2N)+csub(N)`）直接收敛到精确 $[0, N)$；
   - `D = 2..10` 走融合 `crt_explicit_mont_small<D>`（GEMM + 单字 REDC + `csub` + 向量化写回全程 0 寄存器重载），`D = 11..32` 走 `crt_gemm_strip<10>` + 0 溢写 `crt_redc1_general`；偶数模数保留 `ring.reduce_n_plus_1` 精确回退。
2. **L1 驻留 64 系数分块 + 4 素数打包延迟归约幂表 Multi-Mod**：
   - 在 `p48_crt_init` 中预计算 4 素数交错幂表 $w_{r,t} = 2^{52t} \bmod p_r$（`pow52_4`），`t = 0` 利用 $w=1$ 零乘初始化；
   - 每块 64 系数转成平面 `A[D][8]` 后，`crt_mmod_tile4<HiSplit>` 一次处理 2 向量 × 4 素数（16 路独立 IFMA 累加器），`D <= 15` 与 `D >= 16` 各自仅做 1 次最终归约（消除原 `fold_digit` + 4 路 Horner）；尾余素数 `crt_mmod_tile1` 按 4 向量展开（8 路独立累加器）完全掩盖 Zen 5 4 周期 IFMA 延迟。
3. **全宽度 AVX-512 AoS ↔ `u52x8` 向量化装载/解包 + 128B 素数流错峰步长**：
   - 针对高频区间 `nm ∈ {2, 3, 4}`（`128b / 192b / 256b`）提供零栈中转寄存器直连 `load/store_u52_vec8_nm2/3/4`；
   - 针对 `nm = 8`（`512b`）、`nm = 16`（`1024b`）及任意 `nm >= 5` 引入 24 指令自反 `transpose8x8_u64` 向量化装载/解包（`store_u52_vec8_nm8`、`load/store_u52_vec8_general`）；
   - 在 [src/poly/ops.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/ops.cpp) 中将 CRT-NTT 素数缓冲区步长由 `alloc_len`（2 次幂，4K 别名）调整为 `buf_stride = alloc_len + 16`（128 字节 / 2 条缓存行错峰），彻底消除 `m > 12` 时的 L1D 组相联冲突。
4. **二维分派模型重拟合**（[src/poly/ops.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/ops.cpp#L109-L125)）：
   - 标量除法项与线性偏置全部归零，收敛为 4 参数纯物理模型 `cost_crt = 0.03035 * D * np * (na + nb + out_len) + ntt_w * np * work_len * lg + 74.12 * np`（`ntt_w = 0.2010 / 0.2177`），186 个二维标定点平均 regret **`0.067%`**、p95 **`0.000%`**。

## 门禁与审计

- [tests/gate/poly_gate.cpp](file:///home/dev/bigint/libsbn_v4/tests/gate/poly_gate.cpp) 新增 `test_crt_vector_paths` 覆盖 `nm = 2/3/4/5/8/13/16/22`、`D = 2..26`（含 `D = 15/16` `HiSplit` 边界、`m >= 48` `csub4` 边界、奇/偶模数、标准/Montgomery 域与非 8 倍数尾部掩码）；`native`（0.11s）、`checked`（0.11s）、`asan`（0.51s）全部 **18,957 checks, 0 failures**。
- `tools/build.py audit` 与 `tools/check_layout.py --strict`：**0 violations, `audit: ok`**；`code = fc792a5e80e93169`。

## CRT 分阶段耗时实测（单核 `n = 512`, CRT-NTT 路径）

| 模宽 (`nm`, `D`, `m`) | 旧 `Multi-Mod` | 新 `Multi-Mod` | 提速 | 旧 `Explicit-CRT` | 新 `Explicit-CRT` | 提速 | 旧总耗时 | 新总耗时 | 端到端提速 | CRT 占比变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128b` (`2, 3, 6`) | 6.07 µs | **1.40 µs** | **4.35x** | 16.17 µs | **1.31 µs** | **12.32x** | 33.29 µs | **13.77 µs** | **2.42x** | 67.1% → **19.8%** |
| `192b` (`3, 4, 9`) | 8.40 µs | **2.38 µs** | **3.53x** | 17.14 µs | **2.17 µs** | **7.91x** | 42.63 µs | **21.41 µs** | **1.99x** | 60.9% → **22.0%** |
| `256b` (`4, 5, 11`) | 11.99 µs | **3.07 µs** | **3.91x** | 20.14 µs | **3.35 µs** | **6.01x** | 51.77 µs | **26.81 µs** | **1.93x** | 61.5% → **24.3%** |
| `512b` (`8, 10, 22`) | 30.01 µs | **8.71 µs** | **3.44x** | 29.34 µs | **11.38 µs** | **2.58x** | 100.41 µs | **62.13 µs** | **1.62x** | 58.8% → **32.0%** |
| `1024b` (`16, 20, 43`) | 78.71 µs | **31.69 µs** | **2.48x** | 61.90 µs | **37.26 µs** | **1.66x** | 224.45 µs | **155.99 µs** | **1.44x** | 62.3% → **44.7%** |

## `bh` 基准对比结果（`fresh`, `perfrun-v3`, pinned 4.55 GHz, `hygiene: ok`）

### 1. 相对上版（`v4-1201poly3 / v4-1201poly4`；`poly_inv_512` 为 `v4-1201poly2 / v4-1201poly4`）

| 操作 | 4..7 | 8..15 | 16..31 | 32..63 | 64..127 | 128..255 | 256..511 | 512..1023 | 1024..2047 | 2048..4095 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `poly_mul_256` | 1.00x | 1.00x | 1.00x | **1.16x** | **1.86x** | **1.88x** | **1.79x** | **1.79x** | **1.79x** | **1.85x** |
| `poly_mul_512` | 1.01x | 1.00x | 1.00x | **1.30x** | **1.62x** | **1.59x** | **1.54x** | **1.55x** | **1.59x** | **1.62x** |
| `poly_mul_1024` | 0.99x | 1.00x | **1.07x** | **1.41x** | **1.45x** | **1.43x** | **1.41x** | **1.47x** | **1.49x** | — |
| `poly_inv_512` | 0.98x | 1.06x | 1.02x | 1.01x | **1.04x** | **1.28x** | **1.40x** | **1.45x** | **1.57x** | — |
| `poly_roots_512` | 1.00x | 1.00x | 1.00x | 1.00x | 1.01x | **1.12x** | **1.20x** | **1.25x** | **1.28x** | — |
| `poly_eval_512` | 0.99x | 0.99x | 0.99x | **1.03x** | **1.08x** | **1.17x** | **1.22x** | **1.25x** | **1.27x** | — |
| `poly_eval_precomp_512` | 0.99x | 1.00x | 1.00x | **1.06x** | **1.11x** | **1.16x** | **1.20x** | **1.23x** | **1.25x** | — |

### 2. 相对 `FLINT 3.7`（`flint:3.7.0-dev-gmpzen3 / libsbn:v4-1201poly4`）

| 操作 | 4..7 | 8..15 | 16..31 | 32..63 | 64..127 | 128..255 | 256..511 | 512..1023 | 1024..2047 | 2048..4095 | `bh` 页面链接 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `poly_mul_256` | **3.18x** | **4.03x** | **4.17x** | **4.73x** | **6.63x** | **6.41x** | **5.97x** | **6.32x** | **6.21x** | **6.56x** | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_256%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1201poly3%22%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1201poly4%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_mul_512` | **3.11x** | **4.02x** | **4.06x** | **5.16x** | **5.83x** | **5.71x** | **5.41x** | **5.54x** | **5.49x** | **6.01x** | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1201poly3%22%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1201poly4%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_mul_1024` | **1.97x** | **2.65x** | **3.16x** | **4.27x** | **4.94x** | **4.92x** | **4.69x** | **4.86x** | **5.30x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_1024%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1201poly3%22%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1201poly4%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_inv_512` | 1.01x | **1.32x** | **2.26x** | **3.74x** | **4.76x** | **5.26x** | **5.48x** | **5.67x** | **7.34x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_inv_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_inv_512%3Alibsbn%3Av4-1201poly2%22%7D%2C%7B%22k%22%3A%22poly_inv_512%3Alibsbn%3Av4-1201poly4%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_roots_512` | **1.37x** | **1.92x** | **2.30x** | **3.48x** | **4.02x** | **4.36x** | **4.57x** | **4.72x** | **5.13x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_roots_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_roots_512%3Alibsbn%3Av4-1201poly3%22%7D%2C%7B%22k%22%3A%22poly_roots_512%3Alibsbn%3Av4-1201poly4%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_eval_512` | **1.99x** | **2.41x** | **2.66x** | **2.19x** | **2.89x** | **3.86x** | **4.77x** | **5.64x** | **6.19x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_eval_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_eval_512%3Alibsbn%3Av4-1201poly3%22%7D%2C%7B%22k%22%3A%22poly_eval_512%3Alibsbn%3Av4-1201poly4%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_eval_precomp_512` | **2.49x** | **2.29x** | **2.15x** | **3.03x** | **4.03x** | **5.46x** | **6.77x** | **8.08x** | **8.90x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_eval_precomp_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_eval_precomp_512%3Alibsbn%3Av4-1201poly3%22%7D%2C%7B%22k%22%3A%22poly_eval_precomp_512%3Alibsbn%3Av4-1201poly4%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
