# 2026-12-01 `src/poly/` 32-Granularity Specialized Small TFT/ITFT + `leaf8_half` (`v4-1201poly3`)

## 概述与改动摘要

针对 `L <= 512` 时 `rows.hpp` 因 `CR_BLK_MIN = 64` 向量阈值回退到未分块递归 radix-2 `tft_r`/`itft_r`，且 `leaf8` 把截断粒度限制在 64 元素导致的锯齿阶跃问题，在 [src/poly/avx512/ntt1d_p48.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/avx512/ntt1d_p48.cpp) 与 [src/poly/ops.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/ops.cpp) 中完成以下优化（零改动 `src/core/ntt48/`）：

1. **半块 32 元素叶核 `leaf8_half_fwd` / `leaf8_half_inv`**（0 ZMM 溢写）：
   - 将 4 个 slot × 8 系数成对打包进 4 个 ZMM（`[c_lo(0..3) | c_hi(0..3)]`），以精确 6 次蝶形与 4 次 `redc1` 逐点乘（恰好为完整 `leaf8` 的一半、零浪费 lane）同时加速 `L = 32` 满长度 NTT 及所有 `L ≡ 32 (mod 64)` 的 TFT 尾块。
2. **32 元素粒度特化小长度 TFT/ITFT 内核**（`p48_tft_round_len` 对 `65..512` 按 32 对齐，覆盖 `L = 96, 160, 192, 224, 288, 320, 352, 384, 416, 448, 480`）：
   - **`L = 96`（`small_tft_16_12` / `small_itft_16_12`）**：利用根节点 `w[0] == 1` 消除顶层乘法、零输入 `lin` 静态裁剪、非归一化 `m8_inv` + `inv4` 与融合输出缩放；
   - **`L = 160, 192, 224`（`small_tft_32<20/24/28>` / `small_itft_32<20/24/28>`）**：radix-4 列通道（根节点仅 1 次 `b52`/列，`small_tft_32` 全 0 ZMM 溢写）+ 非归一化 `m8_inv` + 顶层融合 `inv8_r52 * extra_scale` 输出（`L = 192` ITFT 总 `b52` 从旧版 ~170 降至 68，甚至低于 `L = 256` 的 112）；
   - **`L = 288..480`（`small_tft_64` / `small_itft_64`）**：直接调用 Harvey radix-8 `colpass_fwd` / `colpass_inv` 绕过 `CR_BLK_MIN = 64`，搭配非归一化 `m8_inv`（省去 `kf × 8` 次 `scale_vec`）与半块 `inv4` 尾部回收；
   - 全部特化核标记 `[[gnu::noinline]]` 避免分发器内联溢写（`p48_tft_forward` 0 溢写、`p48_tft_inverse` 从 4215 行 / 243 溢写降至 304 行 / 12 溢写）。
3. **重拟合二维分派模型**（[src/poly/ops.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/ops.cpp#L109-L124)）：
   - 新特化 TFT 每点成本系数从旧版 `2.22x`（相对满长度 2 次幂 NTT）骤降至 **`0.825x`**（单点反而比 2 次幂 NTT 更快）；
   - 修复 `is_mulmid` 不走 TFT 的边界判定，180 个二维标定点平均 regret 仅 **`0.092%`**。

## 门禁与审计

- [tests/gate/poly_gate.cpp](file:///home/dev/bigint/libsbn_v4/tests/gate/poly_gate.cpp) 新增 `test_small_tft_kernels` 覆盖全部 14 个新特化长度（`L = 32, 96, 160, 192, 224, 288..480, 512, 576`）的方阵、非对称（`lin > N/2`）、尾掩码与平方路径；`native`（0.11s）、`checked`（0.11s）、`asan`（0.51s）均 **16,029 checks, 0 failures**。
- `tools/build.py audit` & `check_layout.py --strict`：**0 violations, `audit: ok`**；`code = 5a58b2664c91b95b`。

## `bh` 基准对比结果（`fresh`, `perfrun-v3`, pinned 4.55 GHz）

### 1. 相对上版（`v4-1201poly2 / v4-1201poly3`；`poly_mul_64` 为 `v4-1130poly / v4-1201poly3`）

| 操作 | 4..7 | 8..15 | 16..31 | 32..63 | 64..127 | 128..255 | 256..511 | 512..1023 | 1024..2047 | 2048..4095 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `poly_mul_64` | 0.97x | 1.02x | 1.03x | **1.08x** | **1.26x** | **1.13x** | 1.00x | 1.00x | 1.00x | 1.00x |
| `poly_mul_256` | 1.00x | 1.00x | 1.00x | 1.00x | **1.04x** | **1.10x** | 1.01x | 1.01x | 1.00x | 1.00x |
| `poly_mul_512` | 0.99x | 0.99x | 1.00x | 1.00x | **1.16x** | **1.10x** | 1.00x | 1.00x | 1.00x | 1.00x |
| `poly_mul_1024` | 1.00x | 1.00x | 0.99x | **1.04x** | **1.16x** | **1.09x** | 1.00x | 1.00x | 1.02x | — |
| `poly_roots_512` | 1.00x | 1.00x | 0.99x | 0.99x | 1.00x | **1.03x** | **1.05x** | **1.04x** | **1.04x** | — |
| `poly_eval_512` | 1.01x | 1.01x | 1.01x | 1.00x | **1.02x** | 1.01x | 1.01x | 1.01x | 1.01x | — |
| `poly_eval_precomp_512` | 1.00x | 1.00x | 1.00x | 1.01x | **1.03x** | **1.02x** | 1.00x | 1.00x | 1.00x | — |

逐点峰值提速：`poly_mul_512` 在 `x=76 (wk=160)` 达 **1.35x**、`x=83..91 (wk=192)` 达 **1.27x–1.28x**、`x=140..152 (wk=288..320)` 达 **1.17x–1.19x**；`x=64..256` 全区间 `ns/coeff` 从锯齿 `204..286 ns/c` 压平为极平滑的 **`203..225 ns/c`**。`poly_mul_1024` 在 `x=35..45 (wk=96)` 达 **1.08x–1.09x**、`x=70..76 (wk=160)` 达 **1.34x–1.35x**、`x=83..91 (wk=192)` 达 **1.25x–1.27x**、`x=140..152` 达 **1.16x–1.19x**。

### 2. 相对 `FLINT 3.7`（`flint:3.7.0-dev-gmpzen3 / libsbn:v4-1201poly3`）

| 操作 | 4..7 | 8..15 | 16..31 | 32..63 | 64..127 | 128..255 | 256..511 | 512..1023 | 1024..2047 | 2048..4095 | `bh` 页面链接 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `poly_mul_64` | 0.99x | 0.77x | 0.77x | **1.70x** | **2.36x** | **2.26x** | **1.70x** | **1.68x** | **1.65x** | **1.70x** | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_64%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_64%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_64%3Alibsbn%3Av4-1201poly3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_mul_256` | **3.18x** | **4.02x** | **4.16x** | **4.08x** | **3.56x** | **3.40x** | **3.33x** | **3.52x** | **3.48x** | **3.55x** | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_256%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1201poly2%22%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1201poly3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_mul_512` | **3.08x** | **4.01x** | **4.06x** | **3.98x** | **3.61x** | **3.59x** | **3.50x** | **3.57x** | **3.45x** | **3.72x** | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1201poly2%22%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1201poly3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_mul_1024` | **1.98x** | **2.65x** | **2.95x** | **3.02x** | **3.41x** | **3.44x** | **3.32x** | **3.31x** | **3.56x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_1024%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1201poly2%22%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1201poly3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_roots_512` | **1.37x** | **1.93x** | **2.31x** | **3.48x** | **4.00x** | **3.88x** | **3.83x** | **3.79x** | **4.02x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_roots_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_roots_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_roots_512%3Alibsbn%3Av4-1201poly2%22%7D%2C%7B%22k%22%3A%22poly_roots_512%3Alibsbn%3Av4-1201poly3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_eval_512` | **2.00x** | **2.43x** | **2.67x** | **2.13x** | **2.67x** | **3.30x** | **3.92x** | **4.50x** | **4.87x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_eval_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_eval_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_eval_512%3Alibsbn%3Av4-1201poly2%22%7D%2C%7B%22k%22%3A%22poly_eval_512%3Alibsbn%3Av4-1201poly3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_eval_precomp_512` | **2.51x** | **2.30x** | **2.15x** | **2.86x** | **3.62x** | **4.70x** | **5.64x** | **6.57x** | **7.14x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_eval_precomp_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_eval_precomp_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_eval_precomp_512%3Alibsbn%3Av4-1201poly2%22%7D%2C%7B%22k%22%3A%22poly_eval_precomp_512%3Alibsbn%3Av4-1201poly3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
