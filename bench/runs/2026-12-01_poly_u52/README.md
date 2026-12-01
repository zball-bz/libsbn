# 2026-12-01 `src/poly/` Bucketed `u52x8` Planar Convolution + 2D Dispatch (`v4-1201poly2`)

## 概述与改动摘要

本次在 `v4-1130poly` 基础上引入**编译期分桶 `u52x8` 纵向平面卷积引擎**（`Db ∈ {3,4,5,6,8,10}` 零溢写 Schoolbook + `Db ∈ {12,14,16,18,20}` 线性摊销 Limb-Karatsuba + 向量化延迟 REDC）以及**低维可解析的二维分派模型**：

1. **编译期分桶消除模数维爆炸**（[src/poly/ntt_port.hpp](file:///home/dev/bigint/libsbn_v4/src/poly/ntt_port.hpp), [src/poly/avx512/crt_ifma.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/avx512/crt_ifma.cpp)）：
   - 将奇数模数 $65 \sim 1038\text{ bit}$ 映射到 11 个编译期桶 $D_b \in \{3,4,5,6,8,10,12,14,16,18,20\}$（每个桶预留 $\ge 2\text{ bit}$ 延迟归约余量）。
   - `u52_acc_block8<BK>`（$BK \in \{3..10\}$）独立不内联并在桶间复用；每轮 $i$ 预先将 $B$ 的 $BK$ 个向量提升加载一次（$BK \ge 9$ 采用双半块分块以将峰值 ZMM 占用控制在 $\le 26$），经 `llvm-objdump` 验证全系列 $BK=3..10$ 实现 **0 ZMM 溢写、0 GPR 溢写、每 $i$ 精确 $BK$ 次 `vmovdqu64`**（较旧实现 $BK=10$ 的 173 次 `vmovdqu64` 与 86 次栈引用降低 >17x 访存，带来 512b/1024b **+45%~+63%** 端到端加速）。
   - `u52_redc_vec_exact<D>` 在 $D \ge 12$ 使用 $D+1$ 循环寄存器窗口，全 11 桶 **0 ZMM 溢写**，配合内联单次 `csub(N)` 快路径与精确位移 `u52_csub_shiftN` 慢路径。
   - `poly_mod_ctx::u52` 在 `poly_ctx_init` 一次性预计算模数 52-bit 切片与变换因子 $2^E \bmod N$（同时覆盖标准域与 Montgomery 域），运行时零预计算开销、零堆分配、零 TLS。
   - 原生支持任意窗口 `[c_lo, c_lo + out_len)` 且支持输出与输入别名，统一覆盖 `poly_mul`、`poly_mulmid` 与 `poly_inv_series` Newton 低半截断乘法。

2. **两阶段高效标定与二维分派模型**（[src/poly/ops.cpp](file:///home/dev/bigint/libsbn_v4/src/poly/ops.cpp#L70-L119)）：
   - **Stage 1（离线低维标定，~4 秒）**：直接链接生产静态库 `libsbn4.a` 实测 11 桶 × 17 形状（方阵 + 非平衡 `8x64`/`16x128`/`32x128` + `mulmid`）共 180 个有效对比点。将模数轴坍缩为 11 个桶吞吐标量 `u52_bucket_iter_ns(Db)` + 2 个全局 REDC/打包系数（`u52` 拟合 RMS = **2.92%**），将形状轴 `(na, nb, is_mulmid)` 通过精确解析迭代数 `iters` 与 CRT-NTT 物理模型（显式包含 64 对齐 TFT 阶跃倍率与独立于 $m$ 的最终归约项，CRT 拟合 RMS = **2.87%**）对比；180 点平均 regret 仅 **0.11%**。
   - **Stage 2（`bh` 定向验证，7 specs）**：复用 `v4-1130poly` 与 `FLINT 3.7` 既有基线，仅重测受影响的 7 个操作（跳过未改动的 `poly_mul_64` 与 `poly_mul_2048`），全部 `hygiene: ok`，无 `cond_differs`。

## 门禁与审计

- `poly_gate`（含全部 11 桶最小 headroom 边界 `154..1024 bit`、标准/Montgomery 域、别名、`mulmid`、`inv_series`）：`native`（0.11s）、`checked`（0.11s）、`asan`（0.47s）均 **15,630 checks, 0 failures**。
- `tools/build.py audit` & `tools/check_layout.py --strict`：**0 violations, `audit: ok`**。
- 构建指纹：`code = 9e788aaf77660913`（中间迭代 `v4-1201poly` 为修复 `u52_acc_block8` 溢写与重拟合前的对照版）。

## `bh` 基准对比结果（`fresh`, `perfrun-v3`, pinned 4.55 GHz）

### 1. 相对上版 `v4-1130poly`（`v4-1130poly / v4-1201poly2`，`>1.0x` 表示 `v4-1201poly2` 更快）

| 操作 | 4..7 | 8..15 | 16..31 | 32..63 | 64..127 | 128..255 | 256..511 | 512..1023 | 1024..2047 | 2048..4095 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `poly_mul_256` | **1.97x** | **3.18x** | **2.96x** | **1.67x** | **1.15x** | 0.98x | 0.99x | 1.00x | 1.00x | 1.01x |
| `poly_mul_512` | **2.10x** | **3.15x** | **2.21x** | **1.26x** | **1.02x** | 1.00x | 1.00x | 0.99x | 1.00x | 1.01x |
| `poly_mul_1024` | **1.92x** | **2.05x** | **1.34x** | 1.00x | 0.98x | 0.98x | 0.99x | 0.99x | 0.97x | — |
| `poly_inv_512` | 1.00x | **1.08x** | **2.26x** | **2.37x** | **1.73x** | **1.30x** | **1.14x** | **1.06x** | **1.04x** | — |
| `poly_roots_512` | 1.00x | 1.00x | **1.60x** | **2.26x** | **2.16x** | **1.82x** | **1.56x** | **1.46x** | **1.40x** | — |
| `poly_eval_512` | 0.99x | 0.99x | 0.99x | **1.54x** | **1.58x** | **1.45x** | **1.36x** | **1.30x** | **1.29x** | — |
| `poly_eval_precomp_512` | 1.01x | 1.01x | **1.21x** | **1.56x** | **1.44x** | **1.37x** | **1.31x** | **1.28x** | **1.28x** | — |

逐点 `--per-k` 验证显示 `poly_mul_256`、`poly_mul_512`、`poly_mul_1024` 全区间 **0 个回退凹陷（`< 0.96x`）**，并精准吃满 CRT-NTT 在 `work_len = 64 -> 128 -> 192(TFT)` 处的锯齿阶跃（例如 `poly_mul_512` 在 `x=70` TFT 阶跃点自动切回 `u52x8` 实现 `1.12x`，`x=59/64` 与 `x>=83` 切至 CRT-NTT）。

### 2. 相对 `FLINT 3.7`（`flint:3.7.0-dev-gmpzen3 / libsbn:v4-1201poly2`）

| 操作 | 4..7 | 8..15 | 16..31 | 32..63 | 64..127 | 128..255 | 256..511 | 512..1023 | 1024..2047 | 2048..4095 | `bh` 页面链接 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `poly_mul_256` | **3.18x** | **4.02x** | **4.16x** | **4.08x** | **3.42x** | **3.08x** | **3.30x** | **3.50x** | **3.48x** | **3.57x** | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_256%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_256%3Alibsbn%3Av4-1201poly2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_mul_512` | **3.12x** | **4.03x** | **4.06x** | **3.98x** | **3.11x** | **3.28x** | **3.50x** | **3.56x** | **3.43x** | **3.71x** | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_512%3Alibsbn%3Av4-1201poly2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_mul_1024` | **1.98x** | **2.65x** | **2.97x** | **2.91x** | **2.94x** | **3.15x** | **3.32x** | **3.31x** | **3.50x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_mul_1024%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_mul_1024%3Alibsbn%3Av4-1201poly2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_inv_512` | 1.04x | **1.24x** | **2.21x** | **3.72x** | **4.60x** | **4.11x** | **3.92x** | **3.93x** | **4.68x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_inv_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_inv_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_inv_512%3Alibsbn%3Av4-1201poly2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_roots_512` | **1.37x** | **1.93x** | **2.33x** | **3.51x** | **4.00x** | **3.79x** | **3.63x** | **3.64x** | **3.86x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_roots_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_roots_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_roots_512%3Alibsbn%3Av4-1201poly2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_eval_512` | **1.98x** | **2.41x** | **2.66x** | **2.13x** | **2.63x** | **3.26x** | **3.88x** | **4.47x** | **4.82x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_eval_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_eval_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_eval_512%3Alibsbn%3Av4-1201poly2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
| `poly_eval_precomp_512` | **2.50x** | **2.30x** | **2.15x** | **2.85x** | **3.51x** | **4.62x** | **5.63x** | **6.57x** | **7.12x** | — | [bh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22poly_eval_precomp_512%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%2C%7B%22k%22%3A%22poly_eval_precomp_512%3Alibsbn%3Av4-1130poly%22%7D%2C%7B%22k%22%3A%22poly_eval_precomp_512%3Alibsbn%3Av4-1201poly2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Afalse%7D) |
