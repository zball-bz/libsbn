# 高半乘积：0 ≤ ⌊A·B / 2^(64n)⌋ − r ≤ 1

入口 `sbn4::core::mulhigh`（`src/core/u52.hpp`），从 libsbn v3-u52 移植（`docs/design/fp-port.md`）。它是整数层和 fp 内核
共用的那一份高半乘积（契约 03）。n 个 limb 的 A、B（平方时 B = A），结果 n 个 limb 的 r，满足
0 ≤ ⌊A·B / B^n⌋ − r ≤ 1，B = 2⁶⁴；用 `spec/entries.json` 的写法是 r = ⌊A·B / B^n⌋ + c，c ∈ [−1, 0]。

## 1. 标量内核（n ≤ 4 内联，乘积到 14、平方到 20 的生成体）

`tools/generate_high_half.py`（`src/core/x86_64/gen/mulhigh_l0.hpp`、`src/core/x86_64/high_fixed.S`）。

保留的项：所有 a_i b_j，i + j ≥ n − 1；再加 i + j = n − 2 的每个乘积的高 limb（进到第 n − 1 列）。保留的和 S 是精确的。

丢掉的部分（n ≥ 2）：第 k ≤ n − 3 列有 k + 1 个乘积，每个 ≤ (B − 1)²，合起来是精确的几何和

  (B − 1)² Σ_{k=0}^{n−3} (k + 1) B^k = (n − 2) B^(n−1) − (n − 1) B^(n−2) + 1；

第 n − 2 列丢掉的 n − 1 个低 limb 最多再加 (n − 1)(B − 1) B^(n−2)。总的省略量

  E ≤ (2n − 3) B^(n−1) − 2(n − 1) B^(n−2) + 1 < B^n。

于是 A·B − B^n < S ≤ A·B，r = ⌊S / B^n⌋ 是精确的高半或少 1。n = 1 是精确的 mulhi。平方保留同样的项，所以任何两个内核
对相等的值给出相同的字。

## 2. u52 内核（其余的 n）

`src/core/u52/avx512/mulhigh.hpp`。数字基 β = 2⁵²，q = 64n = 52t + s（0 ≤ s < 52）。内核保留所有数字乘积 a_i b_j，i + j ≥ K，
以及 i + j = K − 1 的每个乘积的高半（落在第 K 列）；保留的和 S 是精确的。和标量内核同样的几何和（n − 1 换成 K）给出

  E ≤ (2K − 1) β^K − 2K β^(K−1) + 1 < (2K − 1) 2^(52K)。

- K = t 时，2t − 1 ≤ 2^s 就有 E < 2^q；
- K = t − 1 时总有 E < 2^q：(2t − 3) 2^(52t−52) < 2^q。

`u52_high_column(n)` 按这个整数不等式选 K。于是 A·B − 2^q < S ≤ A·B，r = ⌊S / 2^q⌋。分块内核（`u52_blocks_high`）、平方的
块对角内核（`fixed::sqr_blocks_high`）和 17..24 个数字的窗口行（`fixed::mul_rows_window_high`）都只少算第 K 列以下的项，
它们的列和（从而字）相同。

数字通道的上界：u52 内核对整个 d × d 的数字方阵按输出向量累加，不递归（乘积的 `mul_u52` 只在 112 个数字以下用分块内核，
往上是 Karatsuba / Toom）。一个输出通道最多收到 d 个低半和 d 个高半，每个 < 2⁵²（d ≥ 56 的路径高半先单独累加，收割前加回
同一个通道），所以要 2d · 2⁵² ≤ 2⁶⁴，即 d ≤ 2048 个数字（n ≤ 1664）。入口的范围是 n ≤ 1024（`mulhigh_max`，d ≤ 1261），
fp 内核要到 512。v3-u52 只验到 n 234；v4 的门禁（`tests/gate/mulhigh_gate.cpp`）验到 1024。

## 3. 门禁

`tests/gate/mulhigh_gate.cpp`：n 1..300 每个 n，再按 1/16 倍频程到 1024；随机、全 1（省略量最大）、稀疏三种数字；乘积和平方；
用参照整数乘法算出 ⌊A·B / B^n⌋，查 r 等于它或少 1；输出不越界、输入不变、两次相同、不分配、栈在声明的上界内。
