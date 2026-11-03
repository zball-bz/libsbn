# fp mul / sqr：误差界和精确条件

内核：`src/fp/x86_64/mul.S`（`tools/generate_fp_mul.py`，从 libsbn v3-u52 移植，表扩到 k = 512）、`src/fp/mul_glue.cpp`；
高半乘积：`sbn4::core::mulhigh` 的各个内核（`docs/proofs/mulhigh.md`）；契约：`src/core/fp/kernel.hpp`、契约 04。

## 记号

a = (dA, ea, na)、b = (dB, eb, nb)，精确、规范、非零；|a·b| < B^(ea+eb)，B = 2⁶⁴。L2 = ⌊(leps − 2) / 64⌋，结果格点 L2，
k = ea + eb − L2 是格点 L2 以上、乘积顶以下的 limb 数。k ≤ 0：|a·b| < B^(ea+eb) ≤ 2^(64 L2) ≤ 2^(leps−2)，结果为零。
S 级接受 k ≤ 512（`mul_max_limbs`，契约 03：fp 内核 k ≤ 512 是主人定的范围）。sqr 是 b = a。

## 高半形状（min(na, nb) ≥ k）

取两数各自最高的 k 个 limb A'、B'（A' = ⌊|a| / B^(ea−k)⌋ 乘 B^(ea−k)，B' 同理）。截断误差：
|a| − A' < B^(ea−k)，|b| − B' < B^(eb−k)，A' < B^ea、B' < B^eb，所以

  0 ≤ |a b| − A' B' < A' B^(eb−k) + |b| B^(ea−k) < 2 B^(ea+eb−k) = 2 单位（单位 = B^L2）。

A' B' 的高半由 `mulhigh` 算：r = ⌊A'B' / B^k⌋ + c，c ∈ [−1, 0]，所以 r·B^L2 与 A'B' 差 < 2 单位。合起来 |误差| < 4 单位 =
2^(64 L2 + 2) ≤ 2^leps（64 L2 ≤ leps − 2）。z 是 k 个 limb，在格点 L2 上。

## 全乘积形状（m = min(na, nb) < k）

短的那个精确；长的那个截到最高 min(M, k) 个 limb（M = max(na, nb)），截断误差 < 1 单位（同上，只截一边：
|a b| − A' B < B^(ea+eb−k)）。两个窗口的乘积精确（`sbn4_fp_full`：基例或 u52），m + min(M, k) 个 limb，格点是两个窗口
格点之和（截断时在 L2 以下；M ≤ k 时它就是精确的乘积，格点可以在 L2 以上）。|误差| < 1 单位 < 2^leps。M ≤ k 时两个窗口都是整个操作数，结果精确。

## 最高 limb

两个规范窗口的乘积 ≥ B^(ka+kb−2)，所以它（或它的高半）的最高 limb 最多为零一次（保留的和包含两个最高 limb 的乘积）；为零时
n − 1、e − 1，不移位。高半形状在 k 很小、两个最高 limb 都很小时整个结果可以为零（误差仍 < 4 单位），这时返回 n = 0。

## 输出容量

高半形状 k，全乘积形状 ka + kb（ka = min(na, k)、kb = min(nb, k)）：`mul_need`。

## 精确条件（契约 04）

全乘积形状（min(na, nb) < k；na = nb = k 时走高半形状，不精确）并且 max(na, nb) ≤ k：两个窗口都是整个操作数，结果是精确的
乘积。`mul_exact`：k ≥ max(na, nb) 且 k > min(na, nb)。

## 栈

高半形状：u52 的高半乘积在栈上预留 40k + 256 字节（生成器对 k ≤ 512 检查过它装得下 `mulhigh_u52_scratch_bytes` 加 64 字节
对齐），标量的生成体只用红区；全乘积形状：`mul_u52` 的 `u52_scratch_bytes(ka, kb)`。声明：`spec/entries.json` 的常数 2048
加 `mul_stack_bytes(k)`（两者取大），门禁量。

## 门禁

`tests/gate/fp_gate.cpp`：k 1..64 每个、再按 1/16 倍频程到 512，加 234、235（v3-u52 表的尽头）、512；两种形状；随机、全 1、
稀疏；乘积和平方；精确值由参照整数乘法给出；checked 构建里 k > 512 的调用被断言拦下（契约 03 点名的那个漏洞）。
