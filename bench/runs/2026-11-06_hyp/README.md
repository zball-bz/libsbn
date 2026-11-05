# sinh、cosh、tanh、asinh、acosh、atanh（2026-11-06）

主人："Do 2 first, then 1, then do an optimization pass of multithreading performance of all those transcendental functions."
（1 = 双曲函数。）

证明：`docs/proofs/fp-hyp.md`。代码：`src/plan/fhyp.{hpp,cpp}`，大小 `src/core/fp/format.hpp`（`sinh_top` .. `atanh_top`），入口
`api/fp.hpp` 的 `fp::sinh` .. `fp::atanh`（各有带 exp 基的重载）。门：`tests/gate/fp_hyp_gate.cpp`（参照 `tests/support/hyp_checks.hpp`）。

## 1. 做法

各函数都是 exp、expm1、log、log1p 加一次除法或开方，中间量全为正、没有相消，每块经它自己的调用走（内联 S 核或它的计划）：
- sinh |x| = (E + E/(E + 1))/2，E = expm1 |x|；e^−|x| 落到网格以下时 exp/2；
- cosh |x| = (Y + 1/Y)/2，Y = exp |x|；1/Y 落到网格以下时不算；
- tanh |x| = E/(E + 2)，E = expm1(2|x|)；1 − tanh 落到网格以下时直接是 k 个 B − 1；
- asinh s = log1p(s + s²/(1 + √(1 + s²)))（s < 1），log(s + √(s² + 1))（s ≥ 1）；
- acosh x = log1p(t + √(t(t + 2)))（t = x − 1 < 1，t 是 x 单位以下的 limb），log(x + √(t(x + 1)))（t ≥ 1）；
- atanh s = log1p(2s/(1 − s))/2，1 − s 从 s 顶上的全一 limb 以下精确取。
相对的中间量 N = k + 3 个 limb，绝对的在 L2 − 2 上；除数、开方和乘法的操作数拟合到恰好 N 个 limb，每块的结果 limb 数拉进
k + 1 .. k + 4：执行的形状都是查询报过价的（fp 路线的帧需求不单调）。一次调用直接在帧里跑，某块空间不够时才算报价。

## 2. 实测（scratch 探针，钉频 4.55 GHz CPU 3，中位数；对自己的 exp、log1p）

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 600 | 1100 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sinh / exp | 8.98 | 5.55 | 4.00 | 2.61 | 1.84 | 1.56 | 1.35 | 1.22 | 1.16 | 1.25 | 1.10 | 1.07 |
| cosh / exp | 6.00 | 4.03 | 2.50 | 1.85 | 1.51 | 1.32 | 1.22 | 1.14 | 1.11 | 1.08 | 1.06 | 1.04 |
| tanh / exp | 9.00 | 5.79 | 3.50 | 2.38 | 1.70 | 1.47 | 1.30 | 1.20 | 1.17 | 1.22 | 1.16 | 1.06 |
| asinh / log1p | 3.57 | 3.22 | 2.62 | 2.77 | 2.02 | 1.33 | 1.51 | 1.41 | 1.33 | 1.29 | 1.21 | 1.13 |
| acosh / log1p | 2.86 | 2.44 | 2.31 | 2.29 | 1.75 | 1.36 | 1.44 | 1.28 | 1.21 | 1.23 | 1.13 | 1.12 |
| atanh / log1p | 3.14 | 2.78 | 2.39 | 2.72 | 2.02 | 1.25 | 1.32 | 1.26 | 1.19 | 1.15 | 1.10 | 1.06 |

（k 1–256 的前两行是一次调用不做报价以后的；k 1：exp 60、log1p 210 周期。）64 limb 以上和 exp/log 同量级；小 k 的倍数来自 k + 3 个
limb 的块（k = 1 时 exp 在 4 个 limb 上）和几次调用：要追上得写 S 层自己的定长核（还没做）。

## 3. 正确性

- 门 `fp_hyp_gate`（60211 项，0 失败，2.6 s；checked、ASan 通过）；全部 71 个门通过（库 1417a02a5ad5f99d）。
- 变异（`mutate.py`，结果 `mutate.txt`）：24 个，抓到 23 个（两个第一轮写成编译错误的换了写法重跑）。存活 1 个：tanh 的"直接 k 个
  B − 1"提前两个 limb：tanh > 1 − B^L2 时 k 个 B − 1 就是精确的下取整，等价（我的门槛保守）。

## 4. bh

（待测：CPU 3 上有桌面的 Firefox 线程，长于约 2.5 s 的进程过不了 100 次非自愿切换的卫生线；和三角反函数那次一起在安静时测。）
