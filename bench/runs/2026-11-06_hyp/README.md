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

2026-11-06 安静时测（主人："ok，开始做0,1两步"，路线图阶段 0 第 1 项），`run.sh`、`segs.txt`（120 段），重测用
`bench/runs/2026-11-05_log_large/retry.py`：
- v4 行：版本 v4-1106f（库 175d9c6ae37edfed，提交 35710488），k 1..16384，hot，4 种布局。
- 对手：MPFR 4.2（到 8192）、arb（FLINT 3.7-dev，到 16384），各测一次。
- 带基（v4b13，13 个素数的 exp 基）：v4-1106g（库 974b260e9f4da9c2：去重之后，加 `fp_hyp_basis_k`），4102..16384。

对手 / v4、v4b13 / v4 的时间比（CROSS，各段几何平均）：

| | 1..64 | 65..511 | 512..4101 | 4102..16384 |
|---|---|---|---|---|
| sinh：MPFR / arb / v4b13 | 5.46 / 2.16 / — | 14.9 / 4.61 / — | 13.8 / 4.19 / — | 9.61 / 2.26 / 0.540 |
| cosh | 6.21 / 2.47 / — | 15.5 / 4.80 / — | 14.0 / 4.27 / — | 9.67 / 2.29 / 0.537 |
| tanh | 5.63 / 2.25 / — | 15.0 / 4.64 / — | 13.8 / 4.22 / — | 9.46 / 2.24 / 0.527 |
| asinh | 5.82 / 2.47 / — | 10.4 / 5.74 / — | 11.1 / 5.20 / — | 7.74 / 2.61 / 0.554 |
| acosh | 7.12 / 3.02 / — | 11.2 / 6.29 / — | 11.6 / 5.47 / — | 7.81 / 2.64 / 0.542 |
| atanh | 6.08 / 2.34 / — | 11.8 / 6.55 / — | 11.9 / 5.55 / — | 7.75 / 2.59 / 0.509–0.542 |

（MPFR 的最后一段只到 8192；atanh 的 v4b13 是 4102..8192 0.509、8193..16384 0.542。）未测：arb 的 acosh 在 k = 2：FLINT 3.7-dev
的 `arb_acosh` 在 128 位抛 "Unable to allocate memory (17013680365501125184)" 后中止（4 次都是；输入修好后也一样），其余 k 都测了。

页面：[fsinh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fsinh%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fsinh%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fsinh%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fsinh%3Alibsbn%2Fbasis13%3Av4-1106g%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C64%5D%2C%5B65%2C511%5D%2C%5B512%2C4101%5D%2C%5B4102%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)、[fcosh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fcosh%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fcosh%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fcosh%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fcosh%3Alibsbn%2Fbasis13%3Av4-1106g%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C64%5D%2C%5B65%2C511%5D%2C%5B512%2C4101%5D%2C%5B4102%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)、[ftanh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22ftanh%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22ftanh%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22ftanh%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22ftanh%3Alibsbn%2Fbasis13%3Av4-1106g%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C64%5D%2C%5B65%2C511%5D%2C%5B512%2C4101%5D%2C%5B4102%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)、[fasinh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fasinh%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fasinh%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fasinh%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fasinh%3Alibsbn%2Fbasis13%3Av4-1106g%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C64%5D%2C%5B65%2C511%5D%2C%5B512%2C4101%5D%2C%5B4102%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)、[facosh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22facosh%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22facosh%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22facosh%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22facosh%3Alibsbn%2Fbasis13%3Av4-1106g%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C64%5D%2C%5B65%2C511%5D%2C%5B512%2C4101%5D%2C%5B4102%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)、[fatanh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fatanh%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fatanh%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fatanh%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fatanh%3Alibsbn%2Fbasis13%3Av4-1106g%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C64%5D%2C%5B65%2C511%5D%2C%5B512%2C4101%5D%2C%5B4102%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)。

### 4.1 测量中发现的两个问题（都已修）

1. **fpbench 给对手的 acosh 输入不在定义域里。** hot 模式每轮改写输入的顶上两个 limb；acosh 为了让 x 留在 [1, 2)，顶 limb 写
   1，这对 fx（顶 limb 是整数位）是对的，但 MPFR、arf、arb、nfloat 的尾数按最高位规范化，写进 1 就破坏了规范化，它们拿到的是
   定义域外的值、立即返回（MPFR 16 周期）。`fpcomp.c` 的 `put` 现在对这几个库写规范化的 1 + u 2^-64（`comp_mut_prepare` 的
   `units`）。之前的 acosh 对手行已标为 invalid，重测。
2. **带基的行其实没有用上基。** fpbench 按点的 k 建基，而双曲函数里的 exp、expm1、log、log1p 在 need + 1 .. need + 4 个 limb
   上跑，exp 和 log 的计划只在请求不超过基的 k 时才用基：用户按 k 建的基传给 sinh(k) 同样不起作用。库里加了
   `plan::fp_hyp_basis_k(k)` = k + 4（`fhyp.hpp`，`api/fp.hpp` 的说明），`fhyp.cpp` 的 `basis_serves` 检查这个尺寸确实覆盖每一块
   （常开的不变式；变异 k + 3 时门中止）；门 `with_basis` 改为恰好按 `fp_hyp_basis_k(k)` 建基。fpbench 按 need 的上界
   `fp_hyp_basis_k(k + 1)` 建基（这些池的值顶上至多 1 个整数 limb，atanh 的 need 是 k + 1）。之前的 v4b13 行已标为 invalid，重测。

