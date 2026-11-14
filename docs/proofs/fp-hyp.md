# fp sinh、cosh、tanh、asinh、acosh、atanh：误差界

代码：`src/plan/fhyp.cpp`（`plan/fhyp.hpp`；公开入口 `api/fp.hpp` 的 `fp::sinh` .. `fp::atanh`）；大小：`src/core/fp/format.hpp`
（`sinh_top` .. `atanh_top`）。门：`tests/gate/fp_hyp_gate.cpp`（参照 `tests/support/hyp_checks.hpp`，在 `exp_ref.hpp` 的 exp 上）。
设计：`docs/design/functions.md` 4.6。主人 2026-11-06："Do 2 first, then 1"（1 = 双曲函数）。

2026-11-06 新写，推导都是**本稿新写**，需要独立复核。

## 记号

B = 2⁶⁴。L2 = ⌊(leps − 2)/64⌋，单位 u = B^L2 ≤ 2^(leps−2)，契约 |z − f| < 4u ≤ 2^leps。f < B^top（§1），k = top − L2 个结果 limb。
每一块（exp、expm1、log、log1p、div、inv、sqrt、mul）各自的契约：在它自己的网格上 < 4 个单位。"拟合到 n"（`fit`）：取高 n 个 limb，
低的补零：相对误差 < B^−(n−1)。N = k + 3。g = L2 − 2。

## 1. 大小（`format.hpp`）

各 top 都是上界，至多比确切的高一个 limb（结果的顶 limb 这时为零，被去掉）。
- sinh：s = |x| < 1 时 sinh s ≤ s·sinh(1)（sinh(s)/s 递增），x.e，s·1.1752 可能到 B^x.e 时加一；s ≥ 1：sinh s < e^s，exp_top(s)。
- cosh：s < 1：[1, 1.55)，1；否则 cosh s < e^s，exp_top(s)。
- tanh：|tanh x| ≤ |x|、< 1：x.e（|x| < 1）或 0。
- asinh：asinh s ≤ s：x.e（s < 1）；否则 asinh s ≤ log(3s) < B（格式内）：1。
- acosh（x ≥ 1）：x ≥ 2：acosh x ≤ log 2x < B：1；x = 1 + t，单位 limb 下面 j 个零 limb，t < B^−j：acosh(1 + t) ≤ √(2t) < √2 B^(−j/2)，
  1 − ⌈j/2⌉；x = 1：−2⁶⁰（结果零）。
- atanh（|x| < 1）：x.e < 0：atanh s ≤ s(1 + s²)，x.e（顶 limb 的边上加一）；x.e = 0：s ≥ 1/2 时 1（atanh 有界：1 − s ≥ B^−n），
  否则 atanh(1/2) < 0.55，0。

## 2. 共同的做法

每块经它的调用走：S 核（内联范围）或它的计划。块的结果网格取得让它的 limb 数在 k + 1 .. k + 4 之间（`clamp_grid`：更粗时改用
更细的 k + 1，那是报价过的形状；更细的情形不会出现，§8 断言）；除数、开方和乘法的操作数拟合到恰好 N 个 limb：这样每块跑的都是
查询报过价的形状（fp 路线的帧需求不是单调的）。中间量都是正的，没有相消：每一步只有相对误差或在 g 上的绝对误差。最后
`cut_grid` 把在 g（或更细）上的结果截到 L2（可带一次除以 2）：再加 < 1 个单位。

## 3. sinh（`sinh_run`）

- **e^−s < B^(L2−3)**（只在 s ≥ 1 时可能）：Y = exp(s) 在 g 上，|Y − e^s| < 4B^g；sinh s = (e^s − e^−s)/2；z = ⌊Y/2⌋ 在 L2：
  |z − sinh s| < (4B^g + B^(L2−3))/2 + u < 1.01u。
- **否则**：E = expm1(s) 在 g 上（< 4B^g）；D = 拟合到 N 的 E + 1（相对 B^−(N−1)）；R = E/D 在 g' ≤ g 上（< 4B^g）；
  S = E + R（在 g 上精确相加，截掉 g 以下：< B^g）。E/(E + 1) 对 E 的导数 ≤ 1：E 的误差传到 R < 4B^g；D 的相对误差传到 R
  ≤ R·B^−(N−1)，R ≤ min(E, 1) < 2.2 sinh s < 2.2B^top：< 2.2B^(L2−2)。所以 |S − 2 sinh s| < 16B^g，z = ⌊S/2⌋：< 8B^−2 u + u。
  恒等式：E + E/(E + 1) = (e^s − 1)(1 + e^−s) = e^s − e^−s。

## 4. cosh（`cosh_run`）

Y = exp(s) 在 g 上；e^−s < B^(L2−3) 时 S = Y（|S − 2cosh| < 4B^g + B^(L2−3)）；否则 Yf = 拟合到 N 的 Y，Yi = 1/Yf 在 g' ≤ g
上：|Yi − e^−s| ≤ 4B^g + B^−(N−1)/Y + 4B^g/(Y e^s) < 9B^g（cosh_top ≥ 1：B^−(N−1) ≤ B^(L2−3)）。S = Y + Yi：< 14B^g，z = ⌊S/2⌋。

## 5. tanh（`tanh_run`）

- s 拟合到 N（tanh' = 1 − tanh² 且 s(1 − tanh² s)/tanh s = 2s/sinh 2s ≤ 1：相对 B^−(N−1)），翻倍精确：T2。
- **2e^−T2 < B^g**（`exp_top(−T2) + 1 ≤ g`，T2 ≤ 2s）：tanh s ∈ (1 − B^g, 1)，在 L2 = −k 上的下取整就是 k 个 B − 1：z 直接写，误差 < u。
- **否则**：E = expm1(T2) 到 N 个 limb（顶多高一个：相对 < 4B^−(N−2)）；D = 拟合到 N 的 E + 2；T = E/D 在 g' ≤ g 上（< 4B^g）。
  E/(E + 2) 对 E 的相对误差 ε：2Eε/(E + 2)² ≤ ε·T；合计 < T(4B^−(N−2) + 2B^−(N−1)) + 4B^g < 5B^(L2−1)，z 截到 L2。

## 6. asinh（`asinh_run`）

- 极小的 s（192·s.e ≤ 64·L2 − 8，即 |s|³ < 2^(64·L2 − 8)）：直接把 s 截到网格 L2。|asinh s − s| ≤ |s|³/6，截断 < 1 个单位，合计
  < 2 个单位。不走下面的 s²：s.e 接近 −2^55 时 s² 的指数会超出格式范围（2026-11-07 fp_hyp_gate 在格式的指数端用 ASan 查出：checked
  构建里 fp mul 的 leps 越界断言）。
- 极大的 s（s.e ≥ 2 且 128·(s.e − 1) ≥ 8 − 64·L2，即 1/s² < 2^(64·L2 − 8)）：asinh s = log(2s) + c，0 < c < 1/(4s²)；acosh 同样，
  −1/(2s²) < c < 0（第 7 节）。算 log(s) + log 2（各在顶下 k + 3 个 limb，网格 L2 − 3 与 L2 − 4，各 < 4 个单位），在网格 L2 − 2
  上相加（截断 < 1 个单位），再截到 L2：合计 < 1 + 2^−8 + 3·4B^−2 个单位。不算 2s，也不算 s²：s.e 接近 2^55 时它们的指数会超出
  格式范围（2026-11-07 门禁在格式的指数端查出）。报价里已有这两个规模的 log。
- s < 1：asinh s = log1p(u)，u = s + s²/(1 + √(1 + s²))（= s + √(1 + s²) − 1，没有相消）。sf 拟合到 N，q2 = sf²（高积，N 个 limb：
  相对 < 4B^−(N−2)），w = 1 + q2、r = √w、d = 1 + r、q = q2/d、u = sf + q，每步拟合到 N 或在 N 个 limb 上（相对 ≤ 4B^−(N−2)）：
  u 的相对误差 ε < 30B^−(N−2)。log1p 的传递：|log1p(u(1 + ε)) − log1p u| ≤ uε/(1 + u) ≤ ε log1p u（log1p u ≥ u/(1 + u)）≤
  ε·B^top < 30B^(L2−1)。log1p 在它顶下 k + 3 个 limb：网格 ≤ (top + 1) − k − 3 = L2 − 2（u ≤ 2s），< 4B^(L2−2)。
- s ≥ 1：log(u)，u = sf + √(sf² + 1) ≥ 2.4，相对 ε → 绝对 ε（log' = 1/u）；log_top(u) = 1，网格 1 − k − 3 = L2 − 3。

## 7. acosh、atanh（`acosh_run`、`atanh_run`）

- **acosh，x < 2**：t = x − 1 是 x 在单位 limb 以下的 limb（精确），拟合到 N（acosh 对 t 的导数 1/√(t(t + 2))，相对误差 δ 传成
  √(t/2)·δ ≤ acosh·δ）；u = t + √(t(t + 2))（t + 2、乘积、开方、和：各相对 ≤ 4B^−(N−2)），log1p(u)，同 §6。
- **acosh，x ≥ 2**：xf = 拟合到 N 的 x（acosh' = 1/√(x² − 1) ≤ 1/√3），t = xf − 1（在 xf 的网格上精确，t ≥ 1：相对 ≤ 2B^−(N−1)），
  u = xf + √(t(xf + 1))（= x + √(x² − 1)），log(u)：u ≥ 3.7，同 §6 的 s ≥ 1。
- **atanh**：atanh s = log1p(2s/(1 − s))/2。s 的顶上 j 个全一 limb（s = 1 − h，h < B^−j，第 j + 1 个 limb 不全一：h ≥ B^−(j+1)），
  W = s 在 [−j − M, −j) 的 M = N + 1 个 limb，d = B^M − W（在网格 −j − M 上）= 1 − (s 截到那里)：截掉的 < B^(−j−M)，d 的相对误差
  < B^−(M−1) = B^−N。2s 由 s 拟合到 N 翻倍；q = 2s/d 到 N 个 limb；log1p(q) 在它顶下 k + 4 个 limb（log1p q = 2 atanh：网格 ≤
  (top + 2) − k − 4 = L2 − 2）；z = ⌊L/2⌋。相对误差的传递同 §6。

## 8. 报价（`pieces`、`fp_hyp_query`）

自己的缓冲：7 个，各 k + 11 个 limb。每块在 k' = k + 1 .. k + 4 上查询（exp、expm1、log、log1p 按 k'；div、inv、sqrt 按 (k', N)；
乘法按形状 {k', k', k', 高积}），取最大的帧；报价 = 两者之和。执行时每块都落在这些形状里（§2：结果 limb 数被 `clamp_grid` 拉进
k + 1 .. k + 4，越过 k + 4 时不变式；N 个 limb 的操作数）。查询纯、不分配；内存不够时 needed = 报价。
expm1 的计划在 k' = 384..512 报计划层的帧（fp-exp.md §14：不 tiny 的小参数在 expm1 的网格上 exp 要超过 512 limb，S 核接不住），
所以 sinh、tanh 在这些 k' 落进 k + 1 .. k + 4 的地方报价变大（2026-11-11，R1b）。之前那里 expm1 的计划是 S 核、帧 0，sinh 的
x ≈ 0.9·B^−134、k = 400 和 tanh 的同类参数经这个块 SIGSEGV（`fp_hyp_gate` 的 `gap_pieces` 用例）。

## 9. 门、实测、变异

见 `bench/runs/2026-11-06_hyp/README.md`。
