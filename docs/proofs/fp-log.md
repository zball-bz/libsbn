# fp log、log1p：误差界

内核：`src/core/fp/log.cpp`（`sbn4_fp_log`、`sbn4_fp_log1p`；k ≤ 511）。表：`src/core/fp/gen/elem_tables.hpp`（exp 的
log(1 + 2^−i) 表 320 项 × 520 limb、ln2 640 limb；`tools/gen_fp_elem_tables.py`，每项是精确的下取整）。级数：
`src/core/fp/exp_parts.hpp` 的 `series_odd`。契约：`src/core/fp/kernel.hpp` 的 log 段、`format.hpp` 的 `log_top`、`log_need`、
`log1p_top`、`log1p_need`、`log1p_tiny`，契约 04。设计：`docs/design/functions.md` 4.3、7 的第 4 步。2026-11-05 新写，全部推导
都是**本稿新写**，需要独立复核；**经验**标的是采样或观测。

## 记号

B = 2⁶⁴。L2 = ⌊(leps − 2)/64⌋，单位 = B^L2 ≤ 2^(leps−2)；契约 |z − f(x)| < 4 单位 ≤ 2^leps。G = L2 − 1（守护 limb），工作的
定点数以 B^G 为单位，W = −G 个小数 limb。

## 1. 结果的大小（`log_top`、`log1p_top`）

e_top 满足 |f(x)| < B^e_top，至多比真值大一。log：
- x ≥ B 或 x < 1/B：|log x| > 44 且 < 2⁶¹（|e| ≤ 2⁵⁵），e_top = 1。
- x ∈ [1, B)：顶 limb ≥ 2 时 e_top = 1；顶 limb = 1 时 x = 1 + f，个位下面有 j 个零 limb，f ∈ [B^(−j−1), B^−j)，
  log x ∈ [f log 2, f)，e_top = −j。x = 1：e_top = −2⁶⁰（k ≤ 0，结果为零）。
- x ∈ [1/B, 1)：顶 limb < 0x5f00…（x < 0.371）时 |log x| > 0.99，e_top = 1；否则 |log x| < 1。x = 1 − g，顶上 j 个全一 limb：
  j = 0 时 g > 1/B，e_top = 0；j ≥ 1 时 g ≤ B^−j、g ≥ B^(−j−1)，|log x| ∈ (g, g/(1 − g))，可能略大于 B^−j，取 e_top = 1 − j。
  读 O(j) 个 limb。

log1p：x ≥ 1 时 e_top = 1；|x| < 1 时 x ≥ 0 有 log(1 + x) ∈ [x log 2, x]，e_top = x.e；x < 0 有 |log(1 + x)| ∈ [|x|, |x|/(1 − |x|))，
|x| < 1/2（顶 limb 最高位为 0，或 x.e < 0）时 < 2|x| < B^x.e，否则 e_top = x.e + 1（x.e = 0 时 |log| 可到 44n，< B）。

结果截到 k = e_top − L2 个 limb；值在 B^e_top 的一个单位以内时可能进位到 k + 1 个 limb，此时取 B^k − 1（`cut`），误差仍 < 1 单位
加计算误差。

## 2. 约化（`log_run`）

y = 2^E X，X ∈ [1, 2)。y ∈ [1/2, 1) 且 y 的小数开头有 c ≥ 2 个 1（y ∈ [1 − 2^−c, 1 − 2^(−c−1))）时改用 X = y(1 + 2^(1−c))，E = 0：
X ≥ (1 − 2^−c)(1 + 2^(1−c)) = 1 + 2^−c − 2^(1−2c) ≥ 1，X < 1 + 1.5·2^−c，从 i0 = c 开始，结果减 L_(c−1)。否则 i0 = X − 1 的
前导零位数 + 1。X 取 F = W + 2 个小数 limb（截断：log 的误差 < B^−F）。

### 2.1 决策（BKM 的 L 模式，FLINT `log1p_bitwise_rs` 的对偶形式）

P 从 1 起，i = i0..R：P(1 + 2^−i) ≤ X 时乘上。不变式：第 i 步之前 X/P < 1 + 2^−(i−1)（X/P ≥ 1 + 2^−i 时乘上后
X/(P(1 + 2^−i)) < (1 + 2^(1−i))/(1 + 2^−i) < 1 + 2^−i），所以最后 X/P ∈ [1, 1 + 2^−R)。决策在 X、P 的最高 ws = ⌊(R + 64)/64⌋ + 2
个 limb 上做（P_s += P_s >> i 下取整，D_s = X_s − P_s），截断误差每步 < B^−(ws−1) ≪ 2^−R；最后在 R 上补乘至多 8 次（截断的
蠕变）。决策错只影响 |X/P − 1| 的大小（仍 ≲ 2^−R，可能略小于 1：t 为负也成立），不影响正确性。

### 2.2 P

按接受的 i 升序做 P += ⌊P/2^i⌋，只在 P 的有效 limb 上做：已接受指标之和为 Σ 时 P 的最低位在 2^−Σ，窗口取最高
⌈Σ/64⌉ + 1 个 limb，在 F + 1 个 limb 封顶（封顶后每步下取整 < 1 个 B^−F）。于是 P_trunc ≤ ∏(1 + 2^−i)，log P_true − log P_trunc
< (接受次数) B^−F。

### 2.3 t 和重构

D = X − P（有符号，精确），S = X + P ∈ [2, 5)。log X = log P_trunc + log(X/P_trunc) = log P_trunc + 2 atanh(t)，t = D/S，|t| ≤ D/(2P)
< 2^(−R−1)（理想决策；有截断时 < 2^−R）。t 用 S 层除法算在网格 G 上（leps = 64G + 8，误差 < 4 个 B^G）。

y_G = E·⌊log 2·B^(W+1)⌋/B + Σ ⌊L_i B^W⌋ − ⌊L_pre B^W⌋ + A，A = 2 atanh(t)（§3）。

## 3. atanh 的级数（`atanh2`、`series_odd`）

t 在网格 G 上有 n_t = e_t − G 个 limb。H = atanh(t)/t = Σ u^j/(2j + 1)，u = t²，在 W_r = n_t 个小数 limb 上算：u 由 t 的高半积
右移 −2e_t 个 limb 得到；|t| < 2^−lzb 时 u < 2^−2lzb，项数 N 取 (N + 1)·2lzb ≥ 64 W_r + 4 的最小者（尾项 < u^(N+1)/(1 − u)）。
矩形分裂同 exp 的 `series_rect`（幂、块、窗口、块边界的积），系数按 FLINT `series_rs.c` 的分组：从 j = N 往下，连续的奇数之积
D < 2^62 的一组共用整数分子 D/(2j + 1)，组内每项一次 addmul_1；换组时 T ← ⌊T/D⌋·D′。H ∈ [1, 4/3)，T < 2^63 B^W。
误差：FLINT 对同一结构的界 < 7.5 个 B^−W_r（待本稿复核）。A = 2(t + ⌊t·H_frac/B^W_r⌋)，单位 B^G。

## 4. 误差合计（单位 B^G）

表项 ≤ |接受| + 1 ≤ R + 10；P、X 截断 ≪ 1；log 2 项 < 1 + 2^−2；t 的误差 < 4，经 2H 放大 < 11；级数 < 2·7.5|t| < 1；高半积两次
< 4。合计 < R + 30 ≤ 350 个 B^G = 350·2⁻⁶⁴ 个单位。去掉守护 limb（模下取整）再加 < 1 个单位：总误差 < 1 + 2⁻⁵⁵ 单位 < 4。

## 5. 接近 1（c ≥ R：不约化）

d = y − 1 精确（y ∈ [1, 2)：个位下面的 limb，截到 B^−(W+1)；y < 1：g = 1 − y 由 ~y + 1 在 B^−(q+1)..B^−(W+1) 上得到，截断使 g
至多大 B^−(W+1)；log1p 的 |x| < 1/2：d = x）。S = 1 + y 只取最高 (e_d − G) + 2 个小数 limb（相对误差 < B^(G−2)/|t|）。t = d/S，
A = 2 atanh(t) 同 §3，结果就是 A。W 可以大于表（W 随 c 增大），但这里不读表。

## 6. log1p

小参数（`log1p_tiny`：|x| < 2^−z，4z ≥ −64 L2 + 8）：x − x²/2 + x³/3，余项 < x⁴/(4(1 − |x|)) < 2^(64 L2 − 9)，各步在网格
L2 − 1 上，同 expm1 的小参数分支。其他：y = 1 + x 从 y 的最高 limb 起取 W + 4 个 limb（x ≥ 0：从 max(x.e, 1) 往下，个位加 1；
x < 0：|x| 开头 q 个全一 limb 下面 ~|x| + 1），相对误差 < B^−(W+3)；|x| < 1/2 时把 x 作为精确的 d 交给 §5。

## 7. 栈

待测（门里量）。

## 8. 门和变异

`tests/gate/fp_log_gate.cpp`：参照是门自己的 exp（`tests/support/exp_ref.hpp`，不用表也不用 log 2）：δ = Y e^−z − 1，|δ| ≤ 2⁻⁸ 时
|log(1 + δ)| ≤ |δ|(1 + 2⁻⁷)；更大时检查区间 e^(z−a) < Y < e^(z+a)，a = 2^leps。巨大指数用 log(x B^m) − log(x) = 64 m log 2 和
log 2 的级数 Σ 1/(j 2^j) 核对。

## 9. 缺口

- 定长内核、表级、R 和块长都还没测。
- §3 的级数误差界沿用 FLINT 的分析，待复核。
