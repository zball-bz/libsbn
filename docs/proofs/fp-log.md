# fp log、log1p：误差界

内核：`src/core/fp/log.cpp`（`sbn4_fp_log`、`sbn4_fp_log1p`；k ≤ 511）。511 limb 以上：`src/plan/flog.cpp`（§10–16），和 exp 的计划层共用
`src/plan/fexp_parts.hpp`。

表：`src/core/fp/gen/elem_tables.hpp`，由 `tools/gen_fp_elem_tables.py` 生成，每项是精确的下取整：
- exp 的 log(1 + 2^−i)，320 项 × 520 limb；
- ln2，640 limb；
- log 的级表 `loglev`：log(1 + d 2^(−8l))，l ≤ 6，d ≤ 255，32 limb；
- `inv_odd`：⌊Bⁿ/(2j + 1)⌋，j < 64，32 limb。

级数：`src/core/fp/exp_parts.hpp` 的 `series_odd`。

契约：`src/core/fp/kernel.hpp` 的 log 段；`format.hpp` 的 `log_top`、`log_need`、`log1p_top`、`log1p_need`、`log1p_tiny`；
契约 04。设计：`docs/design/functions.md` 4.3、7 的第 4 步。参数的实测：`bench/runs/2026-11-05_log/README.md`。

2026-11-05 新写，全部推导都是**本稿新写**，需要独立复核；**经验**标的是采样或观测。

## 记号

B = 2⁶⁴。L2 = ⌊(leps − 2)/64⌋，单位 = B^L2 ≤ 2^(leps−2)；契约 |z − f(x)| < 4 单位 ≤ 2^leps。

工作在网格 G = L2 − 1 上（一个守护 limb）：定点数以 B^G 为单位，W = −G 个小数 limb。k ≥ 1 时 e_top ≤ 1，所以 L2 ≤ 0，W ≥ 1。

## 1. 结果的大小（`log_top`、`log1p_top`）

e_top 满足 |f(x)| < B^e_top，至多比真值大一。

**log：**
- x ≥ B 或 x < 1/B：|log x| > 44 且 < 2⁶¹（|e| ≤ 2⁵⁵），e_top = 1。
- x ∈ [1, B)：
  - 顶 limb ≥ 2 时 e_top = 1。
  - 顶 limb = 1 时 x = 1 + f，个位下面有 j 个零 limb，f ∈ [B^(−j−1), B^−j)，log x ∈ [f log 2, f)，e_top = −j。
  - x = 1：e_top = −2⁶⁰（k ≤ 0，结果为零）。
- x ∈ [1/B, 1)：
  - 顶 limb < 0x5f00…（x < 0.371）时 |log x| > 0.99，e_top = 1。
  - 否则 |log x| < 1。写 x = 1 − g，顶上有 j 个全一 limb：
    - j = 0 时 g > 1/B，e_top = 0；
    - j ≥ 1 时 g ≤ B^−j、g ≥ B^(−j−1)，|log x| ∈ (g, g/(1 − g))，可能略大于 B^−j，取 e_top = 1 − j。
  - 读 O(j) 个 limb。

**log1p：**
- x ≥ 1 时 e_top = 1。
- |x| < 1：
  - x ≥ 0：log(1 + x) ∈ [x log 2, x]，e_top = x.e。
  - x < 0：|log(1 + x)| ∈ [|x|, |x|/(1 − |x|))。
    - |x| < 1/2（顶 limb 最高位为 0，或 x.e < 0）时 < 2|x| < B^x.e；
    - 否则 e_top = x.e + 1（x.e = 0 时 |log| 可到 44n，< B）。

**截顶（`cut`）：** 结果截到 k = e_top − L2 个 limb。值在 B^e_top 的一个单位以内时可能进位到 k + 1 个 limb，此时取 B^k − 1，
误差仍 < 1 单位加计算误差（门里没有构造这种输入，见 §9）。

## 2. 约化（`log_run`）

y = 2^E X，X ∈ [1, 2)。

**预乘：** y ∈ [1/2, 1)，且 y 的小数开头有 c ≥ 2 个 1（y ∈ [1 − 2^−c, 1 − 2^(−c−1))）时，改用 X = y(1 + 2^(1−c))，E = 0：
- X ≥ (1 − 2^−c)(1 + 2^(1−c)) = 1 + 2^−c − 2^(1−2c) ≥ 1，X < 1 + 1.5·2^−c；
- 从 i0 = c 开始，结果减 L_(c−1)。

否则 i0 = X − 1 的前导零位数 + 1。X 取 W 个小数 limb（截断：log 的误差 < B^−W）。

### 2.1 表级（`levels`，W ≤ 32）

P = 1，D = X − 1。对 l = l0..L（l0 = ⌊(i0 − 1)/8⌋ + 1），数字 d = ⌊2^(8l) D/P⌋ ∈ [0, 255]：
- **估计：**
  - 第 1 级：P = 1，d 就是 D 的最高 8 位。
  - 以后：d ≈ D·r·2^(8l)，r ≈ 1/P 是 binary64。第 1 级后从表 1/(1 + a/2⁸) 取，以后乘 (1 − e + e²)，e = d 2^(−8l) < 2^−8，
    相对误差 e³。
- **两次精确检查：**
  - D ≥ v = ⌊P d/2^(8l)⌋，否则 d 减一；
  - D − v < ⌊P/2^(8l)⌋，否则 d 加一（至 255）。
- **更新：** P += v，D −= v，加上表项 log(1 + d 2^(−8l))。

不变式：第 l 级之前 D < P 2^(−8(l−1))，之后 D < P 2^(−8l)，所以下一级的数字 ≤ 255。估计不准只会多走检查，不影响结果。

P = ∏(1 + d_l 2^(−8l)) 最多有 Σ8l = 4L(L + 1) 个小数位（L = 6 时 168 位，3 个 limb）。所以表级只在 P、D 的最高
⌈4L(L + 1)/64⌉ 个小数 limb 和个位上做，是精确的；D 下面的 limb 仍是 X 的。

### 2.2 决策（BKM 的 L 模式，FLINT `log1p_bitwise_rs` 的对偶形式；`decide<N>`）

i = i0..R：P(1 + 2^−i) ≤ X 时乘上。

不变式：第 i 步之前 X/P < 1 + 2^−(i−1)。X/P ≥ 1 + 2^−i 时乘上，之后 X/(P(1 + 2^−i)) < (1 + 2^(1−i))/(1 + 2^−i) < 1 + 2^−i。
所以最后 X/P ∈ [1, 1 + 2^−R)。

决策在 P、D 的最高 ws = ⌈R/64⌉ + 2 个 limb 上做：每步都算 v = P_s >> i，用 D_s − v 的借位作掩码更新，无分支（接受和拒绝
各约一半，分支猜不中）。截断误差每步 < B^−(ws−1) ≪ 2^−R；最后在 R 上补乘至多 8 次，吸收截断的蠕变。

决策只决定 P 是哪个乘积，正确性只依赖精确的 D 和实际的 |t|（§2.4、§3 按 t 的实际大小取项数）。变异把掩码取反后结果仍对，
只是慢（门超时）。

### 2.3 P

从表级的 P（精确，4L(L + 1) 位）起，按接受的 i 升序做 P += ⌊P/2^i⌋，只在 P 的有效 limb 上做：已用位数为 Σ 时窗口取最高
⌈Σ/64⌉ + 1 个 limb，在 W + 1 个 limb 封顶（封顶后每步下取整 < 1 个 B^−W）。

于是 P_trunc ≤ ∏，log P_true − log P_trunc < (接受次数 + 1) B^−W。

### 2.4 t 和重构

D = X − P（有符号，精确），S = X + P ∈ [2, 5)。

log X = log P_trunc + log(X/P_trunc) = log P_trunc + 2 atanh(t)，t = D/S。
- 理想决策下 |t| ≤ D/(2P) < 2^(−R−1)；有截断时 < 2^−R。
- t 用 S 层除法算在网格 G 上（leps = 64G + 8），误差 < 4 个 B^G。

y_G = E·⌊log 2·B^(W+1)⌋/B + Σ 表项 − ⌊L_pre B^W⌋ + A，A = 2 atanh(t)（§3）。

**除法的大小：** t 的 limb 数 e_t − G ≤ k + 1 ≤ 512。由此 S 层的上限是 511：
- 直接路径 e_t ≤ e_top；
- 约化路径 e_t ≤ −⌊R/64⌋，W ≤ k + ⌊c/64⌋ + 1，c < R。

## 3. atanh 的级数（`atanh2`、`atanh_fixed`）

t 在网格 G 上有 W_r = e_t − G 个 limb。H = atanh(t)/t = Σ u^j/(2j + 1)，u = t²，在 W_r 个小数 limb 上算：
- u 由 t 的高半积右移 −2e_t 个 limb 得到；
- |t| < 2^−lzb 时 u < 2^(−Ru)，Ru = 2 lzb；
- 项数 N 取 (N + 1) Ru ≥ 64(W_r − 1) + 16 的最小者。尾项 < u^(N+1)/(1 − u) < 2^−(64(W_r−1)+15)，乘 2|t| < 2 B^(e_t) 后
  < 2⁴⁹ 个 B^G，在守护 limb 之内。

A = 2(H_units t + ⌊t·H_frac/B^W_r⌋)，单位 B^G。

### 3.1 Horner（W_r ≤ 32，N < 64）

H_N = c_N，H_j = c_j + u·H_(j+1)，c_j = ⌊B^w/(2j + 1)⌋（`inv_odd` 的高 w 个 limb），第 j 步只在最高 w_j = W_r − ⌊j Ru/64⌋
个 limb 上做。每步误差 ≤ 3.4 个 B^(−w_j)（系数下取整、高半积的 0/1、u 截到 w_j 个 limb），传到 H_0 乘 u^j ≤ 2^(−j Ru)，
每步 ≤ 3.4 个 B^−W_r，合计 ≤ 3.4(N + 1) < 220 个 B^−W_r。

j = 0 时 c_0 = B^w − 1，和进位到个位；u H_1 低于一个单位时个位为 0，值是 1 − B^−w，A 的公式按个位处理。

定长内核（`atanh_fixed<W, Ru>`）同样，编译期展开，宽度 ≤ 8 用 L0 的高半积。

### 3.2 矩形分裂（`series_odd`，W_r > 32）

同 exp 的 `series_rect`（幂、块、窗口、块边界的积）。系数按 FLINT `series_rs.c` 的分组：
- 从 j = N 往下，连续的奇数之积 D < 2^62 的一组共用整数分子 D/(2j + 1)，组内每项一次 addmul_1；
- 换组时 T ← ⌊T/D⌋·D′。

H ∈ [1, 4/3)，T < 2^63 B^W。误差：FLINT 对同一结构的界 < 7.5 个 B^−W_r（待本稿复核）。

## 4. 定长内核（`log_fixed<W>`，W ≤ 12）

- 表级同 §2.1：W ≤ 8 用 4 级，以上用 6 级；R = 8L，表级之后不走 BKM。
- P、D、表项之和都在定长数组上。表级在最高 min(W, ⌈4L(L + 1)/64⌉) 个小数 limb 上做；W 不够时 P 截断，但 D 按同一个 P
  更新，仍然一致。
- t < 2^(−8L−1)，A 用 `atanh_fixed<W, 16L>`。
- 合并、去掉守护 limb 同通用路径。

## 5. 误差合计（单位 B^G）

| 来源 | 上界 |
|---|---|
| 表项（BKM 行 + 级表 + 预乘） | ≤ R + 8 + 6 + 1 ≤ 335 |
| P、X 截断 | ≤ 接受次数 + 1 ≤ 330 |
| log 2 项 | < 1 + 2⁻² |
| t 的误差（< 4）经 2H 放大 | < 11 |
| 级数（3.1：< 220·2|t|；3.2：7.5·2|t|） | < 1 |
| 尾项 | < 2⁴⁹ |
| 高半积两次 | < 4 |

合计 < 2⁵⁰ 个 B^G = 2⁻¹⁴ 个单位。去掉守护 limb（模下取整）再加 < 1 个单位：总误差 < 1.0001 单位 < 4。

## 6. 接近 1（c ≥ R：不约化）

- d = y − 1，精确：
  - y ∈ [1, 2)：个位下面的 limb，截到 B^−(W+1)；
  - y < 1：g = 1 − y 由 ~y + 1 在 B^−(q+1)..B^−(W+1) 上得到，截断使 g 至多大 B^−(W+1)；
  - log1p 的 |x| < 1/2：d = x。
- S = 1 + y 只取最高 (e_d − G) + 2 个小数 limb（t 的误差 < B^(G−2)）。
- t = d/S，A = 2 atanh(t) 同 §3，结果就是 A。W 可以大于表（W 随 c 增大），但这里不读表。

## 7. log1p

- **小参数**（`log1p_tiny`：|x| < 2^−z，4z ≥ −64 L2 + 8）：x − x²/2 + x³/3，余项 < x⁴/(4(1 − |x|)) < 2^(64 L2 − 9)，各步在网格
  L2 − 1 上，同 expm1 的小参数分支：同一份代码 `xp::tiny_cubic<−1>`（`core/fp/exp_parts.hpp`，d₃ = 3，2026-11-11 重构 R1；推导见
  fp-exp.md §5 的“极小参数的实现”）。
  - x 在乘积里截到高 k + 4 个 limb（n_x > k + 4 时；x.e ≤ L2 + k，k = log1p_need = log1p_top − L2，log1p_top ≥ x.e）：sqr 和
    mul(x², x_t) 只读操作数的高 k₂ ≤ k + 1 个 limb，x²、x³ 与不截时逐位相同，份额 0；不靠形状时截掉的 δ < B^(L2−4)，在 x²/2、
    x³/3 里 < |x|δ + x²δ < 2 B^(L2−4) = 2 B^−3 个 B^G 单位。和 x 相加时仍用整个 x。
  - 帧：6 个 2k + 8 limb 的缓冲区（各次 need ≤ 2(x.e − L2) + 3），只随 k。之前按 3(n_x + k) + 16 取：k = 202、n_x = 60000 时
    8 MiB 的栈溢出。
- **其他：** y = 1 + x，从 y 的最高 limb 起取 W + 4 个 limb，相对误差 < B^−(W+3)：
  - x ≥ 0：从 max(x.e, 1) 往下，个位加 1；
  - x < 0：|x| 开头 q 个全一 limb 下面算 ~|x| + 1。
  - |x| < 1/2 时把 x 作为精确的 d 交给 §6。

## 8. 栈

门量到：k = 12 时 6,480 B，k = 72 时 71,936 B，k = 511 时 110,592 B。主要是 S 层除法的帧（k ≥ 22 时 87 KB）加约化的缓冲区
（约 22 W limb）。界 `log_stack_bytes(k)` = 96 KiB + 192k，是测量值的 0.56–0.9 倍。log1p 的小参数（§7）：6(2k + 8) limb 加 S 乘积
的栈。`stack_gate` 用 10⁵ limb 的操作数（k = 4、200：[1/2, 1)、x.e = 5、1 ± B^−k 以下、log1p 的 tiny 两种符号、x.e = −k/4、
接近 −1）核对界与 x 的长度无关（2026-11-11）。

## 9. 门和变异

`tests/gate/fp_log_gate.cpp`：参照是门自己的 exp（`tests/support/exp_ref.hpp`，不用表也不用 log 2）。
- δ = Y e^−z − 1，|δ| ≤ 2⁻⁸ 时 |log(1 + δ)| ≤ |δ|(1 + 2⁻⁷)。
- 更大时检查区间 e^(z−a) < Y < e^(z+a)，a 取 2^leps 和 4 个单位中较小的（比契约更紧）。
- 巨大指数用 log(x B^m) − log(x) = 64 m log 2 和 log 2 的级数 Σ 1/(j 2^j) 核对。
- 用例：BKM 因子之积 ±1 单位、表级因子之积 ±1 单位、R 和预乘边界处的接近度、log1p 的小参数和接近 −1。

变异结果见 `bench/runs/2026-11-05_log/README.md` §5。

**缺口：**
- `cut` 的截顶没有用例。
- §3.2 的级数误差界沿用 FLINT 的分析，待复核。
- 512 limb 以上见 §10–16。

## 10. 511 limb 以上：大小、方法和恒等式（`plan/flog.cpp`）

**大小。** 网格 G = L2 − 1，工作的小数 limb 数 Wd = −G = k + 1 − e_top（§1）：
- e_top = 1 或 0：Wd = k 或 k + 1；
- e_top = −D0（y 离 1 不到 B^−D0）：Wd = k + 1 + D0。

tiny 路径（§14）之外 D0 ≤ ⌊k/3⌋ + 1：
- x = 1 + f，f < B^−j（e_top = −j）：z ≥ 64j；不 tiny 即 4z < 64(k + j) + 8，所以 192j < 64k + 8，j ≤ ⌊k/3⌋。
- x = 1 − g，顶上 j + 1 个全 1 limb（e_top = −j）：g < B^−(j+1)，z ≥ 64(j + 1)，同样得 j < k/3。
- log1p 的 x（e_top = x.e）同 exp 的 §14。

所以 Wd ≤ ⌊4k/3⌋ + 3（`work_limbs`）：计划按它报价，运行在自己的 Wd 上（不变式 Wd ≤ 计划的）。

**方法。**
- k ≤ 4101：dioph。约化只在 e_top ≥ 0 时做，Wd ≤ k + 1 ≤ 4102 ≤ 表的 4104 个小数 limb。
- 4101 以上、k 在调用者的基之内：basis。基的 L ≥ k_基 + 5 > Wd。
- 否则 burst，到 `fp_log_kmax` = 3145726（⌊4k/3⌋ + 3 ≤ 2²²）。

**恒等式。** 每一步都把 U、V 乘上精确算出的量（再截到 cut = Wd + 3 个 limb）：

  log y = Σ_j c_j log p_j + A + log(U/V)，

其中：
- U、V 从 y 和 1 开始；约化后 U = yQ、V = P·2^c₀；每块之后 U ← U·den、V ← V·num（ℓ > 0）或反之；
- A 是各块的值 s_i u_i β_i（e^n 时加 s n），精确累加在 Wd 个小数 limb 上。

**正确性只依赖这个恒等式和 t 的真实大小；读数和深度只决定快慢**（变异"读数不要 δ²/2""深度多一"都活下来，§16）。

## 11. 读数（`read_chunk`、`depth_of`）

**不变式：** 深度 D ≥ 1 的块之前 |ℓ| < (3/4) B^−D，ℓ = log(U/V)。块长 L ≤ min(D, Wd − 2 − D)，β = B^−(D+L)，F = D + L + 2。

**读 ℓ：**
- q = U/V 取两者的高 F + 3 个 limb，fp 除法在网格 −(F + 1) 上：截断的相对误差 < 2B^−(F+2)，除法 < 4B^−(F+1)。
- δ = q − 1，在 B^−F 上取下取整：再差 < B^−F。
- ℓ̂ = δ − δ²/2，δ² 用 |δ| 的高三个 limb t₃：
  - 丢掉的部分让 δ² 的相对误差 < 2B^−2，绝对 < 2B^−(2D+2) ≤ 2β B^−2（L ≤ D）；
  - 移位取整再差 < B^−F。
- 截掉的 δ³/3 − δ⁴/4 + … 的绝对值 ≤ |δ|³/(3(1 − |δ|))；|δ| ≤ |ℓ|e^|ℓ| < 0.76 B^−D，所以 < 0.15 B^−3D ≤ 0.15 β B^−D。
- 合计 |ℓ̂ − ℓ| < 0.15 β（远小于；用 0.15 作界）。

**块：**
- u = round(|ℓ̂|/β)，|ℓ̂| < 0.76 B^−D + 0.15β，所以 u ≤ 0.76 B^L + 0.65 < B^L：L 个 limb，x = uβ < B^−D。exp 的项数 `terms_for(D, Wd)` 和
  power 表、栈的界（fp-exp.md §12）都按 x < B^−D、L ≤ D 成立。
- 新的 ℓ' = ℓ − s u β：|ℓ'| ≤ β/2 + 0.15β = 0.65β < (3/4)β，即 D' = D + L 时不变式成立。
- 块的 exp 因子相对误差 ≤ 2^−(64(Wd+1)+4)（项数）加截断，让 ℓ' 再移 ≪ β。

**深度（`depth_of`）：** 由一个估计 est 和界 |ℓ − est| ≤ 2^−eb，取最大的 D ≤ Wd − 3 使 |est|(1 + 2^−40) + 2^−eb < 0.75 B^−D（`ldexp` 精确
复核）；D = 0 时走 §12。估计的来源：
- S 核在绝对 B^−(D0 + WT) 上的 log：误差 < 4 个单位，eb = 64(D0 + WT) − 3；
- 约化后的余量 ρ（WT 个小数 limb）：误差 < (4 + |q| + Σ|c_j|) B^−WT < 2⁶² B^−WT（行在 WT 个 limb 处截断，每单位 c 至多一个单位）。

WT：dioph 6，basis 24（Babai 读到 24 个 limb），burst 3。

## 12. 顶上的块（`top_chunks`，切分在 fexp_parts.hpp 的 `top_pieces`）和 e^n

D = 0 时：
- v = round(|ℓ̃| 2⁶⁴)（u128），|ℓ̃ − ℓ| ≤ 2^−120：|ℓ − s v 2^−64| ≤ 2^−65 + 2^−120 < 0.75 B^−1，从 D = 1 继续。
- v = n B + w：
  - n > 15：e^n（exp 的 `epow`：e 由级数、一次除法、平方和乘；fp-exp.md §18）乘到 V 一侧（ℓ < 0 时 U 一侧），A += s n，n 的误差
    只是 e^n 的相对误差（≪ 2^−65）；
  - n ≤ 15：并进第一块，即 exp 的 TOP_SPLIT（fp-exp.md §12、§18 的界）。
- 各块之和恰为 v 2^−64，A 加的也是它。

## 13. t、atanh 和合计（`vsub`、`divide`、`atanh2`）

- 最后一块（深度 D_e）之后 |ℓ| < 0.75 B^−D_e：t = (U − V)/(U + V) = tanh(ℓ/2)，|t| < 0.375 B^−D_e < 1/2。
- U − V、U + V 在 cut 个 limb 上（低于 top − cut − 1 的 limb 丢掉：相对 < 2B^−(cut)）。
- t 在网格 −Wd 上（fp 除法：< 4 个 B^G 单位）。
- 2 atanh(t) 用 `series_odd`，高乘积 `hmul` 为下取整或下取整减 1（误差 < 2，同 S 核的 `mulhigh`）：§3.2 的界照样成立，项数同 `terms_of`。

**U、V 的截断：** 每次乘积、加、移位后截到 cut = Wd + 3 个 limb，相对 < B^−(Wd+2)；次数 < 2²⁵（块的项数 < 2²⁵，每项至多三次）。所以
log(U/V) 的计算值和真值差 < 2²⁶ B^−(Wd+2) < 2^−100 个 B^G 单位。

**素数项：** Σ c_j L_j，L_j 在 Wd 个小数 limb 处截断：< Σ|c_j| 个 B^G 单位。|c₀| 可以到 2⁶¹（x 的指数到 2⁵⁵ limb），其余 Σ|c_j| < 2^20：合计
< 2⁶² 个单位。

**合计（B^G 单位）：** 素数项 < 2⁶²，级数和除法 < 2⁵⁰ + 8，U/V < 1：< 2⁶² + 2⁵¹。截到 L2（丢掉守护 limb，下取整）再差 < 1：
**< 1.25 个 L2 单位 < 4**（`cut_result`；超过 k 个 limb 时输出 B^k − 1，同 §1）。

## 14. tiny 和接近 1（`run`、`tiny_series<true>`）

- log1p tiny（`log1p_tiny`，同 §6 的条件）：x − x²/2 + x³/3，用 exp 计划层的 tiny 级数（fp-exp.md §14；2026-11-11 起是 fexp_parts 的
  `tiny_cubic`，和三角族的计划层 tiny 同一份），x² 的号相反、x³ 除以 3。余项 < x⁴/(4(1 − |x|)) < 2^(64L2−9)/4，其余误差同 exp 的
  （< 5 个 B^G 单位）。
- log 接近 1（e_top ≤ −1）：f = x − 1 精确：
  - x ≥ 1：x 在个位之下的 limb，视图；
  - x < 1：g = 1 − x 在 B^−(q+1) … B^−(Wd+3) 上用 ~x + 1 算，进位到 B^−q；x 在那里截断，g 至多高 B^−(Wd+3)。
  - f tiny 时走上面的 tiny 级数，否则走一般路径（y = x，从深度 D0 开始的块）。
- 2026-11-05 修正（exp 的 expm1 同样受益）：x³ 以前取 x² 的高 nt 个 limb，x 短而顶 limb 小时那些 limb 为零，x³ 整项丢失。现在取 x² 的高
  m₂ = min(2nt, 3x.e − G + 1) 个 limb：丢掉的 < B^(2x.e − m₂)，乘 |x| < B^x.e 后 < B^(G−1)（fp-exp.md §14）。

## 15. 帧和报价（`lgeo_of`、`layout`、`needs`、`fp_log_query`；契约 05）

- 一个计划一套几何，按 W_max = ⌊4k/3⌋ + 3：cap = W_max + 3；P、Q 截断后 ≤ cap + 2；级数的工作区按块数（dioph 至多 MMAX，burst 和基按
  t < B^−burst_stop 的项数），运行时块数不超过报价能放下的。
- 除法：
  - 最后的 t：商 ≤ Wd + 1 个 limb，除数 ≤ cap；
  - 读数：商 ≤ F + 3，除数 ≤ F + 3；
  - burst 的 e：商 cap + 1，除数 cap。

  照原样做，帧放不下时（fp 路线的需求不单调，fp-exp.md §15）按报价的形状做：商 W_max + 4（e 的 cap + 1），除数补到 cap 个 limb。
- 估计调用 S 核（k ≤ 25），用机器栈。
- 报价 = 自己的缓冲 + max(slot，两种除法)。查询是纯的；门检查精确报价和少一字节。

## 16. 门、变异、实测和缺口（计划层）

**门** `tests/gate/fp_log_large_gate.cpp`，判定共用 `tests/support/log_checks.hpp`（由 S 核的门挪来）：
- 方法：dioph（512 … 4101，含块数规则的边界 880、1361）、burst（4102）、7 素数的基（4102）；
- 输入：[1/2, 1)、[2, 1000)、±200 limb 的指数、长 x，素数积和 B^s 及其 ±1；
- 接近 1：两侧深度 1、2、k/8、k/3 − 2，tiny，以及恰好 1 ∓ B^−q；
- log1p：小 x 两号、B^−(k/4)、tiny、x ≥ 1、x ≫ B^k；
- 2⁵⁴ limb 的指数用 64 m log 2 核对（513）；
- 每个计划在恰为报价、以 PROT_NONE 页结尾的帧里跑；一次调用的 API；方法的边界和终点。

**变异：** 18 个抓到 14 个（`bench/runs/2026-11-05_log_large/mutate.txt`）。没抓到的：
- 读数不要 δ²/2、深度多一：只影响快慢（§10）；
- U 少两个 limb：误差落在守护 limb 内；
- P、Q 不截断：仍在缓冲之内。

**实测**（`bench/runs/2026-11-05_log_large/README.md`）：
- 约化后的块数：880 以内 0，以上 3；
- 权界：2304 以内 2·64 Wd，以上 64 Wd；
- 停止深度和块长沿用 exp 的。

**缺口：**
- 最后除法的"按报价形状"那条路：搜到 1100 limb 没有找到需要它的形状，没被执行。
- 读数的后备路径从未需要（它的形状远小于报价的除法），没测。
- burst 的 e^n 在 n 超过约 9000 时只有 dioph 一侧（513 limb，2⁵⁴ limb 的指数）对着参照测过。
- log1p 的基的行没测时间。

## 17. 团队上（`log_general` 的团队分支；2026-11-06，主人："then do an optimization pass of multithreading performance"）

推导是**本稿新写**，需要独立复核。

- 团队（w ≥ 2 个 rank）上：n > 15 的 e^n 先在全精度上乘进去（同 §12）。然后取副本 UL、VL = U、V 的高 P + 3 个 limb，
  P = min(Wd, 2·min(Dmax, Dend) + 8)：Dend 是团队的停止深度（burst：`burst_stop` << 1，fp-exp.md §25；dioph：Wd），Dmax 是读数
  最后可达的深度（从起始深度起翻倍到 Dend）。
- 顶块（团队的拆分 16、16、32 位，fp-exp.md §25）和每次读数都记下块（u、sb、全精度的项数、方向），并把副本按低精度的因子
  （项数 `terms_for(D, P)`，截到 P + 3）转过去；读数从副本读：F + 3 = D + L + 5 ≤ Dmax + 5 ≤ P + 3 个 limb（P = Wd 时 D + L ≤ Wd − 2）。
  读数的 u 依次存在 q 里（Σ L ≤ Wd − 2），A 精确地加上每个 u（同 §11、§12）。
- 最后全精度的因子一起分部分算（fp-exp.md §25 的 `run_chunks`；ℓ > 0 的块分子在 V 一侧，`swap` = 负的块），U、V 各乘一次积。
- **读数只影响快慢：** A 恰是转过 U、V 的那些 u 之和，全精度因子与一个 rank 时是同样的级数（§12 的精度），所以 log y = A + log(U/V)
  照旧成立；§13 只要求最后 |ℓ| < 0.75 B^−D_e。副本本身是一次精度 P 上的 §11（每次转动相对 < B^−(P+2)，因子 < 2^17 B^−(P+2)，
  至多 48 块），读数的不变式对副本的角 ℓ_L 成立：最后 |ℓ_L| < 0.65 B^−D_e。全精度的 ℓ 与 ℓ_L 只差副本的截断和低精度因子的误差：
  < 2^24 B^−(P+2) < B^−(P+1) ≤ B^−(Dmax+7)（D_e ≤ Dmax）。所以 |ℓ| < 0.65 B^−D_e + B^−(D_e+7) < 0.75 B^−D_e，§13 的界和
  `atanh2` 的项数界（t < B^−burst_stop）都成立。U、V 的截断次数多了部分合并的几次，仍 < 2^25（§13）。
- **帧：** `needs` 加上 `chunks_bytes`（fp-exp.md §25）。副本在 s、sh（各 Wd + 4 个 limb：截到 P + 3 ≤ Wd + 3；checked 构建每次转动后
  核对；上限 Wd 只是防御：dioph 至多 J 次读数，Dmax ≤ 8·max(D, 1)，D ≤ WT；burst 的停止深度约 Wd/64），读数的 u 在 q。
  一个 rank 时走原来的路径（逐位相同）。
- 门：`fp_team_gate`（log、log1p 在 1100 .. 6000 limb：[1/2, 1)、[1, 2)、接近 1、e^n、B^−1 以下、B^−(k/5) 以下）。
  实测、变异：`bench/runs/2026-11-06_mt/README.md`。
