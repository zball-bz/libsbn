# fp exp、expm1：误差界

内核：`src/core/fp/exp.cpp`（`sbn4_fp_exp`、`sbn4_fp_expm1`；§1–§9）；512 limb 以上：`src/plan/fexp.cpp`（`plan::fp_exp_query`、
`fp_exp_execute`、`fp_exp_fresh`，`plan/fexp.hpp`；公开的 `fp::exp`、`fp::expm1` 在 `api/fp.hpp`；§10–§17 多素数约化，§18–§20
4101 limb 以上的 bit-burst）。表：`src/core/fp/gen/elem_tables.hpp`（`tools/gen_fp_elem_tables.py`，
每项是精确的下取整，生成器用整数级数并逐项计误差，`--check` 进构建）。契约：`src/core/fp/kernel.hpp` 的 exp 段、`format.hpp`
的 `exp_need`、`expm1_need`、`expm1_tiny`，契约 04。设计：`docs/design/functions.md` 4.2、7 的第 3 步。2026-11-04 新写，全部推导
都是**本稿新写**，需要独立复核；**经验**标的是采样或观测。

## 记号

B = 2⁶⁴。L2 = ⌊(leps − 2)/64⌋，单位 = B^L2 ≤ 2^(leps−2)；契约 |z − f(x)| < 4 单位 ≤ 2^leps。`exp_top(x)` 是 exp(x) 的 limb 指数的
上界（exp(x) < B^e_top），O(1)，从 x 的最高 limb 用 binary64 加余量算，至多比真值大一：此时结果的最高 limb 为 0，去掉（结果长度
n ≤ need）。k = e_top − L2；k ≤ 0 时返回零（exp(x) < B^L2）。|x| ≥ B 时正数的 e_top 是 2^60（超出格式，S 层的 k 上限拒绝），负数是
−2^60（结果为零）。S 层：exp_need ≤ 512；expm1 的 expm1_need ≤ 512，并且 exp_need ≤ 512 或者 `expm1_tiny`（§5；`kernel.hpp` 的
`expm1_s_tier`，计划怎么用它见 §14）。

## 1. 规约（`exp_run`）

WF = k + 2。T = ⌊|x| B^WF⌋（WF 个小数 limb 加一个整数 limb：k > 0 时 |x| < B）。LN = ⌊log 2 · B^WF⌋（ln2 表的高 WF 个 limb）。
- q1 = ⌊T/LN⌋：估计值 ⌊(T_top B + T_next)/(LN_top + 1)⌋（LN 的最高 limb 恒为 0xb17217f7d1cf79ab，倒数是常数，静态断言核对），
  偏小，然后 rem = T − q1·LN，rem ≥ LN 时再减（整数运算，结果 rem ∈ [0, LN)）。
- x ≥ 0：q = q1，t = rem；x < 0：q = −q1 − 1，t = LN − rem ∈ (0, LN]（rem = 0 也走这条，t = LN < log 2）。
- 误差：t 和 x − q log 2 的差 < B^−WF（x 截断）+ |q|(log 2 − LN B^−WF) < 2^63 B^−WF，以 W 个小数 limb 计（WF ≥ W + 1）< 1/2 单位。
  q 在 log 2 的整数倍附近可能大一（截断的 LN 偏小）：值不变（2^q exp(t) 的 t 相应变小），只影响位数，见下。

exp(x) = 2^q exp(t)，t ∈ [0, log 2)，exp(t) ∈ [1, 2)。Z_true = exp(x)/B^L2 = exp(t) 2^s，s = q − 64 L2，Z_true ∈ [2^s, 2^(s+1))。
- s < −1：Z_true < 1/2，返回零。
- W = ⌈(s + 12)/64⌉ ≤ k + 1（Z_true < B^k 给 s + 1 ≤ 64k）。exp(t) 算到 y（W + 1 个 limb，最高的是个位），误差 E 个 B^−W 单位。
- y 夹到 [B^W, 2B^W − 1]（exp(t) ∈ [1, 2)：向真值移动）。Z = ⌊y 2^(s − 64W)⌋：|Z − Z_true| ≤ E 2^(s − 64W) + 1 ≤ E/4096 + 1。
  §2–§4 给出：shift-add 链（W ≤ 78，R ≤ 112，|S| ≤ R + 2 ≤ 114）E ≤ 4|S| + 35 ≤ 491；乘积形式（W ≥ 79，R ≤ 320，|S| ≤ 322）
  E ≤ 2|S| + 44 ≤ 688。所以误差 < 1 + 688/4096 < 1.17 单位。
- Z 的位数 s + 1：nz = ⌈(s + 1)/64⌉ ≤ k。q 大一时可能 nz = k + 1（Z = 2^s = B^k，而 Z_true < B^k）：这时输出 B^k − 1（向真值
  移动，差 < 1 + 1.17）。

## 2. 逐位约化

L_i = ⌊log(1 + 2^−i) B^W⌋（log1p2 表的前缀，i = 1..320，520 个 limb：W ≤ k + 2 ≤ 514，静态断言；表的大小和 FLINT 在 512 limb
时的 TLS 表相同，2026-11-04 owner 定）。
- **贪心**：对 i = i0..R，u ≥ L_i 时 u −= L_i（每项至多一次）。log(1 + 2^−(i−1)) ≤ 2 log(1 + 2^−i)，所以 u < L_(i−1) 时这一步之后
  u < L_i；下取整的表项可能差一个单位，所以最后 u ≥ L_R 时再减 L_R（"extra"，计入 S）。结束时 u < L_R < 2^−R。
  起点：没有表级时 i0 = 1（t < log 2 = L_0 的真值，2L_1 ≥ log 2）；有表级时（§4）u < 2^−16 < 2L_16，i0 = 16。
- **窗口约化**（`reduce_window`，2026-11-04）：判定和上面的贪心逐步相同，整宽的减法推迟。窗口 c 里（i = 64c + 1..64c + 64），
  u 的最高可能非零 limb 是 p = W − 1 − c（贪心的不变式：窗口开始时 u < L_(64c)·(1 + 微小) < 2^−64c）。窗口开始时 u 精确，
  v = u 在 p、p − 1 两个 limb 上的值（精确）。之后每个判定为"减"的 L_i 只从 v 减去它在这两个 limb 上的部分 L'（不算下面的借位），
  记 J 为已推迟的个数：u = v·B^(p−1) + ℓ − Σ_j ℓ_j，ℓ、ℓ_j ∈ [0, B^(p−1))，所以 u/B^(p−1) ∈ (v − J, v + 1)。对 L_i = L'·B^(p−1) + ℓ_i：
  u − L_i ∈ ((v − L' − J − 1)B^(p−1), (v − L' + 1)B^(p−1))，于是 v − L' ≥ J + 1 ⇒ u ≥ L_i，v < L' ⇒ u < L_i；其余情形（0 ≤ v − L' ≤ J）
  先把推迟的行精确地减掉，再整宽比较。每个判定都和贪心相同（归纳），所以 S 和最后的 u 也相同（探针逐位核对过）。判定为"减"时
  v − L' ≥ J + 1，所以 v 不会小于 J（无下溢）。推迟的行在窗口结束时由 `sub_rows` 减掉：按列求和（32 位一半放进 64 位 lane，
  J < 2^32 无溢出）、带进位折叠，都是精确的整数运算。需要 p − 1 ≥ 0：R ≤ 64(W − 1)（参数表静态核对）。
- **还原**：exp(t) = exp(u)·Π_{i∈S}(1 + 2^−i)·exp(−δ)，δ = Σ_{i∈S}(log(1 + 2^−i) − L_i B^−W) ∈ [0, |S| B^−W)：相对 < |S| 单位。
  每个因子一次 shift-add（y += ⌊y/2^i⌋，截断 < 1 单位；`shift_add.s` 的一遍加法和"移到副本再相加"逐位相同），之后的因子把它
  放大 Π(1 + 2^−j) < 2 倍：合计 < 2|S|。
- **乘积形式**（`factors_prod`，W ≥ 79；FLINT 的 `_mp_real_exp_recon_prod`）：P = (1 + 2^−R)^extra Π_{i∈S}(1 + 2^−i) = M/2^Bm 精确地
  构造（i 从小到大，M ← M(2^i + 1)：`sbn4_fp_addlsh_n` 加上面的 limb，整数运算精确），只丢掉比 2^−cap 更深的整 limb（cap =
  64(W + 2) 位：每次相对 < B^−(W+2)，至多 |S| 次）。然后一次乘法：M' = M 2^sh，P/4 = M'/B^L（P < 4）。L ≤ (W + 1)/2：全积
  y·M'，取 ⌊4yM'/B^L⌋（精确的下取整，< 1 单位）；否则 Q = M' 顶端对齐补零到 W + 1 个 limb（L > W + 1 时取高 W + 1 个，相对
  < 4B^−(W+1)），r = mulhigh(y, Q)（−0/−1），y ← 4r：< 4(1 + 1) = 8 单位。加上丢 limb 和 Q 的截断（y < 2B^W：< 1 单位）：乘积形式
  的还原 < 9 单位，代替链的 2|S|。所以 E ≤ 3 + 2|S|（δ）+ 2e_s + 9 ≤ 2|S| + 44。
- 贪心的比较和减法是精确的整数运算。

## 3. 级数（`series_rect`；定长内核见 §4）

exp(u)，u < 2^−R，N 项：(N + 1)R + lg((N + 1)!) ≥ 64W + 3（lg 用下界 Σ⌊log₂ i⌋，N 不小于所需），余项 < 2^−(64W+2)·2。
- G_j = 1 + u G_(j+1)/(j + 1)，G_0 = exp(u) 的截断和。分块（块长 m：参数表按 W 实测，4..6）：幂 P_i = u^i。每个算出来的乘积都不超过
  真值（下取整），所以 P_i < 2^−iR，它的高 z(i) = ⌊iR/64⌋ 个 limb 为零。**短乘积**（2026-11-04）：P_a P_b/B^W 用两者各自的高
  n' = W − z(a) − z(b) 个 limb 做 n' 位 mulhigh：P_a = A·B^z(b) + a'（a' < B^z(b)），P_b = B'·B^z(a) + b'，两个交叉项各 < 1 单位，
  mulhigh 1：< 3 单位；u < 2^−R 时传上来的误差不放大：< 3.01 单位。块 b 内 H_i = P_i + H_(i+1)/(bm + i + 1)（i 从 m − 1 降到 0），H_m = P_m K_(b+1)，
  H_0 = K_b = G_(bm)。
- **延迟的分母**：保存 T/d（d < 2^64）。H_i = (P_i·d·(bm + i + 1) + T)/(d·(bm + i + 1))：d ← d(bm + i + 1)（溢出一个 limb 之前先
  T ← ⌊T/d⌋、d ← 1），T += P_i d（addmul_1 只扫 P_i 窗口里非零的低 W_b − z(i) 个 limb，精确）。块边界 T ← P_m T：P_m 窗口的高
  z(m) 个 limb 为零，用 T 的高 n' = W_b − z(m) 个 limb 乘 P_m 的低 n' 个（T 的低 z 个 limb 截掉：T_low·P_m/B^(W_b) < B^z·B^(W_b−z)/B^(W_b)
  = 1 单位），mulhigh 1；整数 limb t0、t1 乘 P_m 用 addmul_1（精确），d 不变。最后 ⌊T/d⌋（`xp::div1`：48 limb 起五路并行 `mod_1s_2p`
  求块余数，再五路并行自底向上 Hensel 精确除法：与朴素长除逐位相同）。T/d ≤ 2，d < 2^64：T < 2^65，两个整数 limb。
- **渐缩**：块 b 在高 W_b = W − ⌊bmR/64⌋ 个 limb 上算。块 b 的误差 ε_b（W_b 网格上的单位）经过上面各块的 P_m/(…) 传到 G_0 时乘以
  u^(bm)/(bm)! ≤ 2^(−Rbm)，而 W_b 的单位是 W 的单位乘 B^(W−W_b) ≤ 2^(Rbm)：每块折合 < ε_b/(bm)! 个 W 单位。
- 每块的 ε_b：P_i 的 3.01 单位乘上系数（T/d 的尺度下相当于 Σ_i P_i 的相对贡献，< 1.72），块边界的乘积 3（mulhigh 2、截掉的
  T_low 1），除法 1，截断 1：ε_b < 10.2。合计 e_s < 10.2(1 + Σ_(b≥1) 1/(bm)!) + 2（余项）< 13（m ≥ 4：Σ < 0.042；参数表静态核对
  m ≥ 4）≤ 16。

所以无表级时 E ≤ 1.5（§1 的 t，乘 y ≤ 2：3）+ 2|S|（δ）+ 2e_s（还原把级数误差放大 < 2 倍）+ 2|S|（shift-add）≤ 4|S| + 35；
乘积形式 ≤ 2|S| + 44（§2）。

## 4. 定长内核和两级表（W ≤ 11：`exp_frac_fixed<W>`；W ≤ 24 的通用路径也有表级；W = 12 起矩形分裂更快，实测）

- **两级表**：a、b 是 t 的第 1–8、9–16 位（t < log 2：a ≤ 177），u = t − a/2^8 − b/2^16 ∈ [0, 2^−16)（精确：只是清掉高 16 位）。
  E1 = ⌊(exp(a/2^8) − 1)B^W⌋、E2 = ⌊(exp(b/2^16) − 1)B^W⌋（exp8、exp16 表的前缀，24 个 limb）。
  exp(t) = (1 + E1)(1 + E2)exp(u)：f12 = E1 + E2 + mulhigh(E1, E2) < 1（a/2^8 + b/2^16 ≤ t < log 2，各项都向下取整：不会有个位进位）；
  y = (1 + f12)(1 + f) = 1 + f12 + f + mulhigh(f12, f)，f = exp(u) 的还原结果减 1 < 2^−14。
  误差：E1、E2 各 < 1 单位，两次 mulhigh 各 < 2：(1 + f12) 的误差 < 1 + 1·2 + 2 = 5，乘 (1 + f) 后加上 f 的误差乘 (1 + f12) < 2 和
  mulhigh 2：E ≤ 2E_u + 5(1 + 2^−14) + 2，E_u 是 exp(u) 那一段（§2、§3）的界。合计 ≤ 2(4|S| + 35) + 8，|S| ≤ R − 14：仍 ≤ 300
  （R ≤ 32 时 ≤ 214；R = 48 时 ≤ 366，W 的守护是 12 位：E/4096 < 0.09）。
- **定长 Horner**：exp(u) = 1 + u + u² H_2，H_2 = Σ_(j≥2) u^(j−2)/j!，从 H_N = c_N（c_j = ⌊B^n/j!⌋ 的前缀，inv_fact 表）起
  H_j = c_j + mulhigh(u, H_(j+1))，第 j 步在高 W − ⌊jR/64⌋ 个 limb 上。每步误差 < 2（mulhigh）+ 1（c_j）+ 1（u 截断），乘 u
  传上去不放大；H_2 < 4 单位（它的网格），乘 u²（< 2^−32）后 < 1 个 W 单位；u²（sqrhigh 2）、u²H_2（mulhigh 2）：e_s < 6。
- 贪心在定长内核里无分支（逐 limb 带借位相减，按借位选择），还原从最大的 i 起。

## 5. expm1

- **一般**：exp(x) 在同一网格 L2 上（exp_need 个 limb），减去 1 = B^(−L2) 个单位（L2 > 0 时 1 在网格之下：直接用 exp 的值，差
  < 1 个单位；总误差 < 2.1）。减法精确：绝对误差就是 exp 的。|值| ≥ B^(k + L2)（k = expm1_need）只在 exp(x) − 1 恰好落成 −1 时
  出现（exp(x) < B^L2）：输出 B^k − 1 个单位（|expm1(x)| < 1，向真值移动）。
- **expm1_need**：|x| ≥ 1：x > 0 用 exp 的，x < 0 取 0（|expm1(x)| < 1）；|x| < 1：|expm1(x)| < 1.72|x|，x.e，或者 x > 0 且最高 limb
  ≥ 2^63 时 x.e + 1。
- **极小参数**（`expm1_tiny`：x.e ≤ 0，|x| < 2^−z，z = −64 x.e + lzcnt，4z ≥ −64 L2 + 8）：expm1(x) = x + x²/2 + x³/6 + r，
  |r| ≤ x⁴/24·(1 + |x|) < 2^(64 L2 − 8)/24。在网格 G = L2 − 1 上：x² = sqr（误差 < 4 B^G），x²/2 = mul(x², 1/2)（精确的二进因子），
  x³ = mul(x², x)，x³/6 = 把 x³ 补零到网格 G 再按 limb 除以 6（下取整，< 1 个 B^G；补零之前的 bug 是 x³ 只有它自己的几个 limb）；
  两次 add（leps = 64G + 1：误差各 < 2 B^G）。合计 < (4 + 4·(1/2) + 4/6 + 1 + 4)B^G + |r| < 12/B + 0.002 个 L2 单位，再截到 L2
  （< 1）：< 1.01。
- **极小参数的实现**（2026-11-11，重构 R1）：S 层只有一份，`core/fp/exp_parts.hpp` 的 `xp::tiny_cubic<Sq>`：expm1 是 Sq = 1、
  d₃ = 6，log1p（fp-log.md §7）是 Sq = −1、d₃ = 3，三角族的 tiny（fp-trig.md §1、§9）是 Sq = 0（没有平方项）。记 E = x.e ≤ 0、
  D = E − L2 ≤ k（k = expm1_need = expm1_top − L2，expm1_top ≥ x.e）。
  - **x 在乘积里截断**：n_x > k + 4 时乘积只用 x 的高 k + 4 个 limb x_t（和 x 本身相加时仍用整个 x）。sqr 的 k₂ = 2E − G =
    E + D + 1 ≤ k + 1，mul(x², x_t) 的 k₃ = x².e + E − G ≤ k₂：按 fp-mul.md 的形状，两次乘积都只读操作数的高 min(n, k₂)（k₃）个
    limb，x_t 有 k + 4 > k₂ 个，所以 x²、x³ 和不截时**逐位相同**，这一截在误差预算里的份额是 0。不靠形状也够：截掉的
    δ < B^(E−k−4) ≤ B^(L2−4)，|x² − x_t²| < 2|x|δ，|x³ − x_t³| < 3x²δ（|x| < 1），在 x²/2、x³/6 里合计 < 1.5 B^(L2−4) =
    1.5 B^−3 个 B^G 单位。
  - **帧**：6 个缓冲区（三角族 4 个），各 2k + 8 limb；各次乘积、加法的 need 都 ≤ 2D + 3 ≤ 2k + 3（x²：2k₂ ≤ 2D + 2；x²/2：
    k₂ + 1；x³ 及补零到 G：2k₃ ≤ 2D + 2；两次 add：D + 2、D + 3），所以栈只随 k，和 x 的长度无关。之前按 3(n_x + k) + 16 limb 取：
    k = 202、n_x = 60000 时在 8 MiB 的栈上 SIGSEGV（log1p 同样）；n_x = k + 1 时 expm1 在 k ≥ 64 也超过声明的界（1.09–1.17 倍，
    §7 的门只在 x.e = 1 上量）。`stack_gate` 现在用 10⁵ limb 的操作数核对每个 S 层 fp 入口，tiny 路径另用 k + 1 limb 的操作数。
  - 乘积直接收 x 本身（不截时），不在调用前现组一个 fx：那样每次调用多 1–2 ns（k ≤ 16；`bench/runs/2026-11-11_tiny`）。
    n_x ≤ k + 4 时结果与 e5568abc 逐位相同（同一目录的探针，39 528 个点，长操作数也相同）。

## 6. 无表路径（已删，2026-11-04）

逐位表做到 520 limb 以后，S 层的每个 W（≤ k + 2 ≤ 514）都在表内，无表路径（u = t/2^h、级数、h 次平方）不再可达，删掉了
（78bd3176 里有它和它的推导）。512 limb 以上见 §10。

## 7. 栈

`core::fp::exp_stack_bytes(k)` = 4096 + 264k（`kernel.hpp`），加 entry 的 const 256。**经验**：2026-11-04 第二轮在每个 k = 1..512 上量
（exp 和 expm1，x 小于 1 和约为 5；先调用一次：第一次调用的延迟绑定会在栈上存 AVX-512 状态，不算 exp 的）：峰值 / 界 ≤ 0.90
（k = 12，x < 1：通用路径的固定部分），最大峰值 84,460 B（界 139,520 B）。通用路径的 alloca：frac_ws(W, m) = max((m + 5)(W + 3),
prod_ws(W)) + 8 个 limb（m ≤ 6），乘积形式的全积另有 mul_u52 的栈（L ≤ (W + 1)/2）。门在 k 1、3、12、13、24、25、71、72、73、
256、511 上核对。expm1 的极小参数（§5）：6(2k + 8) limb 加 S 乘积的栈，只随 k；`stack_gate` 的长操作数（10⁵ limb，k = 4、200，
2026-11-11）核对 exp、expm1 的界与 x 的长度无关。

## 8. 门和变异

`tests/gate/fp_exp_gate.cpp`：参照是门自己的大整数实现（不用表、不用 log 2）：y = x/2^h（|y| < 2^−10），定点 F 位的 Taylor 级数
（每项下取整，< 2N + 4 单位），再平方 h 次；F 覆盖 exp 的量级（正 x 的 log₂exp(x)、负 x 的 −log₂exp(x)），误差界
2^h(2N + 8)2^−F 相对加上平方的下取整；乘法用 oracle（≤ 250000 limb²）或 sbn4::mul。核对 |z − f| + 参照误差 < 2^leps。k 1..24 全部、
到 512 的 1/16 倍频程，各种量级（2^−3800 到 k 允许的上限）、两种符号、长短 x、log 2 的整数倍附近；**表项之和**（2026-11-04）：
x 在核心自己的网格上等于 L_a + L_b（+ L_c）或再小一个单位（窗口约化里"判不定"的步骤，k 10..72 全部和 96..511 的几个）；两个
移位加汇编核对照朴素循环（计数 1..63，长度 1..19，全 1 操作数，原地）；expm1 的极小路径和一般路径。2.8 s（34444 + 移位核
20412 个核对）；ASan、checked 也过。

变异（2026-11-04 第一轮 12 个，见 78bd3176 的本节；第二轮对新代码 13 个）。被抓到：sub_rows 丢块进位、乘积形式两个分支的
移位、幂的零 limb 多算一个、块边界 n' 少一个、div1 合并余数漏掉最高块的幂、addlsh 的顶位丢失、窗口约化"判不定时总减"、
窗口约化忽略推迟的松弛 J（后两个要靠表项之和的用例才抓到）。存活的都不改变结果或只改变快慢：乘积形式多丢一个 limb（cap 留了
一个 limb 的余量：仍 < B^−(W+1) 相对）；div1 不保存块边界的 limb（原地时读到下面一条链刚写的商：只改 U 的低 sh 位，商变一的
概率约 2^(2sh−127)，那条链最后的余数本来就不用；保存它使结果在所有输入上精确）；shift_add 不传进位（链里 s ≤ R ≤ 112，q ≤ 1，
y(1 + 2^−s) 不跨过 2：这段在现行参数下不可达；链只用到 W = 78、R ≤ 112）；乘积形式从 11 limb 起用（只是慢）。

## 9. 缺口

- §3 的块误差 ε_b < 10.2 和合计 e_s < 13 是粗略的上界推导，没有逐项写满；门的最差观测是界的 0.25。
- 补减循环和商的修正循环在正常输入上几乎不执行（门覆盖不到；正确性靠推导）。
- div1（五路并行 `mod_1s_2p` + Hensel 精确除法，原地 `tz > 0` 块边界保存）已由 `fp_exp_gate` 直接对照 128/64 参照核对；shift_add 的高位进位随机测试覆盖不到（见 §8），正确性靠推导。
- 全部推导是新写的，需要独立复核。

## 10. 512 limb 以上：多素数约化（`dioph_exp`，k ≤ 4101）

计划的 k（exp：exp_need；expm1：§14 的 kmax）定下几何：WF = k + 3，g.Wd = k + 2，cap = g.Wd + 3。运行时：
1. **模 log 2**：§1 的 `reduce_log2`（`exp_parts.hpp`，和 S 层同一份代码），LN 取 plog[0]（log 2 的下取整，4104 个小数 limb）的高 WF
   个 limb：WF ≤ 4104 即 k ≤ 4101（`fp_exp_dioph_max`，以上 unsupported）。|q| < 2^62（max_leps = 2^61：L2 ≤ 2^55，e_top ≤ 2^55 + k，
   x < 2^60.5）：t 和 x − q log 2 的差 < (1 + |q|)B^−WF < 2^62 B^−WF。
2. s = q − 64 L2，s < −1 返回零；W = ⌈(s + 12)/64⌉ ≤ k + 1，Wd = W + 1 ≤ g.Wd（不变式）。W 可以小于 k：exp_top 的 2^−40 余量在
   |x| ≳ 2^42 时多算一个以上的 limb（结果的高 limb 为零：§1），expm1 在它的网格上取 exp 的 limb 数（§14）。下面的误差都以运行时的
   Wd 计，只要求 Wd ≤ g.Wd。
3. t_w = t 的高 Wd 个小数 limb：|t_w − (x − q log 2)| < B^−Wd + 2^62 B^−WF < 1.25 B^−Wd（WF ≥ Wd + 1）。
4. 多素数约化（§11）：t_w = t' + Σ_j c_j ℓ_j，ℓ_j = L_j B^−Wd，exp(x) = 2^(q + c_0)·(P/Q)·exp(t')·e^(δ0 − δ1)，P = Π_(c_j>0) p_j^c_j，
   Q = Π_(c_j<0) p_j^−c_j（j ≥ 1，精确的整数），|δ0| < 1.25 B^−Wd，|δ1| < 2^19 B^−Wd。
5. exp(|t'|) = Π_j (num_j/den_j)·exp(rest)：J = `chunks_of(W)` 个 bit-burst 块（§12），余下的 sinh 级数和一次开方（§13）。
6. NUM 从 P 起、DEN 从 Q 起，每块的 num_j、den_j 算出就乘进去，最后 NUM 乘 Y（t' < 0：exp(|t'|) 的各部分换到另一边：NUM = P·Π den_j，
   DEN = Q·Π num_j·Y）。每次乘积截到运行的 cut = Wd + 3 ≤ cap 个 limb（向下，相对 < ρ = B^−(cut−1) = B^−(Wd+2)；2026-11-05 起按运行的
   Wd，之前按计划的 cap：expm1 和 W < k 时少算 limb）。DEN 在低端补零到 cap 个 limb（值不变：报价的除数形状）。
7. 除法（§15 的形状）：leps = 64(A.e − B.e + 1 − (Wd + 2)) + 2，A、B 的最高 limb α B^(A.e−1)、β B^(B.e−1)（α、β ∈ [1, B)）：
   |div − A/B| < 4 B^(A.e−B.e−1−Wd)，A/B > (α/β) B^(A.e−B.e−1)：相对 < 4 B^−Wd（α ≥ 1，β < B）。
8. y = ⌊div·2^shb⌋，shb = 64(rq.e − n_q + W) + c_0：y = ⌊2^c_0·(NUM/DEN)·B^W⌋（W 个小数 limb，个位在 y[W]），再 `exp_cut`（§1）。

**误差**：2^c_0·NUM/DEN = exp(t_w)(1 + ε)，|ε| < (1.25 + 2^19 + 36 + 4 + J·2^17 B^−2 + 2(J + 1)ρB^Wd + …)B^−Wd < 2^19.01 B^−Wd
（36：Y 的绝对误差 / Y ≥ 1，§13；J·2^17 B^−2：块，§12）。exp(t_w) < 2.01：y 的误差 < 2.01·2^19.01 B^−Wd·B^W + 1（下取整）
< 1 + 2^−44 个 B^−W 单位，即 §1 的 E < 1.001：|Z − Z_true| < 1.001/4096 + 1，加上夹住和 B^k − 1 的情形，< 1.01 个 L2 单位
（< 2^leps/4；门的最差观测 0.125·2^leps）。

## 11. 多素数约化（`reduce_primes`；arb 的 `_arb_log_reduce_fixed` 的做法，代码新写）

- **表**（`tools/gen_fp_elem_tables.py`，`--check` 进构建）：p_j = 2, 3, 5, …, 41（13 个）。plog[j] = ⌊log p_j·B^4104⌋（4105 个 limb，
  最高的是整数 limb），log p = k log 2 + 2 atanh((p − 2^k)/(p + 2^k))，log 2 由三项 atanh 的 Machin 式，都用二分，逐项计误差，
  再按 floor_limbs 核验下取整（开发时对照 mpmath：0 个不符）。relation 表：86 行 d_i ∈ Z^13，|d_ij| < 2^15，ε_i = Σ_j d_ij log p_j
  （生成器从 plog 重算，存成 double；第 0 行是 log 2 本身，max|ε_i| = log 2，末行 |ε_85| = 2^−184.8；**不单调**，后一个至多是前一个
  的 6.3 倍，生成器核对 < 8 倍、末行 < 2^−180）。离线的精确有理 LLL（`tools/gen_exp_relations.py`，尺度 C^i，C = 4，系数到 2^15 为止），
  结果在 `tools/data/exp_relations_13.txt`。
- **贪心**：dx ≈ t_w − Σ c_j log p_j（double；每 8 行用高 6 个 limb 的精确点积重新同步）。第 i 行：k = round(dx/ε_i)，k ≠ 0 时
  c' = c + k d_i，权 w = Σ_(j≥1)|c'_j| log₂ p_j，w > maxw = 64 Wd 时停（后面的行不再看），否则接受、dx −= k ε_i。double 只决定选哪个
  c，不影响正确性：下面的恒等式对任何 c 都精确。
- **残差**：acc = t_w B^Wd − Σ_j c_j L_j，L_j = plog[j] 的高 Wd 个小数 limb 加整数 limb（= ⌊log p_j·B^Wd⌋），Wd + 2 个 limb 的补码，
  精确（|Σ c_j L_j| < 2^19·4 B^Wd：两个整数 limb 足够）。t' = acc B^−Wd，t_w − t' = Σ c_j ℓ_j，0 ≤ log p_j − ℓ_j < B^−Wd(1 + B^−(4104−Wd))：
  δ1 = Σ c_j(log p_j − ℓ_j)，|δ1| < (Σ|c_j|)·1.001 B^−Wd。
- **系数的界**：权给 Σ_(j≥1)|c_j| ≤ 64 Wd/log₂3 < 40.4 Wd，P·Q < 2^(64 Wd)（double 算的权至多多 2^−22 位：P、Q 各至多 Wd + 1 个 limb，
  pm = Wd + 2 的空间）。|t'| < 0.7：一行也不接受时 t' = t_w < log 2 + 1.25 B^−Wd，接受的行之后 |残差| ≤ |ε_i|/2·(1 + 2^−40) ≤ log 2/2
  （跟踪误差：同步时 2^−53 相对，8 行之间的舍入 < 2^−49 相对于同步时的量级）。所以 |c_0| ln 2 ≤ |t_w| + |t'| + Σ_(j≥1)|c_j| ln p_j
  ≤ 1.4 + 64 Wd ln 2：|c_0| ≤ 64 Wd + 3，Σ|c_j| < 104.4 Wd + 3 < 2^19（Wd ≤ 4103）。
- **负的残差**：acc 的符号位为 1 时取反（|t'|），exp(t') = 1/exp(|t'|)：§10 第 6 步换边。不做"提升"（再减一行使残差为正）：那一行
  的系数会使权超出 maxw，P、Q 超出 pm 和乘积 slot 的形状（2026-11-04 原型里的不变式失败）。
- **P、Q**（`prime_power`，FLINT 的向量求幂）：从最高的指数位起，每位平方一次，再乘上该位为 1 的那些素数之积（≤ 3·5·…·41 < 2^47.2：
  一个字，mul_1）。中间值 ≤ 最终的 P：至多 Wd + 1 个 limb，平方在 slot 的形状之内（Wd + 1 ≤ cap）。
- |t'| 的大小只影响速度：实测 2^−100 到 2^−150（Wd 小时权先到上限；arb 在 600..65536 limb 上是 2^−60..2^−186）。

## 12. bit-burst 块（`burst`、`bs`、`leaf`）

- **分块**：f = |t'|（Wd 个小数 limb），D0 = f 的高位零 limb 数。块 j（j < J）取 f 的 limb [Wd − D − L, Wd − D)：x_j = u_j B^−(D+L)，
  u_j 是 L 个 limb 的整数；从 (D, L) = (D0, max(D0, 1)) 起，每块 D += L、L = D（翻倍），D + L 截到 Wd。取完的 limb 置零：余下
  f_rest < B^−D。f = Σ x_j + f_rest 精确：exp(f) = Π exp(x_j)·exp(f_rest)。
- **项数**（`terms_bits`；x < 2^−db，db = 64D，按位拆的块 db 是位深度，并进整数部分的块 db = −⌈log₂(n + 1)⌉）：N 是使
  (N + 1)·db + lg((N + 1)!) ≥ 64(Wd + 1) + 4 的最小 N，lg(m!) 用 Stirling 的下界
  m! ≥ √(2πm)(m/e)^m 再减一点舍入余量（二分查找；2026-11-05 之前是逐项的 log₂ 和，D = 0 时要千万次）：x_j < B^−D，余项
  Σ_(n>N) x^n/n! < 2^(−64(Wd+1)−4)(1 + 1/N) 相对于 exp(x_j) ≥ 1。D ≥ 1 时 N ≤ Wd + 2，D·N(D) < Wd + 1.07；D = 0（§18 的块 0、e）时
  N < 2^25（Wd ≤ 2^22 + 2：约 2^23.5）。
- **二分**：x = u·2^−sb（limb 的块 sb = 64(D + L)；2026-11-05 起按位，最高 limb 拆成 32 + 32 位时 sb = 32、64）。[a, b) 上
  Σ_(n=a+1..b) x^(n−a) a!/n! = T/(Q 2^(sb(b−a)))，Q = Π_(i=a+1..b) i。合并（左段长 2^i，m = a + 2^i）：
  T = T_L Q_R 2^(sb(b−m)) + u^(2^i) T_R，Q = Q_L Q_R；u^(2^i) 是平方表 pw[i]。2^(sb·j) 的整 limb 部分进指数，余下的位做一次移位
  （`shift_up`，精确；多出的 limb 随后截掉：Q·2^(sb N) 截回 cut，相对 < ρ）。字叶子（u 至多 8 个 limb，项数 L = 1：32，2：16，
  ≤ 4：8，以上 4，且 n(s + L + 1) + 16 ≤ cap + 64）：Horner T_i = u(Q_(i+1) 2^(sb·len) + T_(i+1))、Q_i = (i + 1)Q_(i+1)，原地、精确（Q 先在一个 24 limb 的
  临时里移位；L = 1 用 mul_1，以上 mul_basecase；每项多 ⌈sb/64⌉ + L + 1 个 limb 以内：在 cap + 80 之内），最后截到 cut。叶子长度 2026-11-05 实测（32/16/32 与 16、64、
  8、128、256 的组合相差 ≤ 0.3 %）。exp(x_j) = num_j/den_j，den_j = Q B^(sN)，num_j = den_j + T。
- **截断**：每个值是 m·B^e，乘积和和都截到 cut 个 limb（向下）：乘积相对 < ρ，和（两者非负，窗口低端 ≥ top − cut − 1：丢掉的
  < 2 B^lo，和 ≥ B^(top−1)）< 2B^−cut，再截 < ρ（和：到达 top 的那个复制进窗口，另一个用 add_n 加上，进位传到窗口的备用最高 limb）。相对误差沿乘积相加，正数之和的相对误差不超过各项的最大值：对 n 项的节点
  e_Q(n) ≤ (2n − 1)ρ、e_pw[i] ≤ (2^i − 1)ρ、e_T(n) ≤ 5nρ（归纳：max(5n_L + 2n_R − 1, n_L + 5n_R) + 3 ≤ 5n）。num/den 的相对误差
  < (7N + 2)ρ < 2^16 B^−(Wd+2)，加上余项：每块 < 2^17 B^−(Wd+2)。
- **空间**（`arena_of`，2026-11-05；之前每层 2(cap + 2)、DEPTH 个平方表项和 6 块的分子分母，合计 90 cap，现在连块的三个缓冲约 15 cap）：一个区里先放平方表，再放递归的栈（每个
  结点在递归之前取左段 T_L、Q_L 的空间，返回时还）。n 项上 Q < N^n：qb(n) = ⌈n·bitw(N)/64⌉ + 1 个 limb；T < 2Q B^(sn)（T/(Q B^(sn)) ≤
  e^x − 1 < 2）：qb(n) + sn + 1。结点的空间 min(cap + 2, ·)（T 多 2：和的窗口）。左段长 2^i < n、右段 < n/2，2 的幂的子树逐层减半：路径上
  至多一步不减半，深度 d ≥ 1 的结点至多 2N/2^d 项。所以栈 ≤ Σ_d [min(cap + 2, qb(n_d) + s n_d + 3) + min(cap + 2, qb(n_d) + 1)]，
  n_d = min(N, 2N/2^d)。块 0（D = 0，L = 1，s ≤ 1；按位拆的两块和并进整数部分的那块都在内：x < 16，项数按 db = −4 的 N，
  T 多一个 limb）按那个 N 算；更深的块（D ≥ 1，L ≤ D，s ≤ 2D）：s n_d ≤ 2D·2N(D)/2^d ≤ 4(Wd + 2)/2^d，
  qb 按最大的 N(1)，所以按一个与 D 无关的界算。平方表项 i 至多 2^i L 个 limb：块 0 Σ min(cap + 1, 2^i + 1)；更深的块 2^(np−1) < N(D)，
  2^i L ≤ (Wd + 2)/2^(np−1−i)：Σ_j min(cap + 1, (Wd + 2)/2^j + 1)。区 = 两者的大值（e：s = 0、无表，在块 0 的界内）；checked 构建逐次核对
  栈顶、平方表、叶子和每个 T、Q、和在各自的空间内（门在 checked 下跑）。叶子两个 cap + 80，块的 T、Q、分子三个 cap + 2。乘积都在
  slot（cap × cap）之内；平方（同一个操作数）在平方路由的需求放得下时走平方（2048..65536 limb 平方是乘积的 0.69–0.72），否则在 slot
  上当乘积算。
- J 按 W 实测（`chunks_of`：W ≤ 1120 不用块，≤ 1360 两块，以上三块；2026-11-04，bench/runs/2026-11-04_exp_large README 3）；运行时
  按运行的 W 选（expm1 的 W 可以小于计划的）。

## 13. 余下的级数：sinh，exp = sinh + √(1 + sinh²)（`exp_sinh`）

f = f_rest < 2^−R，R = f 的前导零位数（f = 0：y = 1 精确）。|t'| < 0.7（§11）：f < 0.7 < asinh 1，sinh f < 1（加法没有个位进位）。
- s = hmul(f, f)（高 Wd 个 limb：下取整或下取整减 1，误差 < 2 个单位；`n ≤ 288` 非平方 / `n ≤ 448` 平方直调 `core::mulhigh`，大尺寸在有前导零时只乘高 `m + 1` 个 limb，截断与 `mulhigh` 的界不同时取满），s < 2^−2R。S = Σ_(n≤N) s^n/(2n + 1)!：`series_rect`（§3）以 2R 为它
  的 R、mult(j) = (2j + 2)(2j + 3)，hmul 误差 < 2（同 §3 的 mulhigh），系数和 < 1.18（§3 的 1.72 更宽）：
  e_s < 13 个 B^−Wd 单位；s 的误差经 dS/ds < 0.2 传上来 < 0.4。N 是使 (N + 1)·2R + lg((2N + 1)!) ≥ 64 Wd + 3 的最小 N：余项
  < 2^(−64Wd−3)/12。块长 m = ⌊√(2N/3)⌋ 夹到 [4, 32]、≤ N + 1（m < 4 只在只有一块时：§3 的 Σ_(b≥1) 为空）。R = 0 也成立
  （s < 1：误差不放大，块不缩）。
- sh = f + hmul(f, S − 1)：sinh f = f S，误差 < 2 + 13.4 f。
- r = √q，q = 1 + hmul(sh, sh)（误差 < 2 + 2 sh·err(sh)，√ 的导数 ≤ 1/2），fp sqrt 的 leps = −64 Wd + 2：< 4 个单位；补齐形状时
  （§15）在 g.Wd 上算再丢掉 −Wd 以下的 limb：< 1 + 4/B。所以 r 的误差 < 5 + (2 + 2 err(sh))/2。
- y = sh + r：∂(sh + √(1 + sh²))/∂sh < 1.71，err(y) < 1.71 err(sh) + 6 + err(sh) < 2.71(2 + 13.4·2^−R) + 6 < 47（R ≥ 0），R ≥ 64 时
  < 11.5（§16 的 1.01 单位与 2^19.01 界不变）。

## 14. expm1（`run`、`minus_one`、`tiny_series<false>`：plan/fexp_parts.hpp，log1p 共用）

- **exp 的 limb 数**：expm1 的网格 L2 = expm1_top − k 上 exp 要 ke = exp_top − L2 个 limb。|x| ≥ 1：x > 0 时 ke = k，x < 0 时 ke ≤ k
  （≤ 0：exp 为零，结果是 −1 的那种）。|x| < 1、不是 tiny：x > 0 时 ke = 1 − expm1_top + k ≤ 1 − x.e + k，x < 0 时 ke = −x.e + k；
  不 tiny 即 4z < −64 L2 + 8（z ≥ −64 x.e）给 −x.e < (64k + 8)/192：ke ≤ ⌊4k/3⌋ + 2 < kmax = ⌊4k/3⌋ + 3（`expm1_exp_limbs`，不变式）。
  计划按 kmax 的几何报价，运行在 ke（≤ kmax）上：exp 的误差（§10）< 1.01 个 L2 单位。
- **减一**（`minus_one`，和 S 层 §5 相同）：1 = B^(−L2) 个单位（L2 > 0：1 在网格之下，直接用 exp 的值，再差 < 1）；减法精确，取反
  的情形同 §5，超过 k 个 limb 时输出 B^k − 1（向真值移动）：合计 < 2.1 个单位。
- **tiny**（`expm1_tiny`：x + x²/2 + x³/6，余项 |r| < 2^(64L2−8)/24，§5）：在网格 G = L2 − 1 上的整数运算，乘积在 slot 上精确；x 在乘积里截到
  它的高 nt = min(n_x, k + 3) 个 limb（相对 < B^−(k+2)）：x² 的误差 < 2B^−(k+2) x² < 2B^(L2−2)（x² < B^(2 expm1_top)，expm1_top ≤ 0）；
  x² 的网格 G 以下丢掉 < 1；x³ = (x² 的高 m₂ 个 limb)·x_t，m₂ = min(2nt, 3x.e − G + 1)（丢掉的 < B^(2x.e − m₂)，乘 |x| < B^x.e 后
  < B^(G−1)；2026-11-05 以前取高 nt 个 limb，x 短而顶 limb 小时它们为零，x³/6 整项丢失：k 600、x = 2^−12992 时误差 2^−38978，界 2^−51326；
  `fp_exp_large_gate` 加了单 limb 的 tiny x），网格 G 以下丢掉、div1 除以 6 的下取整：< 3；x 本身 G 以下丢掉 < 1：合计
  < 5 B^G + |r|，再截到 L2：< 1.01 个 L2 单位。x < 0：|expm1 x| = |x| − x²/2 + |x|³/6 − …（x²/2 < |x|/2：没有借位溢出），结果的符号
  是 x 的。
- **512 以内的计划**（`fp_exp_query`、`fp_exp_execute`、`fp_exp_fresh`；2026-11-11，重构 R1b）：上面第一条给出 k 的计划要接住的
  最宽的参数：不 tiny 的 |x| < 1，ke 到 ⌊4k/3⌋ + 2。S 核的前提是 ke ≤ 512（或者 tiny），所以：
  - k ≤ 383（⌊4k/3⌋ + 2 ≤ 512，`kernel.hpp` 的 `expm1_s_every`）：这个形状的每个参数都在 S 层，计划就是 S 核，帧 0。
  - k = 384..512：计划报 dioph，几何按 kmax = ⌊4k/3⌋ + 3 ≤ 685（和 512 以上同一条路，§10、§15）。执行先按参数判
    （`expm1_s_tier`：expm1_need ≤ 512，并且 ke ≤ 512 或者 tiny）：在 S 层的走 S 核，结果和以前逐位相同；不在的 ke 在
    513..⌊4k/3⌋ + 2 < kmax 之间，走计划层（§10 的误差，§15 的帧：形状都在报价之内）。
  - 界是紧的：k = 384、x > 0、x.e = −128、顶 limb 在 [2^62, 2^63)（z = 64·128 + 1，4z < −64 L2 + 8 = 64·512 + 8：不 tiny）时
    ke = 1 + 128 + 384 = 513；k = 383 时最宽的 ke 是 511。x < 0 时 ke = −x.e + k，k = 385 起超过 512。
  - 一次调用：参数在 S 层就直接走 S 核（包括 ke > 512 的 tiny 参数：以前它们先查询，计划的 S 核方法再调 S 核，结果相同，现在省掉
    查询），否则查询再执行。
  - 之前（e5568abc、e5addd86）计划只看 k：expm1_need ≤ 512 的计划都是 S 核，384..512 的这些参数让 S 核越过它的前提（exp_frac 的
    W 超过 520 limb 的表，alloca 跟着 W 涨）：SIGSEGV，例如 `fp::expm1` 的 x ≈ 0.9·B^−120、k = 450，`fp::sinh` 的 x ≈ 0.9·B^−134、
    k = 400（经 expm1 的块）。一次调用的判据当时是 expm1_need ≤ 512 且 ke ≤ 512，不满足的去查询，查询又给了 S 核。三角族
    2026-11-07 修过同一类错误（fp-trig.md 的"S 层按宽度"：`trig_s_every`）。
  - 报价变了的计划只有 expm1 的 k = 384..512（帧从 0 变成 dioph 的报价）和把它们算进去的双曲 sinh、tanh（fp-hyp.md §8）；
    其余计划逐字节相同（`bench/runs/2026-11-11_expm1_plan`）。
  - checked 构建：计划和一次调用直接调入口 `sbn4_fp_expm1`、`sbn4_fp_exp`，不经 `kernel.hpp` 的内联包装，所以包装的前提在这条
    路上从来不查。现在两个入口自己查 S 层，越界时报前置条件（`exp.cpp`）而不是写飞。包装的前提同时收紧到 `expm1_s_tier`：
    以前 ke ≤ 512 一项就算，x ≤ −B 时 ke = 0 而 expm1_need 任意，减一的 alloca 跟着 expm1_need 涨（库里没有调用这样传）。
- 计划层只有一份（2026-11-11，R1）：`fexp_parts` 的 `tiny_cubic`（plan/fexp_parts.cpp），`tiny_series<false>`、`<true>` 把 v 上
  的缓冲区交给它，三角族的计划层 tiny（fp-trig.md §16）把 acc、lx、lt 交给它（没有平方项）。算术和上面相同（逐位相同），x² 不再整份
  复制，只留高 m₂ 个 limb。

## 15. 帧和报价（`needs`、`fp_exp_query`；契约 05）

- **自有的缓冲**：`layout` 按方法列出（T、t、acc、y、series_rect 的 ws、s、sh、q、root、slot 的输出、P、Q、§12 的区、叶子的两个、
  块的 T/Q/分子、NUM、DEN、商、expm1 的 exp 和 tiny 的 x²、x³；方法用不到的取 1 个 limb），报价和执行用同一份列表（take_bytes 的
  对齐相同）。
- **报价** = 自有 + max(slot_bytes(slot_of(cap, cap))，fp_sqrt_query(kk, kk)，fp_div_query(kk + 1, cap)：kk ∈ {g.Wd, g.Wd + 1})：
  这两个 kk 是 W = k、k + 1 时开方的 limb 数（Wd + 1）和商的 limb 数减一（Wd + 2 − 1）。查询是纯的；限额 = 报价给同一个计划，少
  一个字节 insufficient 且 needed = 报价（门核对）。
- **乘积**：都在一个 cap × cap 的 slot 上（`slot_product`：形状在界内，自己的需求超出时补齐到界的形状，plan/slot.hpp）。
- **开方和除法的形状**：运行的形状（Wd < g.Wd 时比报价的小）先原样跑（fresh：在帧剩下的房间里查询再执行）。路由的需求**不随形状
  单调**（2026-11-04 探针，现行表：开方从 819 limb 起有 1287 个 k 的需求低于更小的 k；除数 518..4106 limb 时有 1486 个 cap 上更短的商
  需要更多，最多 1.33 倍；expm1 的运行形状在 1619 个 (k, W) 上超出报价的房间，最早 k = 745、W = 923：除法要 133,005 B，房间
  125,235 B），所以原样查询 insufficient（失败的调用什么都不取、什么都不写）时改用计划的形状：开方的 q 在低端补零到 g.Wd + 1 个
  limb（值不变），leps = −64 g.Wd + 2，结果丢掉 −Wd 以下的 limb（§13：< 1 个单位）；除法的 leps 按 g.Wd 算（商 g.Wd + 2 个 limb，
  更准）。两者都是报价里 kk = g.Wd + 1 的形状：需求 ≤ 报价 − 自有 = 房间。所以执行从不失败（`fp_exp_execute` 的不变式）。
- **expm1**：几何按 kmax（§14），ke < kmax 时形状都比报价的小，同上。kmax > 4101（k > 3074）的 expm1 计划报两种几何（§19）。
- **一次调用**（`fp_exp_fresh`）：参数在 S 层（exp：need ≤ 512；expm1：`expm1_s_tier`，§14）走 S 内核；否则在帧的房间里查询：insufficient（needed 在
  (房间, 报价] 之内：限额不足时子查询提前返回，needed 是已经算到的部分）、unsupported（k 超过 2^22，expm1 超过 3145726），否则执行。
  z、out 在失败时不动。

## 16. 门和变异（计划层）

`tests/gate/fp_exp_large_gate.cpp`（检查在 `tests/support/exp_checks.hpp`，§20 的门共用）：参照是 §8 的门自己的大整数实现（`tests/support/exp_ref.hpp`，h = 10 与 √need 位中较大者，
约 √need 项），核对 |z − f(x)| + 参照误差 < 2^leps，z 在 L2 上规范、至多 need 个 limb，expm1 的符号。k = 513、514、520、600、768、1021、
1536、2049、3074、4096（expm1 到 3074；再上一个是 §18 的方法）：[1/2, 1) 两种符号，短 x 到 40，长 x（3k 个 limb），x 到 2^10，log 2 的整数倍附近；expm1 的
tiny 和略大于 tiny 的 x（exp 的 limb 到 4k/3）。每个计划在恰好报价大小、末端是 PROT_NONE 页的帧里执行；限额 = 报价给同一个计划，
少一个字节 insufficient 且 needed = 报价；**计划形状的开方和除法**（§15）：门用公开的查询（和一份 geo_of 的副本）找第一个运行形状
超出房间的 expm1 (k, W)（现行表：k 745、W 923），在那里执行；一次调用：不分配，半个报价的帧 insufficient 且 z 不动。153 个 exp、
179 个 expm1 用例，0 失败，最差 0.125·2^leps，3.8 s；ASan 2.6 s（慢模式：k ≤ 1536，k ≤ 1024 每种用例两次）、checked 3.8 s 也过。

**expm1 的 384..512**（2026-11-11，R1b，`fp_exp_large_gate` 的 `gap`）：k = 383、384、385、450、512（ASan、TSan：383、384、512），
查询的方法和帧（383：S 核、帧 0；384 起 dioph、帧 > 0；exp 的计划都是 S 核）；每个 k 的参数：x > 0（顶 limb 在 [2^62, 2^63)）在不
tiny 的最深指数、ke = 513 和 512 的指数，x < 0（顶位为 1）在它最深的指数，各自再深一个 limb（tiny），x 在 [1, 2^40)。不在 S 层的
（10 个）在恰好报价大小的帧里执行、对参照，并走一次调用（`exp_checks.hpp` 的 `planned`、`fresh`：之前它们跳过 k ≤ 512）；在 S 层的
（21 个）计划的执行和一次调用都要和 `core::fp::expm1` 逐位相同，再对参照。0.02 s。`fp_hyp_gate` 的 sinh、tanh（块在这段里）、
`ball_elem_gate` 的 expm1、sinh、tanh（p = 64·450 位）也各加了这样的用例。变异：把 plan/fexp.cpp 换回 e5addd86 的，native 下
三个门都失败（`fp_exp_large_gate` 方法不对，然后执行越过 S 层：超时或 SIGSEGV；另外两个 SIGSEGV），checked 下三个都停在 `sbn4_fp_expm1` 入口的前置条件。

变异（2026-11-04，32 个）。被抓到：权的上限不管、点积对负系数也减、负残差不换边、sinh 的比 (2k + 1)(2k + 3)、开方 2 + sinh²、
块丢掉 B^(sN)、取完的 limb 不置零、块少一项 / 少三项、2^c_0 的移位差一、tiny 的 x³/5、tiny 对负 x 加 x²、不减一、值截到 cap − 5（和、
积各一个）、sinh 少一项、P 的某个素数乘错、叶子少一项、除法粗 4 个 limb、开方粗 2 个 limb、**去掉计划形状的回退**（k 745 上不变式
失败）；强制补齐时：补齐的开方少移一个 limb、补齐的除法粗 3 个 limb。存活的都不改变结果或只改变快慢：和的窗口少两个 limb（随后
截到 cap：差一个进位，< ρ）；不用块（J = 0：只是慢）；不报开方的需求（现行表上开方的需求在全部 k 上都低于除法或 slot 的：报价不变）；
DEN 不补齐（较小的除数在门的点上需求也在房间内：补齐保证的是形状，门里没有反例）；除法粗 2 个 limb、开方粗 1 个 limb（§10 的
2^19 B^−Wd 之外还有一个守护 limb 和 W 的 12 位）；强制计划形状（总在 Wd < g.Wd 时补齐：正确，更准）；补齐的开方用运行时的 leps
（值相同，只是形状不在报价里）。

## 17. 缺口（计划层）

- |x| ≳ 2^42（exp_top 多算 limb、W ≪ k）门里没有：参照的 F 覆盖 exp(x) 的位数，到 2^10 为止。代码路径和 expm1 的小 W 相同（门有）。
- §11 的跟踪误差、§12 的归纳是粗略的上界推导；它们的量（2^19 B^−Wd、2^17 B^−(Wd+2)）离 B^−W 有 40 位以上，门量不到。
- tiny 路径里 m > k 的截断不可达（expm1_top 的界），没有测试。
- 全部推导是新写的，需要独立复核。

## 18. 4101 limb 以上：e^n 和从顶上开始的 bit-burst（`burst_exp`，k ≤ 2^22）

主人 2026-11-04 选的方案：素数的 log 只到 4104 limb，以上不用表。k = 运行的 exp limb 数（exp：计划的 k；expm1：ke），Wd = k + 2（相对的
工作 limb），cut = Wd + 3，ρ = B^−(Wd+2)。
1. **分开**：T = ⌊|x| B^Wd⌋（`scaled`）：n = 整数 limb（x.e ≤ 1：n < 2^64；max_leps 给 |x| < 2^60.5，n < 2^61），f = Wd 个小数 limb：
   |x| = n + f + δ0，0 ≤ δ0 < B^−Wd。exp(|x|) = e^n·exp(f)·e^δ0；x < 0：exp(x) = 1/exp(|x|)（NUM、DEN 的角色互换：up = DEN）。
2. **e^n**（n ≥ 16；n ≤ 15 并进块 0，第 3 步）：e = (Q + T)/Q，exp(1) 的级数到 N(0) 项（§12 的二分，u = 1、sb = 0：合并
   T = T_L Q_R + T_R 不乘 u，叶子不乘；team 上按块的树分叉，`bs_team`，§25：界对任何左段 2^i 的树成立），num/den 相对 < (7N + 2)ρ + 余项 < 2^28 ρ。E = num/den 一次除法（商 cut + 1
   个 limb：相对 < 4ρ，截到 cut：再 ρ），再从最高位往下平方、乘 E：表示 E^m 的 R 相对误差 ≤ m ε_E + (2m − 1)ρ（平方：2(mε + (2m − 1)ρ) + ρ，
   乘：+ ε + ρ）。合计 e^n 相对 < n(2^28 + 7)ρ < 2^90 ρ = 2^−38 B^−Wd。
3. **块**：f 的块从 D0 = f 的高位零 limb 数起（§12），翻倍，直到 D ≥ D_stop = max(1, Wd/128)。D0 = 0 时最高 limb 按位拆成两块
   （`TOP_SPLIT` = 32 + 32，实测领先 1–2 %，README 7）：u_A·2^−32（x < 1）、u_B·2^−64（x < 2^−32）。1 ≤ n ≤ 15 时整数部分并进第一块：
   u = n·2^32 + u_A，x < n + 1 ≤ 2^⌈log₂(n+1)⌉（项数按 db = −⌈log₂(n + 1)⌉；T/(Q 2^(sb n)) < e^x < 2^23.1：T 的空间多一个 limb；n > 0 时
   D0 当作 0）；n = 1 时 −9 %，n = 16 时不再划算（README 7）
   （`burst_stop`，2026-11-05 在最终代码上实测：比 Wd/256 快 0.4–1.2 %，比 Wd/64 快 1–2 %）。每块相对 < (7N + 2)ρ + 余项 < 2^28 ρ（N < 2^25），每块两次乘进 up、dn：
   2ρ；块数 ≤ log₂ Wd + 2 ≤ 26：合计 < 2^33 ρ。
4. **余下的**：f_rest < B^−D_stop（D_stop ≥ 1；D0 = 0 时块 0 一定做）：R ≥ 64，f_rest < 0.88，§13 给 y 的误差 < 8.3 个 B^−Wd 单位，
   Y ≥ 1：相对 < 8.3 B^−Wd；up 乘 Y：ρ。
5. **合起来**：NUM/DEN = exp(|x|)^(±1)·(1 + ε)，|ε| < (1 + 8.3 + 2^−30)B^−Wd < 9.4 B^−Wd（取倒数时 |1/(1 + ε) − 1| 同界）。
   team 上 e^n 和 Y 可以是块的份的积里的因子（docs/design/fp-team-tree.md 3f）：每个仍是一次截断的乘积（一个 ρ），次数不变，界同上。
6. **除法**（`divide`）：kq = A.e − B.e + 2 − L2，leps = 64(A.e − B.e + 1 − kq) + 2 = 64(L2 − 1) + 2：|q − A/B| < 4 B^(L2−1)（kq ≤ 0：q = 0）。
   A/B < exp(x)(1 + ε) < B^(e_top)(1 + ε)，A/B > B^(A.e−B.e−1)：A.e − B.e − 1 ≤ e_top，kq ≤ e_top − L2 + 3 = k + 3 = 计划的商（§19）。
   回退到计划的形状时 leps 更细。
7. **截到 L2**：z = q 在 L2 以上的 limb（q 的网格 ≤ L2 − 1）：下取整 < 1 个单位。|z − exp(x)/B^L2| < 1 + 4/B + 9.4 B^−Wd·B^(e_top−L2)
   = 1 + 4/B + 9.4/B² < 1.01 个单位（< 2^leps/4；门的最差观测 0.062·2^leps）。n_z > k（只在 exp(x) 离 B^(e_top) 在误差之内时）输出
   B^k − 1（向真值移动）。expm1 = exp − 1 同 §14（< 2.1）。
- **试过、否定的**（2026-11-05，README 2、7）：平方表的频谱在块内复用（各门槛都慢 1–2 %）；先把参数减半 r 次（exp(f/2^r)^(2^r)：块 0 的 x < 2^−r，r 次平方加一次除法）在 r = 4..32
  全部更慢（8192 limb：r = 4 +2.6 %，r = 16 +8 %）：块 0 的代价在截到 cut 的顶层乘积，不在每项的位数。fp 的高乘积（取高 k 个 limb）在
  2048..65536 limb 与完整乘积同价（1.01），不用。

## 19. 4101 limb 以上的计划（`geo_of`、`needs`、`fp_exp_query`）

- **几何**：Wd = k + 2，cap = Wd + 3，WF = Wd，§12 的区（同一个函数），ws 按 D_stop 处 sinh 的块数（`blocks_of(sinh_terms(64 D_stop,
  Wd))`）：R ≥ 64 D_stop 时项数和块长单调，运行的块长不超过它。
- **报价** = 自有 + max(slot_bytes(slot_of(cap, cap))，fp_sqrt_query(Wd + 1, Wd + 1)，fp_div_query(k + 3, cap)（结果的商），
  fp_div_query(cap + 1, cap)（e 的商））。运行的形状都 ≤ 计划的形状；开方、除法先原样跑，insufficient 时用计划的形状（开方同 §15；
  除法：除数补零到 cap，商 = 计划的 kq），两者都在报价里。平方见 §12。
- **expm1**：k > 3074 时 kmax = ⌊4k/3⌋ + 3 > 4101：报价是两种几何的大值（burst 在 kmax，dioph 在 4101）：自有取大的一个（只用一个），
  子需求取两者的大值。运行时 ke ≤ 4101 用 dioph（几何 4101），否则 burst。注意 ke 的上界在 k 小时不可达：k = 3075 时 ke > 4101 要求
  j ≥ 1026，不 tiny 要求 j < 1025（§14），所以那里的 x 都走 dioph 或 tiny。
- **上限**：exp 2^22 limb（fp 运算的范围；N(0) < 2^25 = DEPTH 层），expm1 是 ⌊4k/3⌋ + 3 ≤ 2^22 的最大 k = 3145726，再上 unsupported
  （size_limit，limit = 上限）。查询在上限处是纯的、不分配（门核对）。

## 20. 门、变异和缺口（4101 limb 以上）

`tests/gate/fp_exp_huge_gate.cpp`（`exp_checks.hpp` 的检查）：exp 在 k = 4102（两轮）、4500、6144、8192（16384 只有 [1/2, 1)）：[1/2, 1)
两种符号（n = 0），整数部分 1..3 和 4..40（≤ 15 并进块 0，以上 e 一次除法、幂）两种符号，恰好的整数（f = 0），f 接近 1（小数 limb 全 1），
f < B^−3（块从深度 3 起），x 到 2^10，长 x（3k 个 limb）；expm1 在 3075、3500、4102、6144：[1/2, 1) 和 x ≥ 1（dioph），exp 的 limb 超过
4101 的小 x（burst；k = 3075 没有这种 x），tiny；一次调用在 4102、8192；方法的分界（exp 4101/4102，expm1 3074/3075）和上限（查询纯、
不分配，再上一个 unsupported）。43 个 exp、32 个 expm1 用例，0 失败，最差 0.062·2^leps，3.9 s；ASan 1.8 s（慢模式只到 4102）、checked
3.9 s（区、叶子、T、Q、和的空间逐次核对）。

变异（2026-11-05，22 个，优化轮再 12 个：折叠时分子丢掉 n、折叠块按 x < 1 取项数、拆块的项数少 16 位、拆块错一位、叶子不补零、
叶子移位丢最高 limb、移位后不截回、只丢结点或只丢 Q 的位移，都被抓到；存活：折叠块的 T 不多留 limb（上界里的余量吸收）、NFOLD = 0
（只是慢）、结点和 Q 的位移一起丢（根上恰好抵消，更深的只差在远低于精度的项））。前 22 个：被抓到：e^n 的分数少乘一次、幂从最高位开始（多一次平方）、负 x 不取倒数、f 少一个 limb、多 limb 叶子只乘
低 limb、和丢进位、叶子丢进位、结果错一个 limb、跳过 sinh、项数少 32 Wd 位、最终除法粗 2 个 limb；checked 下：区减半、Q 的界每因子
少一位、平方表项按 L/2。存活的都不改变结果、只改变快慢或在余量之内：e 少 3 项、项数少一个 limb（两个守护 limb）、不做 sinh（全用
块：只是慢）、最终除法粗 1 个 limb（网格 L2 − 1 的一层余量；fp 除法的实际误差远小于它的界）、不报 e 的除法（门的点上它不是最大
的需求）、回退时除数不补零（门里没有触发回退）；强制所有除法走计划的形状（native、checked）：正确，且在恰好报价的帧内。

缺口：
- |x| ≳ 2^42 门里没有（同 §17）。
- 开方、除法的回退在 burst 里只靠强制的变异覆盖。
- 4101 → 4102 的台阶约 2 倍（bh：4096 处 2.22 ms，4467 处 4.81 ms；FLINT 6.80、7.68 ms）：不用表的代价；素数 log 的表到更大的 k、或调用者持有的 log 缓存
  （FLINT 在 600..65536 limb 都用它缓存的 log）是主人的决定。2026-11-05 主人选了调用者持有的基（§21–24）：有基时台阶没有了。
- e 用自己的二分（8192 limb 约 1.2 ms），series 引擎的 e 更快（0.85 ms），但计划层不能依赖 series 层。
- 全部推导是新写的，需要独立复核。

## 21. 基对象（`series/exp_basis.cpp` 建，`plan/fexp.hpp` 的格式）

主人 2026-11-05："增加基对象的接口吧。最好可以生成存放、使用任意n素数的基"。基 = 前 n 个素数（1 ≤ n ≤ 64，`fp_exp_basis_primes_max`）
的 log 到 L 个小数 limb，加上它们的格的层（§22），放在调用者的一块内存里；调用 4101 limb 以上、基的 k 之内时用它（§23）。
- **对**：n 个对 u > v ≥ 1（互素，p_n-光滑），它们在 n 个素数上的指数向量 E_i 线性无关：log(u_i/v_i) = Σ_j E_ij log p_j。
  - n ≤ 25（到 97）：生成的表（`tools/series/gen_exp_basis.py` → `series/gen/exp_basis_pairs.hpp`，325 对）。候选是
    log_smooth97.txt 的 (x + 1)/(x − 1)（约简后）加 gen_log_relations 的 11-光滑对；取代价模型（series/logn.hpp）下线性拟阵最便宜
    的基：按代价贪心，独立性用分数精确判断（拟阵的贪心即最优）。13 个素数 33.40 个单位，与 Lehmer 的 13 个最大 41-光滑 Størmer 对
    （到 6.4·10^10）的 33.37 相同；只用库里编进的候选（1088 对）要 37.2。
  - n > 25：每个素数 q > 97 一个把它消去的关系（`log_prime_relations`：logn 生成器对 q 的候选 kq ± 1（k ≤ 16）、2q² − 1、近光滑对，
    其余素数都比 q 小），取在前 n 个素数之内、代价最低的一个。
- **log**：每对 A_i = log(u_i/v_i) 由常数层（`constant_query`/`constant_execute`，Zuniga 的 log(u/v) 或 2 acoth，代价模型选），
  |A_i − 真值| < 2^leps，leps = −64L − 2；截到 B^−L：< 1.25 个单位。
  - 前 nb = min(n, 25) 个：E 的精确有理逆（128 位有理数的 Gauss–Jordan，主元取列里第一个非零；生成器用同样的顺序重放，核对每个值
    的分子、分母 < 2^100，每行的公分母 den_j 和分子 num_ji < 2^62），row_j = (Σ_i num_ji A_i)/den_j（两补码累加，带符号的除法向零截）。
    误差 err_j = 1.25 Σ_i|num_ji|/den_j + 1 个单位（13 个素数时 Σ|num|/den ≤ 2^25）。
  - 其余（代入）：row_j = (A_j − Σ_(l<j) E_jl row_l)/E_jj（关系 j 的其他素数都在 j 之前），err_j = (1.25 + Σ_l |E_jl| err_l)/|E_jj| + 1。
  - 守护 limb：gl = 使 2^(64 gl − 10) > max_j err_j 的最小值（≥ 1），L = k + 4 + gl。于是 **|row_j B^−L − log p_j| < 2^−10 B^−(k+4)**
    （块的承诺；门在 k = 4096 时对 L = 4101 个 limb 全部核对，4500 时对表的 4104 个）。
- **§10、§11 用它**：reduce_log2 的 LN = log 2 行的高 WF = k + 3 个小数 limb（WF ≤ L − 2）：|LN − log 2·B^WF| < 1 + 2^−74（截断的 1
  加承诺的 2^−10 B^−1），floor 的单侧界换成双侧，§10 第 1 步的界 (1 + |q|)(1 + 2^−74) B^−WF，第 3 步仍 < 1.25 B^−Wd。点积的
  ℓ_j = 行的高 Wd 个小数 limb：|log p_j − ℓ_j| < B^−Wd(1 + 2^−74)，§11 的 δ1 的界 (Σ|c_j|)·1.001 B^−Wd 不变。
- **格式**（fexp.hpp）：128 字节的头（magic、version、n、k、L、levels、wmax、bytes、check），然后 primes[n]、omega[n]、n 行 L + 1 个
  limb（最高的是整数 limb）、levels 个层（§22）。check = 头之后所有字的散列（4 道乘法-异或移位：防损坏，不防对手）。
  `fp_exp_basis_open` 核对 magic、version、n、k、L ≥ k + 5、大小、散列、素数（2 起、递增、奇、< 2^32）、权重（1..2^20），否则
  integrity（view 不动）。整块是位置无关的：复制、写出再读回都是同一个基（门核对：复制的块给出逐位相同的结果）。同 n、k 建两次
  字节相同（确定的：门核对）。
- **建的报价**（`exp_basis_query`，纯、不分配；逆的工作矩阵 40 KB 和一个常数计划在机器栈上）：帧 = 自有（常数计划、A 的结果、
  有理矩阵、逆、格的 U、E、向量和 Gram–Schmidt、μ、B，各 take_bytes）+ 各对的常数帧的最大值；执行按同一份推导重新查询各对
  （纯的，结果相同）。门：恰好报价、末端 PROT_NONE 的帧里建，少一个字节 insufficient 且 needed = 报价。

## 22. Babai 约化（`babai`；层由 `exp_basis.cpp` 的 `lattice` 建）

- **格**：系数 c ∈ Z^n 对应向量 (ω∘c, 2^σ Σ_j c_j log p_j)，ω_0 = 8（2 不进 P、Q 的权：它是移位），ω_j = round(16 log₂ p_j)。
  原型（README 1：200 个随机 t，W = 2^16..2^22）：这个加权比不加权深 1–3 位，ω_0 = 0 与 8 相同。
- **层**：σ = 8, 16, 24, …（`fp_exp_basis_step`）。从 U = I 起，每层把最后一个坐标重算（乘 2^8），做 LLL（δ = 0.99，Cohen 2.6.3：
  浮点的 Gram–Schmidt，系数 U 和残差 E_k = Σ_j U_kj log p_j 精确——E 取每个 log 的高 wl 个小数 limb，wl = ⌈(σ_max + 127)/64⌉ + 2，
  行运算对 U、E 都是整数运算），存 σ、U（int32）、Q_i = b*_i/|b*_i|²（新算的 Gram–Schmidt）、vl_i = 2^σ E_i。层数：
  σ_max = n log₂(16 wmax/√n) − Σ_j log₂ ω_j + 32（格的行列式约 2^σ Π ω_j，约化向量长约 (2^σ Π ω)^(1/n)：到 wmax 的权），上限
  64·22 − 128，wmax = min(64(k + 2), wcap)。U 越出 int32 或 LLL 超过迭代上限（4000 n²）时那一层 σ = 0，层到此为止。
- **运行**：t_w = t（§10 第 1 步，[0, log 2 + 1.25 B^−Wd)）的高 Wd 个小数 limb，c = 0。逐层：τ = (−ω∘c, 2^σ r)，r = t − Σ c_j log p_j
  由 §11 的点积在 wl = min(Wd, ⌈(σ + 127)/64⌉ + 2) 个 limb 上精确算（≥ σ + 128 位，2^σ r 的 double 足够准）；i 从 n − 1 到 0：
  m = round(⟨τ, Q_i⟩)，c += m U_i，τ −= m v_i（v_i = (ω∘U_i, vl_i)）。|m| ≥ 2^24（|U| < 2^31：积 < 2^55）或某个 |c_j| > 2^40 时停。
  一层的 c 在权 Σ_(j≥1)|c_j| log₂ p_j ≤ maxw = min(64 Wd, wcap)、且精确的 |r| < 1/2 时留下，否则停在上一层留下的（没有就是 0）。
  每层从上一层的 c 出发：Babai 对格向量的平移等变，所以这和直接在最后一层做是同一个结果，但每层的取整 m 小（2^8 量级），double 够用。
- **正确性**只依赖：c 是整数向量、权 ≤ maxw、|t'| < 0.7（c = 0 时 t' = t_w；留下的层 |r| < 1/2）。残差 acc = t_w B^Wd − Σ c_j L_j 由
  §11 的点积精确算，负的取反、换边同 §11。界：Σ_(j≥1)|c_j| ≤ maxw/log₂ 3 < 2^19.34，|c_0| ≤ maxw + 3（§11 的推导，64 Wd 换成 maxw），
  Σ|c_j| < 2^20.6：|Σ c_j L_j| < 2^23 B^Wd（两个整数 limb），δ1 < 2^20.7 B^−Wd，§10 的合计 |ε| < 2^20.8 B^−Wd，y 的误差 < 2.01·
  2^20.8 B^−1 + 1 < 1 + 2^−41 个 B^−W 单位：§10 的结论不变（< 1.01 个 L2 单位）。P、Q 各 < 2^(maxw + 2^−22)：pm = min(Wd, wcap/64) + 2
  个 limb（§23 的几何）。double 只决定选哪个 c（变异：Q 不除以 |b*|²、目标的尺度乘 2、ω 存错，结果都对，只是慢）。
- **块**：J = 64 个，从 D0 = acc 的高位零 limb 数到 D_stop = burst_stop(Wd)（§18 的规则）；D0 = 0 时最高 limb 从它的前导零 z 起按
  TOP_SPLIT 拆：[z, z + 32)、[z + 32, 64)（z ≥ 32 时一块），第 i 块 x < 2^−d_i、项数 terms_bits(d_i)（≤ d = 0 的：§12 的区够；burst
  的 f 有前导零时也这样拆，z = 0 和折叠时同从前）。余下的 R ≥ 64 D_stop，sinh 同 §13。误差同 §12、§13、§18 第 3、4 步。
- **深度**（原型，README 1；中位数，W 是 P·Q 的位数）：7 个素数 W = 2^18 时 Babai 2^−97、贪心 2^−74（2^19：−104、−89），13 个
  2^−177、−147（2^19：−189、−157），2 个 −20、−20，4 个 −53、−36，25 个约 −300。Babai 不比贪心浅；Babai 之后再走贪心的行没有
  更深（权已到上限）。
- **wcap = 2^20**（README 3，13 个素数，钉频）：32768 limb 2^19 34.0 ms，2^20 32.8，2^21 32.9，2^22 32.8；65536 limb 84.9、82.5、
  83.8、83.1。2^19 慢 3–4 %，2^20 以上一样。只在 64 Wd > 2^20（k ≥ 16383）时起作用。

## 23. 带基的计划（`fp_exp_query`、`run`、`fp_exp_execute`）

- **方法**：计划的 exp limb kk ≤ 4101：dioph（静态表；基不用）。以上：查询给的基的 k ≥ kk 时 basis，否则 burst。expm1（kk = ⌊4k/3⌋
  + 3）另加 dioph(4101)（运行时 ke ≤ 4101），基的 k < kk 时另加 basis(bk)：运行时 ke ≤ bk 用基。计划记下 bk（报价时基的 limb，
  0 = 无）和 nb（素数个数，信息）。
- **几何**（M_BASIS）：WF = k + 3、Wd = k + 2、cap = Wd + 3（同 dioph）；pm = min(Wd, wcap/64) + 2；ws 按 burst 的 D_stop 处 sinh 的
  块数（§19）；区同 §12（arena_of）。子需求同 dioph（§15：kk ∈ {Wd, Wd + 1} 的开方和除法）：运行是同一个 `dioph_exp`。运行的
  几何是 min(kp, bk)：expm1 的 ke ≤ bk 时 Wd ≤ 几何的 Wd（不变式；变异"ke ≤ bk + 1 也用基"在 ke = bk + 1 上被它抓到）。
- **执行**：plan.bk > 0 时要一个 k ≥ bk 的基（任何 n：几何不依赖 n；Babai 的 c、τ 等在机器栈上，n ≤ 64：约 1.5 KB），bk = 0 时
  给的基不用。
- **一次调用**：`fp::exp(e, out, z, x, leps, basis)`、`fp::expm1(…, basis)`（api/fp.hpp）：S 核的范围（≤ 512）不读基，以上同
  `fp_exp_fresh`（查询带基）。

## 24. 门、变异、实测和缺口（基）

`tests/gate/fp_exp_basis_gate.cpp`：n = 1、2、7、13、26、64 在 k = 4500（13 另在 4096），查询不分配、恰好报价的帧里建、少一个字节
insufficient；13 建两次字节相同；2..41 的 log 对 plog（承诺的界），43..311 对各自的公式（series/logn.hpp）在 300 limb；每个基的
exp（§20 的检查：参照、精确报价、PROT_NONE）：k 4102、4500 的 [1/2, 1) 两种符号、整数部分 3 和 40、f < B^−2、长 x、到 2^10，64 个
素数时 P、Q 的奇子集积越过一个字；expm1 在 4102（基）和 3500（小 x：基；x ≥ 1：dioph；ke = bk 用基、bk + 1 用 burst）；方法的分界
（4101 dioph、4102..k 基、k + 1 burst）；一次调用；复制的块逐位同结果，改一个字、大小或头 integrity；查询的界（n = 0、65，k 过
上限：unsupported；n = 64、k = 2^22 纯、不分配）。38 个 exp、22 个 expm1 用例，0 失败，最差 0.125·2^leps，2.3 s；ASan、checked
也过。

变异（2026-11-05，14 个）。被抓到：公分母加一、代入的符号、级数粗两个 limb（k = 4096 的全行核对）、P 的字不分批、不查权、点积错一个
limb、拆块的项数少 16 位、不查散列、对的 log 高一个 limb、ke = bk + 1 也用基。存活（只改变快慢，§22）：拆块从第 0 位起、Q 不除以
|b*|²、目标的尺度乘 2、ω 存错。

实测（README 2–4，钉频）：建基 8192 limb 7 个素数 11.2 ms、13 个 18.5、25 个 38.7；exp 在 8192 limb 不带基 10.38 ms，7 个 6.44、
13 个 5.74、25 个 4.85（|x| 在 16..41 时不带基 12.22，带 13 个 5.86）；bh（v4-1105d）basis13 / 不带基 4102..8192 0.538、8193..16384
0.546、16385..32768 0.554、32769..65536 0.577，basis7 0.618–0.691；对 FLINT mp_real（它的 log 缓存已热）约 3.0–3.5 倍。

缺口：
- 静态表的路径（≤ 4101）仍是贪心（§11）：同样的 13 个素数，Babai 在 4102 处深约 30 位（−147 → −177）；静态表加 Babai 的层是
  另一轮。
- n 大时每次调用的 Babai 要 O(层数·n²)（64 个素数、104 层约 0.1–0.2 ms）；25 个以上的素数在实测里不再快（钉频，README 3：
  4102 limb 25 个 1.95 ms、30 个 1.93、40 个 1.97、64 个 2.18；8192 limb 4.84、4.67、4.74、4.96）。
- 浮点的 LLL 没有证明的界：层的质量只影响快慢，σ = 0 的层截断，门的 64 个素数 104 层全部建成。
- 全部推导是新写的，需要独立复核。

## 25. 团队上的块（`run_chunks`、`chunks_part`、`chunk_split`、`part_groups`、`team_one`、`bs_team`、`team_stop`）

（2026-11-06 起：二分、团队分叉、报价和"块分成部分"在 `plan/fexp_parts.hpp`（2026-11-11 起分在它包含的 `fexp_parts_bsplit.hpp`、`fexp_parts_tree.hpp`、`fexp_parts_chunks.hpp` 里）只写一份，按环模板化：实数环（exp、log，
`plan/fexp_parts.cpp` 的 `real_ring`）和旋转环（三角，`plan/ftrig_ring.inc` 的 `rot_ring`）各给分子的类型、叶、单项、合并和因子
的累乘。下面的名字是通用模板的；`chunk_team` 现在是实数环的 `team_one`。算术与此前逐位相同，见
`bench/runs/2026-11-06_dedup/README.md`。）

2026-11-06，主人："then do an optimization pass of multithreading performance of all those transcendental functions"。
推导是**本稿新写**，需要独立复核。

- **独立的因子**：exp(f) = Π exp(x_j)·exp(f_rest)（§12），各块的 num_j/den_j 互不依赖。`burst` 先收集块（`cspec`：u、sb、N、tx、
  代价、swap），再一起跑（`run_chunks`）：一个 rank 时按原来的顺序逐个乘进 up、dn（同样的乘积和截断：结果与以前逐位相同）；
  团队上分成部分（`chunks_part`），每个部分的分子、分母各一个积，在分叉它的部分的 rank 上相乘，根上 up *= U、dn *= D。
  log 的块（fp-log.md §17）两个方向都有：`swap` 的块分子进 dn、分母进 up。
- **代价**（`chunk_cost`）：bs 的第 j 层（从顶数）至多 min(2^j, s) 个 cap 上的乘积，s = N(sb + log₂N)/(64·cap)（满的 T、Q 相对
  cap 的倍数），乘 1 + 8/sb（叶子的份额：顶 limb 的 16 位块 1.45–1.5、32 位 1.27–1.32、64 位 1.13–1.15，更深的 ≈ 1），加 0.5
  （平方表）。2026-11-06 在 8192、32768 limb 上逐块实测（W2 的单块叶子），模型在 10 % 以内。代价只影响快慢。
- **分组**（`part_groups`、`chunk_split`）：二分搜索完工时间 T：比 T 贵的块独占最少的 r ≥ 2 个 rank 使 wt/(0.85·r) ≤ T
  （一块在 2 个 rank 上实测 1.64–1.79 倍），其余按代价从大到小首次适配进单 rank、容量 T 的桶；能放进 w 个 rank 的最小 T。
  剩余的 rank 逐个给最慢的组（单块的组多一个 rank，多块的桶按代价拆成两个）。这些组按 rank 数从大到小分给 rank 较少的
  一半，`exec_fork` 分成 w0 和 w − w0 个 rank；子部分在自己的块和 rank 上重新分组（递归）。只按 load/rank 选拆分点的旧做法
  从不把一个大块单独放到两个 rank 上（32768 limb、W8：最重的块 28 Mc，其余 rank 平均 18 Mc）。
- **一块在 w ≥ 2 个 rank 上**（`chunk_team`、`bs_team`）：平方表的平方在团队上算；二分树至少 `EXP_BS_TEAM_MIN` = 64 项的结点
  分叉，各子部分用自己的 prod、lx、lt 和区（平方表只读共享），合并在结点的 rank 上。合并 T = T_L Q_R 2^(sb(b − m)) +
  u^(m−a) T_R、Q = Q_L Q_R 只要求左段长 m − a 是 2 的幂（pw 表）：所以结点 [a, b) 可以在 a + 2^j 处切（j 从 bs 的 i 起往下至多
  6 级），选使 max(s/w0, (1 − s)/(w − w0)) 最小的 j 和 w0（s = 2^j/(b − a)）。bs 自己的切点会让一边几乎拿走全部项：32768 limb
  顶 limb 第一块 N = 134492 = 2^17 + 3420，2 个 rank 时只快 1.05 倍；按此切 1.79 倍。
  - **误差**：§12 的归纳 e_Q(n) ≤ (2n − 1)ρ、e_pw[i] ≤ (2^i − 1)ρ、e_T(n) ≤ 5nρ 每一步只用到"左段长 2^i、乘 pw[i]"，与 n_L、n_R
    的比例无关：对任意这样的树都成立，num/den 的相对误差界不变（每块 < 2^17 B^−(Wd+2)）。结果与一个 rank 时不逐位相同
    （截断落在不同的结点上），但在同一个界内。
  - **空间**：左段的房间 tl、ql 用 bs 的公式（n = 2^j 项），右段用结点的房间（右段的 T、Q 不超过结点的界）。子部分里的串行
    bs 在子区间 [a', b') 上，深度 d 的结点至多 min(n', 2n'/2^d) ≤ min(N, 2N/2^d) 项：栈在区的栈部分之内（子部分的区不放平方表）。
    checked 构建照旧逐次核对 T、Q 在房间内、栈顶在区内。
- **帧**（`part_quote`、`chunks_bytes`；任意拆分都在报价内）：2026-11-08 起的结构见 §27（叶子宽度、用到时才拿的缓冲区）。
  原来：叶 = prod、ar、lx、lt、cn、cd、cs 加 slot；bnode(w) = max(slot(w), 4 out + max(max_a [bchild(a) + bchild(w − a)], slot(w)))，
  bchild(w) = prod + lx + lt + ar + bnode(w)；部分 part(w) = max(叶的缓冲 + bnode(w)，prod + 4 out + max(max_a [part(a) +
  part(w − a)], slot(w)))（a 遍历 1 .. w − 1）；根 = 2 out + max(bnode(w)，4 out + max(max_a [part(a) + part(w − a)], slot(w)))。
  分叉的子帧来自 `exec_fork` 的两段（各自的报价）。
- **团队上的停止深度**（`team_stop`）：Ds << shift（在 Wd 以内）。块在部分里并行，余项的级数（§13 的 sinh，三角的 sin r、
  1 − cos r，atan、atanh 的级数）的标量步主要在一个 rank 上：W8、65536 limb 的 sin 级数占 15 %，atan 23 %。shift 实测 0 .. 3
  （4200、16384、65536 limb，8 和 16 个 rank）：exp 2（0.82–1.00 倍于 0）、log 1（0.93–1.00；它的读数副本随停止深度变长，
  2、3 慢）、sin/cos/tan 1（0.84–0.96）、atan 2（0.73–0.92）。报价不变：更深只让级数更短；块的界对任意深度成立（`arena_of`
  覆盖 D ≥ 1 的所有块，`chunk_specs_max` 覆盖全部加倍层）。
- **顶 limb**：团队上按 16、16、32 位拆（`TEAM_SPLIT`；W8 −5 .. −8 %、W16 −10 .. −17 % 对 32 + 32），一个 rank 时照旧 32 + 32。
- 门、实测、变异：`bench/runs/2026-11-06_mt/README.md`。

## 26. 省内存的一级（`fp_exp_method::lean`，2026-11-07，p(n) 的第 2 项）

burst 的预算阶梯后面加一级，只用于 exp，不用于 expm1。

**和 burst 的区别：**
- **几何：** `geo_of(k, M_LEAN)`。只开 bit-burst 用得到的缓冲区：y、级数工作区、s、sh、q、root、v 都只占 1 个 limb，其余同 burst。
- **块依次跑：** `ctx::serial`。`run_chunks` 和 `bs_team` 都不分叉，二分在一个 rank 上做，乘积仍在 team 上（slot 按 team 的宽度规划）。
- **一直走到 Wd：** 块从 f 的顶部一直取到底，`burst` 的 Dend = Wd。之后 f 全是零，余下的级数就是 exp(0) = 1，所以没有 sinh 级数，也没有开方。

**误差：**
- §18 的块误差界对任何深度都成立。§25 已经用过这一点：team 上 burst 的停止深度可以更深。
- 少了 sinh 级数的那一项误差，所以界只会更小。
- 门禁实测 lean 与 burst 的结果逐位相同：ladder_gate、fp_exp_huge_gate、fp_team_gate 都在恰好等于报价的帧里跑 lean。

**报价：**
- 自有缓冲区（lean 的布局）加上：乘积的 slot、商的除法（k + 3、cap + 1 两种形状），二者取大；
- 不再加开方，也不再加 team 各部分（`chunks_bytes`）。

**阶梯：**
- 限额低于 burst 的报价、但 lean 的报价更小时，给出 lean；
- 再低就报 insufficient，needed 是 lean 的报价。

**实测（2026-11-07 探针；V = 结果值，W1 在 CPU 3，W4 在 CPU 2–5）：**

| 尺寸与宽度 | burst | lean | 时间 lean ÷ burst |
|---|---|---|---|
| W1，2¹⁶–2²² limb | 59–53.5V | 40–34.5V | 1.05–1.06 |
| W4，2¹⁶–2²⁰ limb | 230–204V | 44–35V | 1.73–1.30 |

W4 在 2²² limb 没有可用的数：那次探针与 CPU 2–5 上别的工作重叠（burst 110 s，比 W1 的 27 s 还慢），不作数，要重测。

**剩下的大头：** 二分的 arena（约 11.5V），以及乘积 slot 或除法的帧（各约 12V），见 `docs/design/partitions.md` §10。

**先算右半（`bs_rf`，lean 的二分）：**
- 树的形状不变，仍在 m = a + 2^i 处分开；每个节点的值、合并的算式（乘积先进工作缓冲区，再写 out，所以 out 可以与 TL 共用）、截断都不变，所以结果与 burst 逐位相同。ladder_gate 和 fp_exp_huge_gate 都核对了这一点。
- 只是先算右半，放在 arena 上挂起，左半直接算进调用者的空间。
- 挂起的部分至多是节点项数的一半：深度 d 处至多 N/2^max(d,1) 项，而原来的界是 2N/2^d。这就是 `arena_of(…, right_first)` 的界，检查版对它断言。
- 实测（W1，CPU 3）：2¹⁶ limb 40.1V → 37.9V，2¹⁸ limb 35.9V → 33.6V，2²⁰ limb 34.6V → 32.3V，时间不变。
- 剩下的 arena 主要是折叠了整数部分的顶块（2²⁰ limb 时 N₀ 约 4M 项）和它的幂表。

**lean 乘积（2026-11-07，NTT48 的省内存一级，`docs/proofs/exact-integer.md#ntt`）：**
- lean 之后阶梯再试两级：slot 里 L 层的线性乘积按素数分组，每组 2 个、再每组 1 个（`mul_rule::ntt_lean`，计划里记在 `ntt_lean`）；
  商的除法用自有缓冲区剩下的限额报价，它里面的乘积走各自的阶梯。
- 乘积是精确的，分组不改变任何值，所以结果与 lean、burst 逐位相同。
- 只有某一级的报价比上一级小时才取它：Flat 的乘积（每个操作数到约 2²² limb）没有分组，这时这两级不出现。
- 实测 2²² limb W1：lean 32.17V，lean 乘积分 2 组 31.64V（时间 25.6 s → 26.3 s，逐位相同）。限制它的是商的除法（2²² limb 约 11.5V，
  2²³ 起至少约 7.8V：它的中间积和自有缓冲区），不是 slot。

**分段的缓冲区（2026-11-08）：**
- lean 的布局分两段。先取除法要留的：T、NUM、DEN、商 div、cd、cs（epow 里 e 的分母和分子），以及只占 1 个 limb 的那些；
  再把块要用的 prod、ar、lx、lt、cn 作为一段一次取下，段内各缓冲区按 64 字节对齐切开（`chunk_layout`）。
- 两次除法（epow 的 e、最后的 NUM / DEN）前后没有块的值要跨过去：e 的分子分母在 cs、cd，商在 div，都在第一段。
  所以 `fparts::divide` 先把栈退回到块段的起点，除法的帧就落在块段原来的位置；除法返回后再取一次同样大小的块段，
  地址不变（帧的取用是确定的；`release_chunks` 断言块段是除法前帧上最后取的、再取回原处）。
- 报价：第一段，加上 max(块段 + slot 的乘积，两次除法)（`lean_quote`）。除法的限额是总限额减去第一段。

**幂表的上半按需求（2026-11-08）：**
- lean 的幂表只存长度不超过 cap/2 的项（`powers`）；更高的项 u^(2^i) 在用到它的合并里现算：从最后一项存下的起，
  用同一个 `vmul` 就地连续平方，截断与建表时相同，所以值逐位相同；临时值在 arena 的顶上，cap + 1 个 limb。
- 用到这些项的节点项数大于 (cap/2 − 1)/L，深度 d 处的节点至多 2N/2^d 项：折叠的顶块（L = 1）只在 2N₀/2^d > cap/2 − 1 的深度，
  其他块（L·N ≤ Wd + 2）只在 d ≤ 1。`arena_of(…, lazy)` 的界：存下的项（每项是前一项的两倍，至多 cap 加每项一个 limb），
  加上 max(整个挂起栈，到那个深度为止的挂起栈 + cap + 1)。检查版断言临时值在 arena 内。
- 代价：每块的顶上几次合并多做一两次 cap 长的平方。

**实测（2026-11-08，W1，CPU 3，x 的整数部分约 2.6·10¹⁰，走 epow；与 burst 逐位相同）：**

| 尺寸 | burst | lean | lean + 乘积分 2 组 |
|---|---|---|---|
| 2¹⁸ limb | 54.9V，1.05 s | 31.2V（峰值 29.2V），1.09 s | — |
| 2²⁰ limb | 53.6V，5.66 s | 30.5V（峰值 28.5V），5.91 s | — |
| 2²² limb | 53.5V，30.6 s | 30.4V（峰值 28.4V），31.7 s | 26.8V（峰值 24.5V），32.8 s |

- 2²⁰ 以下 slot 的乘积是 Flat，没有分组的一级。
- arena 的界（cap 的倍数）：2²⁰ 9.30 → 7.48，2²⁹ 8.77 → 7.14。
- 推算 2²⁹ limb（p(10²⁰) 的 exp(C)）：第一段约 6V，块段约 12.1V，slot 分 1 组 6.9V，报价约 25V；除法 8.7V 在块段的位置上。

**合并不用工作缓冲区，leaf 的空间收小（2026-11-08）：**
- lean 的先右二分里，合并 T = T_L·Q_R·2^(sb·n_R) + u^(2^i)·T_R 在 T 自己的空间里做（`real_ring::merge_rf`）：
  第一项的截断乘积直接写过 T_L（`vmul` 在乘积算完以后才拷贝）；T ≥ 第一项，所以放得下。
  第二项留在 slot 的输出空间里（`vmul_view`），再原地加上（`vadd_in`：两项从 lo 起的 limb 精确相加，trim、cut 与 `vadd` 相同）。
  值与原来的合并逐位相同。
- 于是 lx、lt 只给 leaf 用。leaf 只在 L ≤ 8 时出现，这时 D ≤ 8（burst 的块里 L = D，或者顶块 D = 0、L = 1），
  它的整数 n(sb + L + 1) + 16 不超过约 370 个 limb。lean 的 leaf 空间取 `LEAF_ROOM` = 640，`is_leaf` 也按这个空间判断（实际不改变任何判断）。
- 实测 2²² limb W1：lean 30.4V → 28.4V，lean + 乘积分 2 组 26.8V → 24.8V（峰值 22.5V），逐位相同。
- 陷阱：三角的 geo 把函数编号放在 method 里，asin 的编号恰好等于 M_LEAN；所以 lean 用 geo 里单独的 `lean` 标志，不看 method。

## 27. team 上块与分叉的内存（叶子宽度、用到时才拿的缓冲区，2026-11-08）

主人 2026-11-08："你先对着比较小的点继续做一下优化吧，看看还有什么能做的，特别是多线程内存占用"。§25 的报价在 16 个 rank 上约
670–770V（V = Wd limb），每个 rank 约 42V，比一个 rank 的整个 exp（约 50V）少不了多少。拆开看（182000 limb，16 个 rank）：
16 个叶子各约 24V（slot 10.7V、arena 7.9V、prod 2V、cn/cd/cs 3V），15 个内部节点各约 19V。二叉树有 w 个叶子就有 w − 1 个
内部节点，所有叶子同时在算，内部节点的缓冲区同时都在。

**1. 内部节点用到时才拿（与原来逐位相同：只是缓冲区的位置）。**
- 二分里分叉出去的子节点（`bs_fork_part`）：先按 `bs_forks`（与 `bs_team` 的判断相同）看它会不会再分叉。会：什么都不拿，
  它的子节点算完后才在同一个帧里拿 prod 做合并（`bs_team`：合并只用 prod 和 slot，表是块的完整表，不现算）。不会（叶子、
  不足 `EXP_BS_TEAM_MIN` 项）：照旧拿 prod、NW 个工作缓冲区和区。
- 块的分份（`chunks_part`）：一个分成两半的份不在开始时拿 prod（三角还有 cmul 的 t0..t3、w[2]、w[3]），子份算完后才拿
  （环的 `merge_take`）。
- `exec_fork` 的子帧在 join 时退还（frame_scope），所以之后在同一个帧里拿到的就是子帧原来的地方。

**2. 一个份只算一块、而且块的顶层节点会分叉时，只留幂表。**
- 这种份（`fork_child` 的 leafbufs、不是叶子）按 prod、cn、cd、cs、区、工作缓冲区的次序拿（三角：prod、t0..t3、w[2]、w[3]、
  cr、ci、cq、区、w[0]、w[1]），记 `arena_tail`。
- `chunk_tq`（team 上）建完幂表后，如果顶层节点分叉，就把帧退回到表的末尾：区的其余部分（左段的栈）和工作缓冲区都还给
  帧，分叉的子帧从那里开始。顶层节点分叉时不用栈和工作缓冲区：子节点用自己的。
- **幂表的界**（`arena_table_of`）：就是 `arena_of` 里表的那一项，max(t0, t1)：折叠的块（u 一个 limb，N ≤ N0 项）每项
  min(cap + 1, 2^i + 1)，更深的块（L N ≤ Wd + 2）从大到小每项 min(cap + 1, (Wd + 2)/2^j + 1)，`powers` 的每一项都在其中。运行时
  核对表的末尾在界内（`SBN4_INVARIANT`，所有构建都查）。`arena_of` 原来就是"栈 + 表"，这里只是分开用。

**3. 分叉的子节点的区不放表。** 它们用块的表（只读），自己的区只放待合并的值：`arena_of(…, table = false)` = 两族的栈部分
（左段先：`arena_fork`；lean 的叶子右段先：`arena_fork_leaf`；三角两倍加 64，与它的区一样）。§25 的"空间"一段本来就是这样论证的
（"子部分的区不放平方表"），原来的报价多算了表。

**报价**（`part_quote`）：
- bfork(w, own) = 2(NT + 1) out + max(max_a [bchild(a) + bchild(w − a)], own + slot(w))（分叉的节点：子节点的输出，然后两个子节点同时，
  或合并：own 是还要拿的 prod）；bnode(w) = max(slot(w), bfork(w, 0))（顶层，prod 在调用者的缓冲区里；w < 2·lw 时 slot(w)）。
- bchild(w)：叶子（w < 2·lw）= prod + NW 个工作缓冲区（lean：`LEAF_ROOM`）+ 不带表的区 + slot(w)；否则 max(prod + NW·lx + `arena_fork`
  + slot(w)，bfork(w, prod))。
- one(w)（一块的份）= 缓冲区 − 尾 + max(尾 + slot(w)，表 + bfork(w, 0))，尾 = 区 + NW_TAIL 个工作缓冲区。
- part(w) = 叶子时 `bufs_leaf` + slot(w)，否则 max(one(w)，2 NO out + max(max_a [part(a) + part(w − a)]，prod + merge 的临时空间 + slot(w)))。
- 根（`chunks_bytes`）不变。

**叶子宽度 lw（`leaf_w_for`，ctx::leaf_w，计划的 `leaf_w`）：**
- 一份的 rank 数小于 2·lw 时是叶子：它的块一个接一个算，乘积在它自己的 rank 上（slot 按它的宽度规划）；分叉的子节点也一样，
  它的子树一个节点接一个节点算。
- 份和分叉在 lw 个 rank 的整数倍处切开（`chunk_split` 按 lw 个 rank 一组，`bs_team` 的 w0 取 lw 的倍数），余下的 rank 归第二部分。
- 实数环的叶子（exp、log）用 lean 的二分：先算右半（`bs_rf`）、幂表高于 cap/2 的项在合并时现算（叶子自己建表时）、合并在 T 自己
  的空间里（`merge_rf`），缓冲区按 lean 的大小：arena 取 `arena_of(…, right_first, lazy)`（geo 的 `arena_leaf`），leaf 空间
  `LEAF_ROOM`。这些都与原来的值逐位相同（§26）。转动环（三角）的叶子仍是原来的缓冲区。
- 块的因子按叶子分组相乘，乘的次序随 lw 变；§25 的误差界对任何分组都成立，所以结果在误差之内，但不同 lw 之间不逐位相同
  （与不同宽度之间一样）。
- 规则：team 宽度 ≥ 8 且工作 limb ≥ 2²⁰ 时 lw = 2，否则 1。实测（fp exp，三个版本交替两轮，中位数相对 lw = 1）：16 个 rank 在
  1.8M limb 时 1.00、5.8M 时 0.85，8 个 rank 1.02、0.95；182K、578K limb 时 1.13–1.21，4 个 rank 1.20–1.38，所以那里取 1。lw = 4、8
  更省内存，但慢 0–85 %。
- **阶梯：** burst 的报价超过限额时，先试叶子宽度 2、4、8（大于规则给的、且 team 至少有两个这么宽的叶子），每级只在报价更小
  时出现，然后才是 lean 的几级。fp_team_gate 在 4 个和 8 个 rank 上沿着阶梯每一级都执行，并与一个 rank 的结果比较。

**块的帧（`chunks_bytes`，182000 / 1830000 limb，16 个 rank）：** 原来 626V / 561V（lw = 1），1–3 之后 440V / 388V；lw = 2 时
299V / 298V → 219V / 224V。端到端见 `bench/runs/2026-11-08_mtmem/README.md`。
- 门：fp_team_gate 的 4、8 个 rank 走到了"只留幂表"（实数环 w = 2、3，三角 w = 2；临时计数核对过），native、checked、asan、tsan
  通过；fp_team_extended 通过。
