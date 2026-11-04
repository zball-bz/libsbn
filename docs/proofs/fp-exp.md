# fp exp、expm1：误差界

内核：`src/core/fp/exp.cpp`（`sbn4_fp_exp`、`sbn4_fp_expm1`；§1–§9）；512 limb 以上：`src/plan/fexp.cpp`（`plan::fp_exp_query`、
`fp_exp_execute`、`fp_exp_fresh`，`plan/fexp.hpp`；公开的 `fp::exp`、`fp::expm1` 在 `api/fp.hpp`；§10–§17）。表：`src/core/fp/gen/elem_tables.hpp`（`tools/gen_fp_elem_tables.py`，
每项是精确的下取整，生成器用整数级数并逐项计误差，`--check` 进构建）。契约：`src/core/fp/kernel.hpp` 的 exp 段、`format.hpp`
的 `exp_need`、`expm1_need`、`expm1_tiny`，契约 04。设计：`docs/design/functions.md` 4.2、7 的第 3 步。2026-11-04 新写，全部推导
都是**本稿新写**，需要独立复核；**经验**标的是采样或观测。

## 记号

B = 2⁶⁴。L2 = ⌊(leps − 2)/64⌋，单位 = B^L2 ≤ 2^(leps−2)；契约 |z − f(x)| < 4 单位 ≤ 2^leps。`exp_top(x)` 是 exp(x) 的 limb 指数的
上界（exp(x) < B^e_top），O(1)，从 x 的最高 limb 用 binary64 加余量算，至多比真值大一：此时结果的最高 limb 为 0，去掉（结果长度
n ≤ need）。k = e_top − L2；k ≤ 0 时返回零（exp(x) < B^L2）。|x| ≥ B 时正数的 e_top 是 2^60（超出格式，S 层的 k 上限拒绝），负数是
−2^60（结果为零）。S 层：exp_need ≤ 512；expm1 的 exp_need ≤ 512，或者 `expm1_tiny` 且 expm1_need ≤ 512（§5）。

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
  = 1 单位），mulhigh 1；整数 limb t0、t1 乘 P_m 用 addmul_1（精确），d 不变。最后 ⌊T/d⌋（64 limb 起四条链交错：同一个
  下取整）。T/d ≤ 2，d < 2^64：T < 2^65，两个整数 limb。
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

## 6. 无表路径（已删，2026-11-04）

逐位表做到 520 limb 以后，S 层的每个 W（≤ k + 2 ≤ 514）都在表内，无表路径（u = t/2^h、级数、h 次平方）不再可达，删掉了
（78bd3176 里有它和它的推导）。512 limb 以上见 §10。

## 7. 栈

`core::fp::exp_stack_bytes(k)` = 4096 + 264k（`kernel.hpp`），加 entry 的 const 256。**经验**：2026-11-04 第二轮在每个 k = 1..512 上量
（exp 和 expm1，x 小于 1 和约为 5；先调用一次：第一次调用的延迟绑定会在栈上存 AVX-512 状态，不算 exp 的）：峰值 / 界 ≤ 0.90
（k = 12，x < 1：通用路径的固定部分），最大峰值 84,460 B（界 139,520 B）。通用路径的 alloca：frac_ws(W, m) = max((m + 5)(W + 3),
prod_ws(W)) + 8 个 limb（m ≤ 6），乘积形式的全积另有 mul_u52 的栈（L ≤ (W + 1)/2）。门在 k 1、3、12、13、24、25、71、72、73、
256、511 上核对。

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
- div1 块边界的保存、shift_add 的高位进位：随机测试覆盖不到（见 §8），正确性靠推导。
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
6. NUM = P·Y·Π num_j，DEN = Q·Π den_j（t' < 0：exp(|t'|) 的各部分换到另一边：NUM = P·Π den_j，DEN = Q·Y·Π num_j），每次乘积截到
   cap 个 limb（向下，相对 < ρ = B^−(cap−1) ≤ B^−(Wd+2)）。DEN 在低端补零到 cap 个 limb（值不变：报价的除数形状）。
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
- **项数**：N 是使 (N + 1)·64D + lg((N + 1)!) ≥ 64(Wd + 1) + 4 的最小 N（lg 是 log₂ 的 double 和）：x_j < B^−D，余项
  Σ_(n>N) x^n/n! < 2^(−64(Wd+1)−4)(1 + 1/N) 相对于 exp(x_j) ≥ 1。D ≥ 1 时 N ≤ Wd + 2 < 2^13。
- **二分**：[a, b) 上 Σ_(n=a+1..b) x^(n−a) a!/n! = T/(Q B^(s(b−a)))，s = D + L，Q = Π_(i=a+1..b) i。合并（左段长 2^i，m = a + 2^i）：
  T = T_L Q_R B^(s(b−m)) + u^(2^i) T_R，Q = Q_L Q_R；u^(2^i) 是平方表 pw[i]。叶子（u 一个 limb、b − a ≤ 32、33 s ≤ cap）：Horner
  T_i = u(Q_(i+1) B^(s·len) + T_(i+1))、Q_i = (i + 1)Q_(i+1)，精确（X 至多 32 s + 14 + 2 ≤ cap + 80 个 limb：Q 在 32 项上 < 2^800），
  最后截到 cap。exp(x_j) = num_j/den_j，den_j = Q B^(sN)，num_j = den_j + T。
- **截断**：每个值是 m·B^e，乘积和和都截到 cap 个 limb（向下）：乘积相对 < ρ，和（两者非负，窗口低端 ≥ top − cap − 1：丢掉的
  < 2 B^lo，和 ≥ B^(top−1)）< 2B^−cap，再截 < ρ。相对误差沿乘积相加，正数之和的相对误差不超过各项的最大值：对 n 项的节点
  e_Q(n) ≤ (2n − 1)ρ、e_pw[i] ≤ (2^i − 1)ρ、e_T(n) ≤ 5nρ（归纳：max(5n_L + 2n_R − 1, n_L + 5n_R) + 3 ≤ 5n）。num/den 的相对误差
  < (7N + 2)ρ < 2^16 B^−(Wd+2)，加上余项：每块 < 2^17 B^−(Wd+2)。
- 空间：T、Q 的空间 cap + 2，每层两个挂起的左值（DEPTH = 26 层：N < 2^25），平方表 DEPTH × (cap + 1)，叶子两个 cap + 80，块的 num、den
  各 JMAX = 6 个 cap + 2。乘积都在 slot（cap × cap）之内。
- J 按 W 实测（`chunks_of`：W ≤ 1120 不用块，≤ 1360 两块，以上三块；2026-11-04，bench/runs/2026-11-04_exp_large README 3）；运行时
  按运行的 W 选（expm1 的 W 可以小于计划的）。

## 13. 余下的级数：sinh，exp = sinh + √(1 + sinh²)（`exp_sinh`）

f = f_rest < 2^−R，R = f 的前导零位数（f = 0：y = 1 精确）。|t'| < 0.7（§11）：f < 0.7 < asinh 1，sinh f < 1（加法没有个位进位）。
- s = hmul(f, f)（精确乘积的高 Wd 个 limb：下取整，< 1 个单位），s < 2^−2R。S = Σ_(n≤N) s^n/(2n + 1)!：`series_rect`（§3）以 2R 为它
  的 R、mult(j) = (2j + 2)(2j + 3)，hmul 是精确的下取整（误差 < 1，§3 用的是 mulhigh 的 < 2），系数和 < 1.18（§3 的 1.72 更宽）：
  e_s < 13 个 B^−Wd 单位；s 的误差经 dS/ds < 0.2 传上来 < 0.2。N 是使 (N + 1)·2R + lg((2N + 1)!) ≥ 64 Wd + 3 的最小 N：余项
  < 2^(−64Wd−3)/12。块长 m = ⌊√(2N/3)⌋ 夹到 [4, 32]、≤ N + 1（m < 4 只在只有一块时：§3 的 Σ_(b≥1) 为空）。R = 0 也成立
  （s < 1：误差不放大，块不缩）。
- sh = f + hmul(f, S − 1)：sinh f = f S，误差 < 1 + 13.2 f。
- r = √q，q = 1 + hmul(sh, sh)（误差 < 1 + 2 sh·err(sh)，√ 的导数 ≤ 1/2），fp sqrt 的 leps = −64 Wd + 2：< 4 个单位；补齐形状时
  （§15）在 g.Wd 上算再丢掉 −Wd 以下的 limb：< 1 + 4/B。所以 r 的误差 < 5 + (1 + 2 err(sh))/2。
- y = sh + r：∂(sh + √(1 + sh²))/∂sh < 1.71，err(y) < 1.71 err(sh) + 5.5 + err(sh) < 2.71(1 + 13.2·2^−R) + 5.5 < 36（R ≥ 0），R ≥ 64 时
  < 8.3。

## 14. expm1（`run`、`minus_one`、`tiny_expm1`）

- **exp 的 limb 数**：expm1 的网格 L2 = expm1_top − k 上 exp 要 ke = exp_top − L2 个 limb。|x| ≥ 1：x > 0 时 ke = k，x < 0 时 ke ≤ k
  （≤ 0：exp 为零，结果是 −1 的那种）。|x| < 1、不是 tiny：x > 0 时 ke = 1 − expm1_top + k ≤ 1 − x.e + k，x < 0 时 ke = −x.e + k；
  不 tiny 即 4z < −64 L2 + 8（z ≥ −64 x.e）给 −x.e < (64k + 8)/192：ke ≤ ⌊4k/3⌋ + 2 < kmax = ⌊4k/3⌋ + 3（`expm1_exp_limbs`，不变式）。
  计划按 kmax 的几何报价，运行在 ke（≤ kmax）上：exp 的误差（§10）< 1.01 个 L2 单位。
- **减一**（`minus_one`，和 S 层 §5 相同）：1 = B^(−L2) 个单位（L2 > 0：1 在网格之下，直接用 exp 的值，再差 < 1）；减法精确，取反
  的情形同 §5，超过 k 个 limb 时输出 B^k − 1（向真值移动）：合计 < 2.1 个单位。
- **tiny**（`expm1_tiny`：x + x²/2 + x³/6，余项 |r| < 2^(64L2−8)/24，§5）：在网格 G = L2 − 1 上的整数运算，乘积在 slot 上精确；x 在乘积里截到
  它的高 nt = min(n_x, k + 3) 个 limb（相对 < B^−(k+2)）：x² 的误差 < 2B^−(k+2) x² < 2B^(L2−2)（x² < B^(2 expm1_top)，expm1_top ≤ 0）；
  x² 的网格 G 以下丢掉 < 1；x³ = (x² 的高 nt 个 limb)·x_t，网格 G 以下丢掉、div1 除以 6 的下取整：< 3；x 本身 G 以下丢掉 < 1：合计
  < 5 B^G + |r|，再截到 L2：< 1.01 个 L2 单位。x < 0：|expm1 x| = |x| − x²/2 + |x|³/6 − …（x²/2 < |x|/2：没有借位溢出），结果的符号
  是 x 的。

## 15. 帧和报价（`needs`、`fp_exp_query`；契约 05）

- **自有的缓冲**：`layout` 按顺序列出（T、t、acc、y、series_rect 的 ws、s、sh、q、root、slot 的输出、P、Q、平方表、挂起的左值、
  叶子的两个、块的 num/den、NUM、DEN、商、expm1 的 exp 和 tiny 的 x²、x³），报价和执行用同一份列表（take_bytes 的对齐相同）。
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
- **expm1**：几何按 kmax（§14），ke < kmax 时形状都比报价的小，同上。
- **一次调用**（`fp_exp_fresh`）：need ≤ 512（且 expm1 时 exp_need ≤ 512）走 S 内核；否则在帧的房间里查询：insufficient（needed 在
  (房间, 报价] 之内：限额不足时子查询提前返回，needed 是已经算到的部分）、unsupported（k 超过 4101，expm1 的 kmax 超过 4101 即
  k > 3074），否则执行。z、out 在失败时不动。

## 16. 门和变异（计划层）

`tests/gate/fp_exp_large_gate.cpp`：参照是 §8 的门自己的大整数实现（`tests/support/exp_ref.hpp`，h = 10 与 √need 位中较大者，
约 √need 项），核对 |z − f(x)| + 参照误差 < 2^leps，z 在 L2 上规范、至多 need 个 limb，expm1 的符号。k = 513、514、520、600、768、1021、
1536、2049、3074、4096（expm1 到 3074，两者再上一个 unsupported）：[1/2, 1) 两种符号，短 x 到 40，长 x（3k 个 limb），x 到 2^10，log 2 的整数倍附近；expm1 的
tiny 和略大于 tiny 的 x（exp 的 limb 到 4k/3）。每个计划在恰好报价大小、末端是 PROT_NONE 页的帧里执行；限额 = 报价给同一个计划，
少一个字节 insufficient 且 needed = 报价；**计划形状的开方和除法**（§15）：门用公开的查询（和一份 geo_of 的副本）找第一个运行形状
超出房间的 expm1 (k, W)（现行表：k 745、W 923），在那里执行；一次调用：不分配，半个报价的帧 insufficient 且 z 不动。153 个 exp、
179 个 expm1 用例，0 失败，最差 0.125·2^leps，3.8 s；ASan 2.6 s（慢模式：k ≤ 1536，k ≤ 1024 每种用例两次）、checked 3.8 s 也过。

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
