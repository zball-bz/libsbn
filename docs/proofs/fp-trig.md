# fp sin、cos、tan、atan、asin、acos、atan2：误差界

内核：`src/core/fp/trig.cpp`（S 层，k ≤ 504）。表：`src/core/fp/gen/trig_tables.hpp`（`tools/gen_fp_trig_tables.py`），每项是精确的下
取整：π/4、2/π 各 1040 limb，atan(2^−i)（i ≤ 320）520 limb，tan 的系数 T_j 32 limb；log 的 `inv_odd`（elem_tables）。级数：
`src/core/fp/exp_parts.hpp` 的 `series_rect2<Alt>`、`series_odd<Alt>`。设计：`docs/design/functions.md` 4.4、4.5。实测：
`bench/runs/2026-11-05_trig/README.md`。门：`tests/gate/fp_trig_gate.cpp`（参照 `tests/support/trig_ref.hpp`）。

2026-11-05 新写，推导都是**本稿新写**，需要独立复核；FLINT 的数字来自读码摘要（README §1）。

## 记号

B = 2⁶⁴。L2 = ⌊(leps − 2)/64⌋，单位 B^L2 ≤ 2^(leps−2)，契约 |z − f| < 4 个单位 ≤ 2^leps。工作在网格 G = L2 − 1（一个守护 limb），
W = −G 个小数 limb（tan 在极点附近更多，§8）。"单位"不加说明时指 B^−W。

## 1. 结果的大小（`format.hpp` 的 `*_top`，tan 的 `sbn4_fp_tan_top`）

- sin：|x| < 1 时 |sin x| ≤ |x| < B^x.e；否则 |sin x| < 1（x ≠ 0 是有理数，sin x = ±1 不可能）：e_top = x.e 或 0。
- cos：x ≠ 0 时 |cos x| < 1：e_top = 0。值贴近 1 时截成 B^k − 1（`cut`），差 < 1 个单位。
- atan：|x| < 1 时 |atan x| ≤ |x|；否则 < π/2 < B：x.e 或 1。
- asin：asin 在 [0, 1] 上是凸的，asin x ≤ (π/2) x：e_top = x.e，π/2 乘 x 的顶 limb 可能到 B 时加一；|x| = 1 时 1。acos：1。
- atan2(y, x)：x > 0 时 |atan2| ≤ |y/x| < B^(y.e − x.e + 1)：min(1, y.e − x.e + 1)；x ≤ 0 时 ≤ π：1；y = 0、x > 0 时为零。
- tan：
  - |x| < 1：tan 在 [0, 1] 上凸，|tan x| ≤ tan(1)|x|：x.e，tan(1) 乘顶 limb 可能到 B 时加一；
  - 否则按 §2 在 P = 4, 8, … limb 上约化：a 偶时 |tan| = tan v < 1：0；a 奇时 |tan| = cot v < 1/v；v 的顶非零 limb 在 B^−(lz+1)、
    且 ≥ 2 时 1/v < B^(lz+1)：lz + 1，否则 lz + 2（至多高一，前导零 limb 去掉）。v 的计算误差 < 2B^−(P+2)，要求 lz + 3 ≤ P，否则 P 加倍。
- **tiny**（`trig_tiny`：|x| < 2^−z，5z ≥ −64 L2 + 8）：sin x − (x − x³/6)、atan x − (x − x³/3)、tan x − (x + x³/3)、
  asin x − (x + x³/6) 的绝对值都 < |x|⁵ < 2^(64 L2 − 8)，在网格 G 上按整数算（log1p 的 tiny 路径的写法，x³ 延伸到 G 再除），合计
  < 1.01 个 L2 单位。

## 2. 约化（`reduce_pi2`）

m = max(0, x.e)，WR = W + m + 2：
- X = ⌊|x| B^WR⌋（低于 B^−WR 的部分丢掉：< 1 个 B^−WR 单位）。
- PI2 = 2⌊π/4 · B^WR⌋：π/2 B^WR − 2 < PI2 ≤ π/2 B^WR。表有 1040 limb：W ≤ 520、m ≤ 512 时 WR ≤ 1034。
- q 的估计：X 的高 m + 2 个 limb 乘 2/π 的高 m + 2 个 limb，取积的整数部分：两处截断都向下，q_est ≤ q，至多低几；之后 X −= q_est·PI2，
  当 X ≥ PI2 时再减（至多 8 次，checked 构建验证 X 没有变负）。
- t = X − q·PI2 ∈ [0, PI2)：和 |x| − q π/2 的差 < 1 + 2q 个 B^−WR 单位 < 2 B^(m−WR) = 2 B^−(W+2)。
- 折叠（FLINT `sin_cos.c` 的象限表）：t > π/4 时 v = PI2 − t，a = q + 1 mod 4，s = −1；否则 v = t，a = q mod 4，s = +1。
  |x| = a π/2 + s v；sin x = [s sin v, cos v, −s sin v, −cos v][a]，cos x = [cos v, −s sin v, −cos v, s sin v][a]，x < 0 只翻 sin。
- v 取高 W 个 limb：再差 < 1 个单位。合计 v 的误差 < 1.01 个单位。

## 3. 级数

**交错的矩形分裂**（`series_rect<Alt>`、`series_rect2<Alt>`、`series_odd<Alt>`，m 为偶数）：块内从高到低 H_i = P_i − H_(i+1)/mult(bm + i)，
H_m = P_m K_(b+1)。因为 u/mult < 1，|H_(i+1)|/mult < P_(i+1)(1 + u)/mult ≪ P_i，所以每个 H_i > 0；块边界的符号是 (−1)^m = +1。实现：每项之前
把 T（W_b + 2 个 limb，模 B^(W_b+2)）取反再加 P_i d，结果在 [0, B^(W_b+2)) 内时两补数的进位正好丢掉。`series_odd` 同理，H'_i =
(−1)^i H_i = P_i/(2j + 1) − H'_(i+1) > 0。误差和不交错的版本相同（fp-exp.md §3、fp-log.md §3.2），取反是精确的。

**sin r、1 − cos r**（`sin_cos_series`）：u = r²，S1 = Σ (−u)^j/(2j + 1)!（比值 (2j + 2)(2j + 3)），G1 = Σ (−u)^j 2/(2j + 2)!
（比值 (2j + 3)(2j + 4)），两个和共用幂（`series_rect2`）。项数 N 取 (N + 1) Ru + lg((2N + 2)!) ≥ 64 W + 4 的最小值（u < 2^−Ru）：sin 的尾项
< 2^−(64W+4)，1 − cos 的更小。sin r = r S1，1 − cos r = u G1/2。

**tan r**（定长内核，`tan_ser`）：tan r = r + r z H，z = r²，H = Σ_(j≥1) T_j z^(j−1)，T_j < 1 递减；r < 2^−(R−1)（§4），项数 N 取
(2N + 3)(R − 1) ≥ 64 W + 4，尾项 < r^(2N+3)/(1 − r²) < 2^−(64W+3)。第 j 步只在高 w_j = W − ⌊(j − 1) 2(R − 1)/64⌋ 个 limb 上做（下面的部分
贡献 < 1 个单位），每步 mulhigh 少 0 或 1、表项下取整少 < 1：合计 < 2N + 2 个单位。

**atan t'/t'**（`atan_ser`、`series_odd<Alt>`）：Σ (−u)^j/(2j + 1)，系数是 `inv_odd` 的 ⌊B^n/(2j + 1)⌋；交错和的尾项 < 第一项 u^(N+1)；
步宽同上（Ru = 2(R − 1)）。

## 4. 旋转（sin、cos、tan）

**贪心：** θ = v/2（sin、cos，θ ≤ π/8）或 θ = v（tan，θ ≤ π/4）。A_i = atan(2^−i)。atan 在 [0, ∞) 上凹，所以 A_(i−1) < 2 A_i；θ < 2 A_1
（0.927），归纳得每一步之后 u < A_i（exp 的 log(1 + 2^−i) 用的是同一个性质，fp-exp.md §2.2）。表项是下取整，每减一次多留 < 1 个单位：
最后在 A_R 上再减（至多 2 次，或到不再 ≥ A_R），余量 r < A_R + R 个单位 < 2^−(R−1)。窗口版（`reduce_window`）的决策和逐步精确版相同，
只是减法按窗口汇总（fp-exp.md §2.2）。

**旋转回去：** (x, y) 从 (cos r, sin r)（通用路径）或 (1, tan r)（定长内核，半尺度 (1/2, tan r/2)）开始，每个用过的 i 乘 (1 + i 2^−i)：
(x, y) ← (x − y 2^−i, y + x 2^−i)，移位向下取整，每步每个分量差 < 1 个单位；因子可交换，次序任意。于是
(x, y) = |w| (cos θ*, sin θ*)，θ* = Σ_used A_i + r 是表项（下取整）之和加 r，和真的 θ 差 < (R + 2) 个单位（每项 < 1）；分量的截断使比值
y/x 的角度再差 < 2 (R + 2)/|w| 个单位（|w| ≥ 1）。

**重构：**
- sin v = 2xy/S，cos v = (x² − y²)/S，S = x² + y²（正切半角：tan(θ) = y/x，θ = v/2）：三个乘积（mulhigh 少 0 或 1，加上整数 limb 的
  交叉项）和一次除法（S 层除法，网格 −(W + 1)，< 4 个 B^−(W+1) 单位）。S ≥ 1/4（半尺度）：乘积和除法的误差合计 < 16 个单位。
- tan v = y/x，cot v = x/y：一次除法，在结果的网格 L2 − 1 上（§8）。
- 小 v（v < 2^−R，前导零 ≥ R）：直接 sin v = v S1、cos v = 1 − u G1/2，不旋转、不除。

**合计（单位 B^G）：** 约化 < 2，角度 < 3 (R + 2)，级数 < 2N + 4，重构 < 16：R ≤ 320、N ≤ 60 时 < 1200 个单位，远小于一个守护 limb
（2⁶⁴）；去掉守护 limb 再差 < 1：< 1.01 个 L2 单位。

## 5. 向量旋转（atan，`vector_angle`、`atan_fixed`）

- 两个坐标同乘 2^s，大的 X ∈ [1/4, 1/2)（`angle`）；小的低于 2^−64W 的位丢掉：相对 2^−(64W−2)，角度差 < 4 个单位。
- 贪心：Y ≥ X 2^−i 时 (X, Y) ← (X + Y 2^−i, Y − X 2^−i)，角度加 A_i。Y/X = tan φ，条件就是 φ ≥ A_i，和 §4 是同一个贪心：之后 φ < A_i，
  最后 φ < 2^−(R−1)。|w| ≤ Π √(1 + 4^−i) < 1.65：X < 0.83，仍是纯小数。
- t' = Y/X 一次除法（< 4 个 B^−W 单位；没有走过任何一步且 X = 1 时就是 Y）；atan t' = t' H（§3）。
- 合计：角度的表项 < R + 2，坐标截断 < 2 (R + 2)/0.25，除法和级数 < 2N + 8：< 1000 个单位。

## 6. atan2 和象限（`angle`、`atan2_run`）

φ = atan2(|y|, |x|) ∈ [0, π/2]：|y| > |x| 时 φ = π/2 − atan(|x|/|y|)（π/2 = 2⌊π/4 B^W⌋，差 < 2 个单位）；x < 0 时 π − φ（π = 4⌊π/4 B^W⌋，
< 4 个单位）；y 的符号。零：y = 0 时 0（x > 0）或 π；x = 0 时 ±π/2。

## 7. asin、acos（`sqrt_one_minus`、`asin_acos_run`）

c = √(1 − x²)：1 − |x|、1 + |x| 精确（网格 x.e − n），积和开方都按**相对**精度 B^−(W+3)。所以 |x| 接近 1、c 很小时 c 的相对误差仍是
B^−(W+3)：asin x = atan2(|x|, c)，acos x = atan2(c, |x|)（x < 0 时 π − acos |x|），角度误差 < c 的相对误差 + §5。|x| = 1：c = 0，
±π/2 或 0、π。

## 8. tan 在极点附近（`tan_run`）

a 奇时 tan |x| = −s cot v，cot v ≈ 1/v：v 的相对误差就是结果的相对误差，结果 < B^(lz+2)，要绝对误差 < B^(L2−1)，v 要相对精度 B^−(k+2)，即
W = lz + k + 2 = 2 lz + 3 − L2 个小数 limb（先用 max(1 − L2, 2) 个 limb 判奇偶，L2 > 0 时 1 − L2 不是宽度）。S 层要求 k + 2 lz + 3 ≤ 510
（`tan_s_tier`）。除法在网格 L2 − 1 上，截到 L2。

## 9. 栈、门、缺口

- 栈：`trig_stack_bytes(k)` = 160 KB + 320 k；门实测 k = 504 时 144 KB（界 325 KB），k = 64 时 73 KB。约化的 X 至多 W + 2m + 4 个 limb
  （m ≤ 512）。
- 门（`fp_trig_gate`）：参照是门自己的（Machin 的 π；sin、cos 用 h 次减半、Taylor、h 次倍角，误差逐步计入：倍角每步 ×4 + 3，守护位
  2h + 48）。tan 用 z cos x − sin x 对 2^leps |cos x|（cos x 的前导零逐次加精度）；反函数用 r |sin(z − θ)| = |x sin z − y cos z|
  < 2^leps r (1 − 2^−8)，加上 x cos z + y sin z > 0（分支）。47001 项，0 失败，3.6 s（checked 2.0 s，ASan 2.8 s）。
- **缺口：**
  - §3 交错矩形分裂的误差界沿用不交错版本的分析（取反精确），待复核；
  - 定长内核 r < 2^−(R−1) 的论证依赖"至多 2 次额外减 A_R"，checked 构建验证；
  - 504 limb 以上（计划层）和 x.e > 512 的约化还没做（unsupported）；
  - 表级 atan(d/2^(8l)) 已生成但还没用（393 KB），用不用待测量。
