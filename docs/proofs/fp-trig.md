# fp sin、cos、tan、atan、asin、acos、atan2：误差界

内核：`src/core/fp/trig.cpp`（S 层，k ≤ 504）；计划层 `src/plan/ftrig.cpp`（k > 504：sin、cos、tan、atan，§10–16）。表：`src/core/fp/gen/trig_tables.hpp`（`tools/gen_fp_trig_tables.py`），每项是精确的下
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

**atan t'/t'**（`atan_ser`、`series_odd<Alt>`）：Σ (−u)^j/(2j + 1)，系数是 `inv_odd` 的 ⌊B^n/(2j + 1)⌋；交错和的尾项 < 第一项 u^(N+1)。
`atan_ser`（表级之后，§5.1；2026-11-06）只算到结果需要的位：T = 64(W − 1) + 16，即契约的单位 B^(1−W) 再往下 16 位（内核自己的误差都是
B^−W 的单位，§5.1 的合计）。t' < 2^−(R−1) 时项数 N 取 (2N + 3)(R − 1) ≥ T，尾项 < 2^−T；第 j 步在高 w_j 个 limb 上，
B^−w_j ≤ 2^−(T − (R−1) − j Ru)（Ru = 2(R − 1)）：H_j 的截断（mulhigh 少 0 或 1、表项下取整）< 2 B^−w_j，进到结果时乘 t' u^j，所以每步
< 2·2^−T，合计 < (2N + 3) 2^−T。通用路径的 `series_odd` 早就按 64(W − 1) + 16 定项数（`vector_angle`）。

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

## 5. 向量旋转（atan，`vector_angle`：W > 32；W ≤ 32 见 §5.1）

- 两个坐标同乘 2^s，大的 X ∈ [1/4, 1/2)（`angle`、`place`）；小的低于 2^−64W 的位丢掉：相对 2^−(64W−2)，角度差 < 4 个单位。
- 贪心：Y ≥ ⌊X 2^−i⌋ 时 (X, Y) ← (X + ⌊Y 2^−i⌋, Y − ⌊X 2^−i⌋)，角度加 A_i。Y/X = tan φ，条件就是 φ ≥ A_i（差在截断里），和 §4 是同一个贪心：
  之后 φ < A_i，最后 φ < 2^−(R−1)。|w| ≤ Π √(1 + 4^−i) < 1.65：X < 0.83，仍是纯小数。比较从 ⌊X 2^−i⌋ 最高位所在的 limb 的上一个 limb
  开始往下（Y < X 2^−(i−1) 加截断：更高的 limb 都是零），到第一个不同的 limb 为止：和整段比较结果相同（2026-11-06 起；之前整段移位再比较）。
- t' = Y/X 一次除法（< 4 个 B^−W 单位；没有走过任何一步且 X = 1 时就是 Y）；atan t' = t' H（§3）。
- 合计：角度的表项 < R + 2，坐标截断 < 2 (R + 2)/0.25，除法和级数 < 2N + 8：< 1000 个单位。

## 5.1 表级（`atan_lev`、`atan_small`、`fixdiv`：W ≤ 32，2026-11-06）

**放置：** |x| < 1 时 X = 1/4、Y = |x|/4（x 的位右移 2 位放进 W 个 limb，低于 B^−W 的丢掉：< 1 个单位）；|x| ≥ 1 时 X = |x|·2^−(pa+2) ∈
[1/4, 1/2)、Y = 2^−(pa+2)（在窗口以下时为零：相对 2^−(64W−2)，同 §5），结果 π/2 − 角度（π/2 = 2⌊π/4 B^W⌋，< 2 个单位）。
`angle`（atan2、asin、acos）同样，rp ≈ 1/X 由 X 的顶 limb 估计。W = 1（k = 1、|x| ≥ 1）在 V = 2 个 limb 上算，丢掉低的那个 limb。

**一级**（l = 1 .. L，s = 8l）：数字 d ∈ [0, 255]，(X, Y) ← (X + ⌊Y d 2^−s⌋, Y − ⌊X d 2^−s⌋)。不计截断，这是乘以 1 − i c，c = d 2^−s
是精确的有理数：角度精确地减 atan c，模乘 √(1 + c²)，在 Y/X 里约掉。两个下取整让分量各差 < 1 个单位，角度差 < 2/X ≤ 8 个单位。
- **估计**（只影响快慢）：e = 2^s top(Y) rp，d = min(255, ⌊e⌋)；rp ≈ 1/X，每级之后 X 约乘 1 + c q（q = Y/X 的估计）：l = 1 时
  rp/(1 + cq)，之后 rp (1 − cq)（cq < 2^−16）。
- **精确检查**（log 的 `levels` 的写法）：Y − ⌊X d 2^−s⌋ < 0 时 d 减一（d = 0 不会）；之后 Y' ≥ ⌊X' 2^−s⌋ 且 d < 255 时试 d + 1，新的 Y'
  不负才接受。设进这一级时 0 ≤ Y < X 2^−(s−8) + δ（δ 个单位；第一级 Y ≤ X，δ = 0）。出来时 Y' ≥ 0，并且三种情况之一：
  Y' < ⌊X' 2^−s⌋ ≤ X' 2^−s；或者 d + 1 让 Y 变负，Y' < ⌊X (d+1) 2^−s⌋ − ⌊X d 2^−s⌋ ≤ X 2^−s + 1；或者 d = 255，Y' ≤ X 2^−(s−8) + δ −
  255 X 2^−s + 1 = X 2^−s + δ + 1。X' ≥ X，所以 Y' < X' 2^−s + δ + 1：δ 每级至多加一。L 级之后 0 ≤ t' = Y/X < 2^−8L + 4L B^−W < 2^−(8L−1)
  （W ≥ 2、8L ≤ 48）。
- **第一级（unit：X = 1/4 精确）：** d = ⌊2^8 Y/X⌋ 就是 Y 的第 54 .. 61 位，Y − X d 2^−8 是 Y 去掉这些位（精确，< X 2^−8），X 加
  ⌊Y d 2^−8⌋：不用估计和检查，满足上面的不变式（δ = 0）。
- **表：** atanlev 的项是 ⌊atan(d 2^−s) B^32⌋，高 W 个 limb 是 ⌊atan(c) B^W⌋，每级 < 1 个单位。按 4 个 limb 一组存（每组 256 个数字连续，
  `alev_limb` 读）：只换了位置。

**除法**（`fixdiv`）：t' = ⌊Y B^W / X⌋ 精确：X、Y 左移 z = clz(X 的顶 limb) ∈ {0, 1} 位，商的每个 limb 由 3/2 除法（Möller–Granlund 算法
5、6，倒数的 2/1 步用硬件除法）加 submul_1 和加回（GMP `sbpi1_div_qr` 的循环），Y < X/2，最高的商 limb 为零。

**级数：** t' < 2^−(R−1)，R − 1 = 8L − 1，atan t' = t' H（§3 的 `atan_ser`），积 mulhigh 少 0 或 1。

**合计（单位 B^−W）：** 放置 < 4 + 2，表项 < L，分量截断 < 8L，除法 < 1，乘积 < 2；级数 < (2N + 3) 2^−T（N ≤ 21，T = 64(W − 1) + 16）。
L ≤ 6：< 2^−(64(W−1)+9) + 60 个单位 < 0.01 个 B^(1−W) 单位，去掉守护 limb 再差 < 1：< 1.01 个 L2 单位。

**变异**（`bench/runs/2026-11-05_trig/mutate_atan.py`，结果 `mutate_atan.txt`）：见 README §7。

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
  < 2^leps r (1 − 2^−8)，加上 x cos z + y sin z > 0（分支）。2026-11-06 加了表级的数字边界（x = d 2^−8 + e 2^−16 精确和上下各一个单位）
  和 k = 28、31、32：50926 项，0 失败，3.67 s（checked 1.82 s，ASan 2.82 s）。
- `tan_top_lz`（2026-11-06）：按 P = 4, 8, … 约化时 P + x.e + 2 不超过表的 1040 limb，超过就报"零 limb 数未知"（S 层不收）；x.e > 512 直接
  返回（不支持）。之前离 π/2 的倍数 B^−1000 以内、长过 1035 limb 的输入会读出表外。
- **缺口：**
  - §3 交错矩形分裂的误差界沿用不交错版本的分析（取反精确），待复核；
  - 定长内核 r < 2^−(R−1) 的论证依赖"至多 2 次额外减 A_R"，checked 构建验证；
  - x.e > 512 的约化还没做（unsupported）；asin、acos、atan2 在 S 层以上还没做（unsupported）；
  - 计划层（§10–16）的块比 exp 的贵 1.8–1.9 倍（复的 T 两部分、每次合并五个积）；FLINT 在 600 limb 以上用高斯素数的约化，要表；
  - §5.1 的表级只到 W = 32（表 32 limb）：k = 32 起回到逐位的通用路径，k = 31 → 32 慢一截（README §7）。

## 10. 计划层：大小（`src/plan/ftrig.cpp`，k > 504，2026-11-06）

网格 G = L2 − 1，工作的小数 limb Wd = 1 − L2 = k + 1 − top。sin、atan 不走 tiny 时 x.e > −k/4 − 2（`trig_tiny`），Wd ≤ 5k/4 + 3；tan 在极点附近
加 2 lz + 2（§8 的推导；lz ≤ k，否则 size_limit）。约化要 WR = Wd + x.e + 2 个 limb 的 π/2，表外时按 §15 当场算，所以缓冲区按 Wd + 514 准备。
值（`val`）都截到 cut = Wd + 3 个 limb：每个积、和的相对误差 < B^−(Wd+3)。单位不加说明时指 B^−Wd。

## 11. 复的二分（`cbs`、`cleaf`、`cchunk`）

exp(i u 2^−sb) 取 N 项：Σ_(n<N) (i u 2^−sb)^n / n! = 1 + (Tr + i Ti)/(Q 2^(sb N))。就是 exp 的二分（fp-exp.md §12）把 u 换成 i u：
T = T_L Q_R 2^(sb (b−m)) + (i u)^(m−a) T_R，(i u)^n = u^n i^n，n = 2^j 时 i^n 是 i、−1、1，按两部分的交换和符号做，精确。叶子的 Horner
T_i = i u (Q_(i+1) 2^(sb len) + T_(i+1)) 在整数上精确（两部分带符号）。合并时的截断和 exp 一样每次相对 B^−cut。
- **尾项：** |Σ_(n≥N) (iθ)^n/n!| ≤ Σ_(n≥N) |θ|^n/n!，和实的 exp 同界；`terms_bits` 让它 < 2^−(64(Wd+1)+4)(1 + 1/N) e^|θ|，|θ| < 2 时
  < 2^−(64(Wd+1)+1)：每块 C + iS = D e^(iθ)(1 + ε)，|ε| < B^−(Wd+1)。
- C = D + Tr、S = Ti、D = Q 2^(sb N)。累乘（`cmul`）四个积、两个和，每步相对 B^−(Wd+2) 以内；J 块之后 (Ur + i Ui)/Dn = e^(i(t−r))(1 + δ)，
  |δ| < J (B^−(Wd+1) + 8 B^−(Wd+2))。

## 12. 约化（`reduce`）

S 层 §2 的做法，但不折叠（burst 收 t ∈ [0, 2)）。|x| < 3/2 时 q = 0、t = |x|（截到 Wd 个 limb，< 1 个单位），不用 π。否则 π/2 在 WR 个小数 limb
上：表内（WR ≤ 1040）是 2⌊π/4 B^WR⌋，差 < 2 个 B^−WR 单位；表外是 §15 的 2 atan(1)，差 < 2E_a 个（E_a：§14 在 WR 上的界）。q 的估计和校正同 §2。
t = X − q·PI2 的误差 < (1 + q·err_π) B^−WR < 2 B^m err_π B^−WR = 2 err_π B^−(Wd+2)：远小于一个单位。

## 13. 余量的级数和重构（`eit`、`sct_general`）

- 块从顶上开始：顶 limb 按 exp 的拆分（32 + 32 位，整数部分 0 或 1 折进第一块），以下深度 1、2、4…（块长等于深度），直到余量 r < B^−Dend，
  Dend = Wd >> 7（实测）。
- r：sin r = r S1、1 − cos r = u G1/2（`series_rect2<Alt>`，§3，目标 2^−T），误差 < 2N + 4 个单位。
- sin t = (Ui cos r + Ur sin r)/Dn，cos t = (Ur cos r − Ui sin r)/Dn：两个积（截断）、一次除法（网格 −Wd，< 4 个单位）。由 §11 的 δ：
  < J·(B + 8) B^−2 + 2N + 12 个单位。tan = 两者之比（一次除法，网格 −Wd）；极点附近 Wd 加 2 lz + 2，理由同 §8。
- 象限：sin |x| = [sin t, cos t, −sin t, −cos t][q mod 4]，cos 同理，tan |x| = tan t（q 偶）或 −cot t（q 奇）。

**减半（`sct_halved`，TRIG_HALVE = 32，2026-11-06）：** t 的前导零位 z_t < 32 时（t ≥ 1 时多一次）先算 θ = t 2^−h，h = 32 − z_t，
在 Wh = Wd + ⌈2h/64⌉ = Wd + 1 个小数 limb 上（2h 位守护给倍角的 4^h；开方的 2^z 和其余落在 Wd 自己的守护 limb 里）；θ 精确（移位）。exp(iθ) 照上面算，g = 1 − cos θ 由一次除法
（网格 −Wh，误差 < 4 + J·10 个 B^−Wh 单位，§11）。倍角 h 次：g(2φ) = 2 (2g − g²)，每次一个高半积（少 0 或 1）：绝对误差 ε ←
4(1 − g) ε + 4 ≤ 4ε + 4，h 次后 < 4^h (ε₀ + 2) ≤ 2^64 (ε₀ + 2) 个 B^−Wh 单位 = ε₀ + 2 个 B^−Wd 单位。cos t = 1 − g；
sin t = √(2g − g²)（sin t ≥ 0），开方在网格 −Wh 上：√ 的输入误差 δ 放大 1/(2 sin t)，t ≥ 2^−(z_t+1) 时 sin t > 2^−(z_t+2)，
2^(z_t+1) δ ≤ 2^32 δ：< 2^36 个 B^−Wd 单位，远小于 Wd 的守护 limb（2^64）。tan = sin t / cos t（一次除法，网格 −Wh）。FLINT 的 `sin_cos_notab.c` 同样的减半
和倍角（它从 r = 24..32 开始）。

**三个积的复乘（TRIG_CMUL3，2026-11-06）：** (Ur + iUi)(C ± iS)：k1 = C (Ur + Ui)，k2 = Ur (±S − C)，k3 = Ui (C ± S)，实部 k1 − k3，虚部
k1 + k2。每个积按相对 B^−cut 截断，所以绝对误差 < 3 B^−cut |U| (|C| + |S|) ≤ 6 B^−cut |U| D：和四个积时的界同阶（只差常数），§11 的 δ 里
每步 8 B^−(Wd+2) 改成 12 B^−(Wd+2)。抵消（Ui 远小于 Ur 时）只损相对精度，不损这个绝对界；sin、cos、tan 和 atan 用的都是绝对界（tan
在极点附近按 §8 多出的 limb 算）。

## 14. atan：对偶（`atan_core`、`read_angle`）

θ = atan2(Y, X)，0 ≤ Y ≤ X。U + iV = X + iY（截到 cut），每块乘 e^(∓i u β)（§11 的 C ∓ iS，正的实数倍在 V/U 里约掉），角度在 A 上精确累加：
θ = A + atan(V/U)。
- **顶块：** S 核的 atan2 在 B^−(D0+3) 上（D0 = −x.e，|θ| < B^−D0），深度 D0 的 limb 舍入到 2^−64 B^−D0，按 32 + 32 位转回去：余量
  < ½·2^−64 B^−D0 + 4 B^−(D0+3) < ¾ B^−(D0+1)。
- **读数**（深度 D ≥ D0 + 1，|θ_rest| < ¾ B^−D）：q = V/U 在 B^−(F+1) 内（F = D + L + 2），|atan q − q| ≤ |q|³/3 < B^−3D，
  u = round(|q| B^(D+L))，转回 u β：余量 ≤ ½ B^−(D+L) + B^−(F+1) + B^−3D < ¾ B^−(D+L)（L ≤ D）。V 可以变负（u 的舍入），符号跟着走。
  读数只影响快慢：不变式只用来界定最后的 t。块到 Dend = Wd >> 9（实测）。
- **收尾：** t = V/U（网格 −Wd，< 4 个单位），atan t 用 `series_odd<Alt>`（§3 的目标 2^−T）。每块的角度误差 < |ε| + 截断 < 2 B^−(Wd+1)：
  合计 E_a < J·2B^−1 + 2N + 8 个单位。
- |x| ≥ 1：π/2 − atan2(1, |x|)（π/2 在 Wd 上：表或 §15）。

## 15. π/2 在表外（`half_pi`）

2 atan(1)：§14 的 atan_core 在 WR 上算 atan2(1, 1)（D0 = 0，不用 π），再乘 2：差 < 2E_a 个 B^−WR 单位。缓冲区按 WR 准备（§10）。

## 16. tiny、合计、门、变异

- tiny（sin、tan、atan：`trig_tiny`）：x ∓ x³/d 在网格 G 上按整数算（S 层的 `tiny3`，积走计划层的槽；x 截到高 k + 3 个 limb，x² 只留高
  m2 = 3 x.e − G + 1 个 limb：丢掉的 < B^(G−1)）。< 1.01 个 L2 单位（§1）。
- 合计：§12–14 都是几十个 B^−Wd 单位，远小于守护 limb；去掉守护 limb 再差 < 1：< 1.01 个 L2 单位。
- 门 `fp_trig_large_gate`（k = 505–1600，参照同 §9，判定在 `tests/support/trig_checks.hpp`）：x ∈ [1/2, 1)、[1, 1000)、到 B^30、x.e 400–512
  （π/2 当场算）、小、中等小、tiny，tan 在极点上和离极点 B^−k/4（零 limb 超出计划的报 size_limit），atan 的 ±1 和 |x| ≥ 1；查询的报价。
  68217 项，0 失败，4.0 s。scratch 里对 MPFR 的交叉检查到 8192 limb：558 项，0 失败。
- 变异：`bench/runs/2026-11-05_trig/mutate_large.py`（README §8）。
