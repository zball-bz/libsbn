# sin、cos、tan，atan、asin、acos、atan2：S 层（2026-11-05，进行中）

主人 2026-11-05："先三角函数和反三角函数吧"。设计：`docs/design/functions.md` 4.4。FLINT 的读码摘要（子代理，2026-11-05）的要点记在
下面 §1，数字带 FLINT 源码的出处。

## 1. FLINT mp_real 的做法（读码摘要）

- 约化：一个整数 limb 的快路（40 limb 的 π/2 表、两 limb 的 2/π），一般路径 π 到 m + n + 1 limb（静态 64 limb，再往上 TLS 缓存，
  Chudnovsky）；参数 ≥ 2^max(65536, 4 prec) 给 [0 ± 1]。折叠：t > π/4 时 v = π/2 − t，a = (q + 1) mod 4，s = −1。
- 旋转：x/2 减 atan(2^−i)（贪心，和 exp 的 log(1 + 2^−i) 同一个例程），W = Π(1 + i 2^−i) 只用移位加；最后 u = tan t'，TT = wy + wx u，
  DE = wx − wy u，sin = 2A/S，cos = 1 − 2C/S（A = TT·DE，C = TT²，S = DE² + TT²），一个倒数；大 n 时用 s、g = 1 − cos 代替 u（四个乘积、
  不用除法）。
- 深度 r：n = 1..12：{4, 5, 9, 14, 15, 18, 16, 16, 16, 19, 23, 25}；13..600：13/16/24/32/48/64/80/112/144/176/224/480/560 起
  36/40/48/56/72/80/96/128/160/192/256/320/384。
- 小 n 用 tan 的级数（77 个系数的静态表，tapered Horner），n ≤ 12 有生成的定长内核（n = 1..4 全内联）。
- atan：(1, t) 向量旋转，贪心 Y ≥ X 2^−i，最后 t' = Y/X 一次除法加 atan 级数；|x| > 1 用 π/2 − atan(1/x)（先求倒数）；1 < |x| < 2 用
  π/4 + atan((x−1)/(x+1))。深度 n = 1..7：{4, 6, 22, 20, 18, 20, 19}，以上 18/100/270/450/620 起 64/128/192/256/320。
- 600 limb 以上：高斯素数的约化（32 个，权 4·64n）；atan 用对 sin_cos 的 Newton。没有公开的 tan、asin、acos、atan2。

## 2. 做法（v4，进行中）

- 表（`tools/gen_fp_trig_tables.py` → `src/core/fp/gen/trig_tables.{hpp,cpp}`）：π/4、2/π 各 1040 limb；atan(2^−i) 320 × 520 limb
  （1.33 MB）；atan(d/2^(8l)) 6 级 × 256 × 32 limb（393 KB，还没用）。生成器自查：π/4、2/π 的顶 limb，表级和 atan(2^−i) 互相一致。
- 交错级数：`exp_parts.hpp` 的 `series_rect`、`series_odd` 加了 `Alt`（m 为偶数时 H_i = P_i − H_(i+1)/mult 保持为正，每项之前把 T
  取反）；`series_rect2`：两个和共用幂（sin r 和 1 − cos r）。
- sin、cos（`src/core/fp/trig.cpp`）：精确的模 π/2 约化和折叠（FLINT 的象限表）；θ = v/2 用 exp 的贪心（窗口版）减 atan(2^−i)；
  r 的 sin、1 − cos 用 `series_rect2`；(cos r, sin r) 再乘回各个 (1 + i 2^−i)；sin v = 2xy/S，cos v = (x² − y²)/S，一次除法。
- atan：(1, x) 或 (x, 1) 的向量旋转（目前是精确比较的通用版），t' = Y/X，`series_odd<Alt>`。
- 小参数：sin x = x − x³/6、atan x = x − x³/3（5z ≥ −64 L2 + 8）。
- 大小：sin 的 e_top 是 x.e（|x| < 1）或 0；cos 0；atan x.e 或 1。S 层到 504 limb（除法 W + 2 ≤ 512）。

## 3. 正确性（临时：对 MPFR 的 scratch 检查，门还没写）

- sin、cos、atan，k 1..504，6 类输入（[1/2, 1)、[1, 1000)、大到 B^30、小、接近 tiny、短），1836 项，0 失败，最坏误差约 1 个单位。

## 4. 实测（钉频，fpbench 本地，BEST 5，WARM 2，cycles）

第一版（通用）：atan 对 mp_real 1 limb 6.9，8 limb 1.2，24 起 0.5–0.94；sin/cos 1.8–3（大 k 是 `mul_basecase` 的整积）。

第二版（sin：贪心只在角度上做，旋转放到级数之后，高乘积）：

| k | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 64 | 128 | 256 | 504 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sin / mp_real | 5.78 | 3.95 | 2.86 | 1.94 | 1.53 | 1.19 | 0.99 | 0.84 | 0.64 | 0.64 | 0.78 |

2 limb 的剖析：`sin_cos_v` 自身 63 %（通用的贪心、逐步旋转的边界检查、级数）。下一步：定长内核（W ≤ 12：小深度、tan 的系数表和
Horner、(1, tan r) 起旋转）、表级、atan 的顶 limb 决策，然后 tan、asin、acos、atan2，门，bh。
