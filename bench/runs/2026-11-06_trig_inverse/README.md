# asin、acos、atan2 在 504 limb 以上（2026-11-06）

主人："Do 2 first, then 1, then do an optimization pass of multithreading performance of all those transcendental functions."
（2 = asin、acos、atan2 的大点。）

证明：`docs/proofs/fp-trig.md` §21–23。门：`tests/gate/fp_trig_inverse_gate.cpp`。

## 1. 做法（`src/plan/ftrig.cpp`）

- **atan2(y, x)**：折到第一八分圆（|y| > |x| 时交换，π/2 减去；x < 0 时 π 减去），角度用计划层 atan 的向量对偶（`atan_core`，从
  角的深度 D0 = X.e − Y.e − 1 开始；有三角基且 D0 = 0 时用基）。x > 0 的小角是相对网格；q = |y/x| 在 sin 的 tiny 界内时一次除法加
  q − q³/3。
- **asin、acos**：c = √(1 − x²) 到相对精度（x 的窗口截到 2Wd + 4 个小数 limb，1 ∓ |x| 在窗口上精确，各取高 cut 个 limb 在运行的槽上
  相乘，开方走 fp 路线），然后 asin = atan2(x, c)、acos = atan2(c, x)。asin 的 tiny 是 x + x³/6。
- **atan_wide**（新）：1040 limb 的 π 表以外，八分圆要的 π/2 原来每次当场算一次 atan(1)（acos、atan2 是 atan 的两倍，|x| ≥ 1 的
  atan 也是）。现在直接算向量 (∓a, b) 的角 θ ∈ [0, π]：估计的个位（≤ 3）和顶字一起转出（个位折进第一块，和 exp 折整数部分一样），
  然后照常读数。表以内仍用八分圆加表（更快）。
- 计划：`fp_trig_fn` 加 asin、acos、atan2；`fp_atan2_execute`、`fp_atan2_fresh`；公开入口 `fp::asin`、`acos`、`atan2` 及带三角基的重载。
- fpbench：新 op `fatan2`（y、x 都在 [1/2, 1)，n 个结果 limb），v4 行到 fp_trig_kmax，asin、acos 的 v4 行从 505 起走计划层，三角基
  的行 v4b13 / v4b32；fpcomp 加 atan2（`mpfr_atan2`、`arb_atan2`）。

## 2. 实测（scratch 探针，钉频 4.55 GHz CPU 3，中位数，千周期；x、y 在 [1/2, 1)）

和 atan 比（未钉频）：asin 1.00–1.06、acos 1.01–1.03、atan2 0.98–1.01（505、1100、4096）。改 atan_wide 之前 1100、4096 的 acos、atan2
是 atan 的 1.92–2.01 倍。

| k | 路径 | atan（x ≥ 1） | acos（x < 0.5） | atan2（交换） | atan2（x < 0） |
|---|---|---|---|---|---|
| 600 | 八分圆 + 表（默认） | 1341 | 1687 | 1641 | 1633 |
| 600 | 宽角 | 1760 | 1789 | 1754 | 1873 |
| 1000 | 八分圆 + 表（默认） | 3060 | 3564 | 3462 | 3459 |
| 1000 | 宽角 | 3671 | 3745 | 3693 | 3853 |
| 1100 | 当场算 π/2（旧） | 6770 | 7482 | 7360 | 7352 |
| 1100 | 宽角（默认） | 3879 | 3982 | 3878 | 4076 |
| 4096 | 当场算 π/2（旧） | 38383 | 40918 | 40378 | 40375 |
| 4096 | 宽角（默认） | 21173 | 21675 | 21139 | 21775 |

表外 0.53–0.57 倍；表内八分圆比宽角快 6–24 %，所以只在表外用宽角。1000 → 1100 仍有约 27 % 的台阶（宽角的第一块比八分圆的贵）。

## 3. 正确性

- 门 `fp_trig_inverse_gate`（74324 项，0 失败，4.7 s；ASan、checked 通过）；全部 70 个门通过（库 3a9844ab6db56f68）。
- 变异（`mutate.py`，结果 `mutate.txt`）：21 个，抓到 17 个（含补门以后重跑的一个）。存活 4 个：
  - 角的深度多算一个 limb：正确性上等价（读数和最后的级数吃下任何余量，§14；checked 版本的不变式会报）；
  - D0 ≥ Wd − 1 时就把角当零、开方精度降到 Wd − 1 个 limb：误差都在 4 个单位的契约以内；
  - 不用基的 θ_0 行：只影响快慢。
  第一轮存活的"tiny 界改成 4z"会让 7k/24 深度的小角走角度路线，工作 limb 超出计划：加了不变式（`inverse_general`）和那个深度的门例
  后抓到（abort）。

## 4. bh

2026-11-06 安静时测（主人："ok，开始做0,1两步"，路线图阶段 0 第 1 项）：版本 v4-1106f（库 175d9c6ae37edfed，提交 35710488），
fpbench 的 v4-fpbench-2，hot，4 种布局；对手 MPFR 4.2（到 8192）、arb（FLINT 3.7-dev，到 16384）各测一次。`segs.txt` 的 105 段里
6 段 MPFR（asin、acos、atan2 的 505–1024、2897–4096）进程太长，4 次都超过 100 次非自愿切换，拆成 21 段重测（3–4 段一段）。

对手 / v4 的时间比（CROSS，各段的几何平均；带基一行是 v4b32 / v4）：

| | 1..504 | 505..2048 | 2049..8192 | 8193..16384 |
|---|---|---|---|---|
| asin：MPFR | — | 6.90 | 9.24 | — |
| asin：arb | — | 1.95 | 2.43 | 2.53 |
| asin：v4b32 | — | 0.328 | 0.343 | 0.397 |
| acos：MPFR | — | 6.96 | 9.47 | — |
| acos：arb | — | 1.97 | 2.46 | 2.57 |
| acos：v4b32 | — | 0.329 | 0.348 | 0.402 |
| atan2：MPFR | 20.1 | 7.11 | 9.50 | — |
| atan2：arb | 4.98 | 1.96 | 2.46 | 2.58 |
| atan2：v4b32 | — | 0.312 | 0.330 | 0.387 |

页面：
[fasin](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fasin%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fasin%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fasin%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fasin%3Alibsbn%2Fbasis32%3Av4-1106f%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C504%5D%2C%5B505%2C2048%5D%2C%5B2049%2C8192%5D%2C%5B8193%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)、
[facos](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22facos%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22facos%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22facos%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22facos%3Alibsbn%2Fbasis32%3Av4-1106f%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C504%5D%2C%5B505%2C2048%5D%2C%5B2049%2C8192%5D%2C%5B8193%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)、
[fatan2](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fatan2%3Alibsbn%3Av4-1106f%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fatan2%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fatan2%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fatan2%3Alibsbn%2Fbasis32%3Av4-1106f%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C504%5D%2C%5B505%2C2048%5D%2C%5B2049%2C8192%5D%2C%5B8193%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)。

## 5. 文件

- `run.sh`、`segs.txt`：bh 的分段；重测用 `bench/runs/2026-11-05_log_large/retry.py`（RUN_SH=本目录的 run.sh）。
- `mutate.py`、`mutate.txt`：变异。
