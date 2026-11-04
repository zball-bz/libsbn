# fp exp、expm1（2026-11-04，functions.md 7 第 3 步，小精度部分）

内核 `src/core/fp/exp.cpp`（S 层，k ≤ 512），表 `src/core/fp/gen/elem_tables.hpp`（`tools/gen_fp_elem_tables.py`），证明
`docs/proofs/fp-exp.md`，门 `fp_exp_gate`。库 16dc0e7bdb46eab0（ver v4-1104i）。接口层（`api/fp.hpp`，512 limb 以上的计划）还没做。

## 1. bh（harness v4-fpbench-2，方法 fexp、fexpm1）

`run.sh`：small（v4，k 1..512，hot + cold，24 个布局）、comp-exp、comp-expm1（MPFR、arb、nfloat、mp_real（只有 exp），k 1..512，
hot，每个方法一个进程）。两个方法放一个进程时跑了 11 s，过了 bh 的 100 次非自愿上下文切换（速率正常，约 12 次/秒），两次都
标了 +invalid，拆开重跑；卫生都是 ok。计时器（库 16dc0e7bdb46eab0、libflint.a b816fa3d50635c0e、libmpfr.a 48a6fe567b6ae506、libgmp.a
ea7e418c6060daf8）跑完删掉。

对手 / v4（hot，> 1 是 v4 快；CROSS）。注意 fpbench 的约定：k 是 v4 在自己网格上的结果 limb 数（x ∈ [1/2, 1)，结果的最高 limb
只有 1–2 位），对手按 64k 位相对精度算：同一个 k 下 v4 少算约一个 limb。同精度的比较见 §2。

| k | 1..2 | 3..6 | 7..12 | 13..24 | 25..72 | 73..512 |
|---|---|---|---|---|---|---|
| exp：MPFR | 22.2 | 10.2 | 6.1 | 5.8 | 8.8 | 4.5 |
| exp：arb | 4.4 | 2.2 | 1.9 | 2.4 | 3.5 | 1.3 |
| exp：nfloat | 5.8 | 2.6 | 2.0 | 2.5 | 3.4 | - |
| exp：mp_real | 2.00 | 1.27 | 1.00 | 0.94 | 1.22 | 0.64 |
| expm1：MPFR | 21.1 | 10.7 | 6.5 | 6.0 | 8.9 | 4.5 |
| expm1：arb | 4.8 | 2.3 | 1.9 | 2.4 | 3.4 | 1.3 |

页面：exp http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fexp%3Alibsbn%3Av4-1104i%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fexp%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fexp%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fexp%3Aflint%2Fnfloat%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fexp%3Aflint%2Fmp_real%3A3.7-dev%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%2C%22cold%22%5D%2C%22rel%22%3Atrue%7D
expm1 http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fexpm1%3Alibsbn%3Av4-1104i%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fexpm1%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fexpm1%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fexpm1%3Aflint%2Fnfloat%3A3.7-dev%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%2C%22cold%22%5D%2C%22rel%22%3Atrue%7D

（run 64584725、3a286138、5caf52a0；+invalid 的 2d2f2c8c、c41ff311。）**经验**：hot 模式下 v4 的小 k 有预热噪声（k = 1 三批
1030、806、681 周期，后来 270）：随机参数每次读表的不同行，只读表的页第一次访问时缺页；mp_real 的表在 TLS 里，一开始就热。

## 2. 同精度探针（`probe.cpp`，`longpin.py 3`，4.55 GHz 固定，ns / 次）

x ∈ [1/2, 1) 的 n 个 limb，v4 的 leps = −64n + 2（W = n + 1 个小数 limb，和 FLINT 内核的宽度相同），FLINT `mp_real_exp_bits(64n)`，
MPFR `mpfr_exp`（64n 位）。`probe.txt`：

| n | v4 | FLINT | MPFR | v4/FLINT |
|---|---|---|---|---|
| 1 | 32.8 | 39.8 | 517 | 0.82 |
| 4 | 138.7 | 159.9 | 1203 | 0.87 |
| 6 | 227.7 | 206.9 | 1732 | 1.10 |
| 8 | 316.5 | 374.3 | 2375 | 0.85 |
| 16 | 948.8 | 822.5 | 5568 | 1.15 |
| 32 | 1794 | 2237 | 15020 | 0.80 |
| 63 | 4385 | 6348 | 53022 | 0.69 |
| 71 | 5349 | 8174 | 63125 | 0.65 |
| 72 | 12531 | 8118 | 68056 | 1.54（无表路径） |
| 256 | 120706 | 71945 | 514797 | 1.68 |
| 511 | 481620 | 217583 | 1537972 | 2.21 |

## 3. 测量的决定

- **两级表（Tang）**：原型在 W = 2 时 10.7 ns，当时的逐位内核（含约化）43.8 ns；W 大了以后 u < 2^−16 留下的级数太长
  （W = 12：39 项）。所以表级之后接着做逐位约化（从 i = 16 到 R）。
- **R**（逐位约化到的位）：定长内核 W ≤ 4 取 16、≤ 7 取 24、≤ 12 取 32；通用路径 W ≤ 15 取 32、≤ 24 取 48、以上 64（表的项数上限）。
  扫描数据在这次会话里（W = 9：R 16/24/32/40/48 → 418/356/342/389/416 ns）。
- **定长 Horner 到 24 limb**：不行（n = 16：1384 ns，通用路径 1119 ns）：项数太多。定长只到 12。
- **级数的分母**：每块一次除法（W = 17 时 div1 约占 12%）改成延迟的分母（一个 limb 装不下时才除）。
- **大表**（不在本次提交里，只是测量）：log1p 表做到 520 limb，128 项（532 KB）时 96..511 limb 是 FLINT 的 0.53–0.75；192 项
  （800 KB）0.53–0.65。现在的表（ln2 640 limb 5 KB、log1p 64 项 72 limb 37 KB、两级表 24 limb 83 KB、1/j! 9 KB）合计约 135 KB。
- **门**：fp_exp_gate 1.9 s（31575 个核对，最差 |误差|/2^leps 0.25），ASan、checked 过；变异 12 个，存活的 4 个都是不改结果的
  死代码或保险（证明 §8）。

## 4. 没做的

- 512 limb 以上（计划层：bit-burst，用级数核）和接口 `fp::exp` / `fp::expm1`。
- 73..512 limb 现在走无表路径，比 FLINT 慢 1.5–2.2 倍：取决于表的预算（§3 的大表，或多质数约化，或 bit-burst 提前）。
- 13..24 limb 和 mp_real 持平（0.94–1.15）。

## 5. 矩形分裂的时间拆分（2026-11-04 晚，owner 问"有考虑过 rectangular splitting 吗"）

`rs_split.cpp`、`rs_scalar.cpp`（直接 include `exp.cpp` 取内部函数，库 16dc0e7bdb46eab0，`longpin.py 3`，4.55 GHz；输出
`rs_probe.txt`；二进制已删）。单位 mh = 同宽度一次 `core::mulhigh`。乘积部分 = 级数 − 标量部分（分开计时，是估计）：

| W（无表路径） | 合计 mh | 级数的乘积（P_i 和块边界 P_m） | 每项 addmul_1 | div1（d 溢出时） | h 次平方 | FLINT 合计 mh |
|---|---|---|---|---|---|---|
| 72 | 97.7 | 30.5 | 20.8 | 18.9 | 26.3 | 63（n = 72） |
| 128 | 109.7 | 33.9 | 24.1 | 22.4 | 29.4 | |
| 256 | 125.1 | 42.6 | 23.6 | 24.2 | 35.5 | 75 |
| 511 | 140.2 | 54.1 | 21.5 | 22.9 | 42.0 | 64 |

- 级数已经是矩形分裂（`series_rect`：整数系数、一个 limb 的延迟分母、块边界乘 P_m、按块削宽），结构和 FLINT 的 series_rs 一样。
  标量部分占级数的一半：div1 是 2-by-1 倒数的串行链，13.8–14.8 周期/limb（每 ~7 项一次，W = 511 时 92 次、平均 281 limb）。
- (h, m) 扫描：最好 0.934–0.959（h 大一点、m 小一点：标量步贵，√N 的最优点偏了）。
- 如果约化到 u < 2^−256（FLINT 的位表做法），剩下的级数单独是 11.7 / 14.7 / 19.9 / 26.7 mh（W 72 / 128 / 256 / 511），
  没有平方：差距来自约化，不是级数的求值方法。
- 13–25 limb 的通用路径：级数占 exp_frac 的 51–71 %；m = floor(√(N/1.5)) 在 N = 21–23 时取 3，测到 4 最好（级数 −2..−8 %，
  exp_frac −1..−6 %）。
- W ≤ 12 的定长内核是削宽 Horner，矩形分裂在那里没有测过。

## 6. 第二轮：FLINT 大小的表，加上这些优化（2026-11-04 晚，owner："先用和FLINT一样的表大小，然后把这些优化都试试"）

库 4450877481149e59（ver **v4-1104n**，`run2.sh`）。表：log(1 + 2^−i) 320 项 × 520 limb = 1.33 MB（FLINT 在 512 limb 时的 TLS 表是
321 × 513 × 8 = 1.32 MB；`tools/gen_fp_elem_tables.py`，数据放进生成的 `src/core/fp/gen/elem_tables.cpp`）。库 18.61 → 19.93 MB
（+1.32 MB；旧的 72 limb 表 37 KB 和无表路径删了）。计时器（libflint.a b816fa3d50635c0e、libmpfr.a 48a6fe567b6ae506、libgmp.a
ea7e418c6060daf8）跑完删掉。

### 6.1 bh（v4-fpbench-2，24 个布局，hygiene ok）

v4-1104n / v4-1104i（< 1 是新的快；CROSS）：

| | 1..2 | 3..6 | 7..12 | 13..24 | 25..72 | 73..512 |
|---|---|---|---|---|---|---|
| fexp hot / cold | 1.00 / 0.97 | 0.93 / 0.91 | 0.93 / 0.93 | 0.92 / 0.93 | 0.90 / 0.90 | 0.27 / 0.27 |
| fexpm1 hot / cold | 1.02 / 1.06 | 0.94 / 0.94 | 0.93 / 0.93 | 0.92 / 0.93 | 0.90 / 0.90 | 0.27 / 0.27 |

对手 / v4-1104n（hot，> 1 是 v4 快；对手是 §1 的那次，代码没变）：fexp mp_real 2.00 / 1.36 / 1.07 / 1.02 / 1.35 / 2.38，arb 4.4–5.0，
nfloat 2.2–5.8，MPFR 6.3–22；fexpm1 arb 2.0–4.9，MPFR 6.5–21。（fpbench 的约定：同一个 k 下 v4 少算约一个 limb，§1。）

页面：exp http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fexp%3Alibsbn%3Av4-1104n%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22fexp%3Alibsbn%3Av4-1104i%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%2C%22cold%22%5D%2C%22bands%22%3A%5B%5B1%2C2%5D%2C%5B3%2C6%5D%2C%5B7%2C12%5D%2C%5B13%2C24%5D%2C%5B25%2C72%5D%2C%5B73%2C512%5D%5D%2C%22rel%22%3Atrue%7D
对手 http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fexp%3Alibsbn%3Av4-1104n%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fexp%3Aflint%2Fmp_real%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fexp%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fexp%3Aflint%2Fnfloat%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fexp%3Ampfr%3Adefault%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C2%5D%2C%5B3%2C6%5D%2C%5B7%2C12%5D%2C%5B13%2C24%5D%2C%5B25%2C72%5D%2C%5B73%2C512%5D%5D%2C%22rel%22%3Atrue%7D

同精度探针（`probe.cpp`，单个参数、L1 热，v4 / FLINT）：n = 1 0.85，4 0.95，6 1.17，8 1.08，16 0.97，32 0.70，63–72 0.51–0.54，128 0.41，
256 0.34，511 0.42（§2 那时 n ≥ 72 是 1.54–2.21）。

同一轮的候选（bh 上都有，不再用）：v4-1104j（参数按 8 个参数轮换调：13..24 慢 4 %，k 14–15、22–24 慢 10–18 %），v4-1104k（按 4096 个
参数调），v4-1104l（加窗口约化的门槛、定长到 11 limb），v4-1104m（div1、exp_frac_rm 不内联：hot 1..2 好 2–4 %，cold 1..2 差
13–15 %，撤回）。v4-1104n 就是 l 的机器码（只改了注释：DWARF 5 记源文件 MD5，库的 sha 跟着变）。打了 +invalid 的是 hygiene
不过的三次（L3 邻居、SMT 兄弟被别的进程占用）。

### 6.2 做了的，每项的测量（探针，`longpin.py 3`，4.55 GHz）

1. **表到 520 limb、R 到 320**：73..512 limb 走表路径，同精度 0.52–0.64 of FLINT（FLINT 的 r 分档时）。
2. **窗口约化**（`reduce_window`：顶上两个 limb 的模型 + 推迟的行按列求和，判定和贪心逐步相同，证明 §2）：约化快一倍
   （2.4–5.2 mh 对 4.4–11.3）；W ≤ 22（有表级、步数少）慢 0–4 %：23 limb 起用（`r2_red4k.cpp`）。按列求和要用通用向量类型写，
   clang 把 j 循环向量化成 gather 时比原来慢。
3. **移位加的汇编**（`src/core/fp/x86_64/shift_add.s`：shrx/shlx 用 lea 拼接，CF 不断）：链快 15–30 %。C 写的一遍循环慢一倍
   （or 清 CF，编译器每 limb setb / add 0xff）。
4. **乘积形式**（FLINT 的 recon_prod）：先精确地构造 P 再乘一次。8 个参数时 33 limb 起更快，4096 个参数时 79 limb 起（`r2_prod.cpp`）。
5. **短乘积**（P_i < 2^−iR 的高 limb 为零：幂和块边界用短的 mulhigh）：11..511 limb 6–9 %；每项 addmul 截短 0–4 %。
6. **div1 四条链**（`r2_div.cpp`）：515 limb 13.5 → 9.8 周期/limb（64 limb 起），K = 6、8 更慢；div1 只占 3–8 %。
7. **(R, m, 形式) 按 W 实测**（`r2_scan4k.cpp`、`r2_eval3.py`、`scan_summary.txt`）和定长内核到 11 limb、R 16 / 24（`r2_fix4k.cpp`）。

### 6.3 陷阱：测量条件

8 个参数轮换（全在 L1）调出来的参数在 bh 上反而慢（v4-1104j）。fpbench 每次换一组新的随机位（4096 组），这时最优的 R 小得多、
链一直用到 78 limb。两种条件在 72 limb 以下差 5–15 %，没有两边都好的折中（`scan_summary.txt`：现行规则在 4096 时是逐 W 最优的
1.006 倍，在 8 时是 1.044 倍）；按 bh 定。紧凑表（前 128 项的高 72 limb 并排，74 KB）测过没用：代价在要碰的行数，不在行距。
同进程 A/B（`r2_ab4k.cpp`：旧提交的 exp.cpp 编成对象、表和入口改名，和新库链在一起，轮流计时）是这一轮能信的工具。

### 6.4 没做或撤回的

- **融合的 addmul**（两个源各乘一个标量）：每 limb 四个加数，ADX 只有两条进位链；mul 加三寄存器累加约 20 uop/limb，比两次
  addmul_1 慢；addmul 只占 8–10 %：不做。
- **按 W 展平**（模板 + flatten）：1 %：不做。
- 剩下的：fexpm1 1..2 limb 1.02 / 1.06（这些宽度的代码没变）；k = 15 是 1.02–1.03（W = 15，没找到原因）；单参数探针 n = 6、8 比 FLINT 慢
  （定长内核的 R 按 4096 个参数调的）。
