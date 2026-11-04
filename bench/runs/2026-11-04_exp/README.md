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
