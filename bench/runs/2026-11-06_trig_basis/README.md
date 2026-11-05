# 三角基：sin、cos、tan、atan 带调用方持有的表（2026-11-06）

主人："我觉得还是类似exp/log一样，可以做个带显示存表的接口。在做完这个之后，我们可以去做什么函数？"

证明：`docs/proofs/fp-trig.md` §17–20。设计：`docs/design/functions.md` 9.4。门：`tests/gate/fp_trig_basis_gate.cpp`。

## 1. 做法

- **块**（`src/series/trig_basis.{hpp,cpp}` 建，`plan::fp_trig_basis_open` 看；exp 基的格式，魔数 BN4PTRB1）：前 n 个高斯素数
  1 + i、2 + i、3 + 2i、4 + i、5 + 2i…（范数 2，然后 ≡ 1 mod 4 的素数）的角 θ_j = 2 arg π_j 到 L = k + 8 个小数 limb（每行一次计划层的
  atan，`plan::fp_trig_angle`），和 exp 共用的 LLL 层（`src/series/basis_lattice.hpp`，从 `exp_basis.cpp` 原样搬出：exp_basis.o 的
  机器码不变）。θ_0 = π/2 顺便替掉 1040 limb 的 π 表以外每次当场算的 2 atan(1)。
- **sin、cos、tan**（`sct_basis`）：约化到 t ∈ [0, π/2)，t > π/4 时折成 π/2 − t；Babai 选 c（exp 的 `babai` 原样），余量 r 精确；
  A = Π π_j^c_j（负的取共轭；二进制幂，因子先在字里乘），起点 i^(c_0) A²、分母 N = |A|²，bit-burst 的块直接乘在起点上（r < 0 时反向转），
  收尾和不带基的路径共用（`sct_finish`）。
- **atan**（`atan_basis`）：S 核在 24 limb 上估计，Babai，向量乘 conj(A)² i^(−c_0)，从余量的前导零 limb 处开始读（§14 的读数），最后加
  Σ c_j θ_j。
- **入口**：`fp::sin(e, out, z, x, leps, basis)` .. `fp::atan(...)`；`fp_trig_query/execute/fresh` 多一个 `const fp_trig_basis *`，
  计划记 `nb`（带基的计划多 4 个缓冲，不带基的计划不变）。条件：x.e ≥ 0、工作 limb ≤ L − 3；其余（小角、tan 在极点附近、k 超过基）
  照旧走不带基的路径。

## 2. 第一个探针（scratch，未钉频，中位数，k 1100，n 13）

带基和不带基的结果逐位相同（sin、cos、tan、atan，x ∈ [1/2, 1)、[1, 1000)、[B, B²)）。比值（带基 / 不带基）：x ∈ [1/2, 1) 0.53（atan
0.34），x ≥ 1 0.27（atan 0.20–0.24：1040 limb 以上不带基的路径每次当场算 π/2）。

## 3. 参数（钉频 4.55 GHz，CPU 3，9 次中位数，kcycles；sin0/atan0：x ∈ [1/2, 1)，sin1/atan1：[1, 1000)）

**n**（每个点建自己的基；KB：块大小）：

| k | none sin0 / sin1 / atan0 | n 7 | n 13 | n 32 | n 64 |
|---|---|---|---|---|---|
| 600 | 1625 / 1620 / 1645 | 1004 / 1003 / 730（44 KB） | 793 / 814 / 524（113 KB） | **703 / 706 / 529**（716 KB） | 1252 / 1272 / 1131（4.2 MB） |
| 2100 | 8703 / 17132 / 8679 | 5782 / 5530 / 4520 | 4697 / 4715 / 3440 | **3867 / 3847 / 2404**（1.2 MB） | 3993 / 3967 / 2852（5.7 MB） |
| 8192 | 48832 / 98401 / 50140 | 35611 / 35883 / 30304 | 30736 / 30246 / 25340 | 25342 / 25368 / 17947（2.8 MB） | **22368 / 21932 / 15361**（9.4 MB） |

n 64 在小 k 慢：Babai 每层 O(n²) 的 double 运算，100 多层。n 是调用方的选择；bh 上测 n 13 和 32。

**权重上限 wfac**（maxw = wfac · 64 Wd 位，层建到同样的 wmax）：2 和 4 都比 1 慢 2–8 %（600、2100、8192；n 13、32）。取 1。

**块的终点**（sin Wd >> s，atan Wd >> s'；不带基的路径实测的 7 / 9）：6 / 8 慢 2–24 %，8 / 10 在 1100 n 32 sin 快 5 %、4096 n 13
慢 2–8 %，9 / 11 慢 3–15 %：照旧 7 / 9，不加带基的参数。

**不带基的路径没变**（`eit` 的起点和方向参数、收尾共用、计划的 `basis` 位；HEAD 的 ftrig.cpp 和新的各链一份，钉频交替 ABAB）：
600、1100、4096 的 sin、cos、tan、atan 各两种 x，新 / 旧 0.99–1.01。

## 4. 正确性

- 门 `fp_trig_basis_gate`（50900 项，0 失败，4.5 s）；`fp_trig_gate`、`fp_trig_large_gate`、`fp_exp_basis_gate` 照旧通过。
- 门在"少一个字节"上抓到计划层查询原有的错：除法在余下内存放不下时 needed 少报了积的字节（原来的门只查 505、4096）。已修
  （`fp_trig_query`）。
- checked、ASan 下 `fp_trig_basis_gate`、`fp_trig_large_gate`、`fp_exp_basis_gate` 通过；全部 69 个门通过（库 2f3a0197b86899f0）。
- 变异（`mutate.py`，结果 `mutate.txt`）：28 个里抓到 25 个。存活的 3 个：atan 的深度不在首 limb ≥ ¾B 时退一格（¾ 是余量：读数真正要的
  是 |q| < B^−D(1 − B^−L/2)）；θ_0 那行允许读到 WR = L + 1（越过行首一个 limb，读到的还在块里；误差 B^−(Wd+1)，在守护 limb 里）；
  x.e = −1 也走基（等价：只是快慢的选择）。原以为等价的"去掉折半"被抓到：没有一层接受时 r = v，丢掉个位 limb 靠的是 v ≤ π/4（证明
  §18 已改）。过程：第一轮里我手动还原第 8 个变异时和正在跑的脚本撞了（它的结果作废，重跑抓到）；第 19 个原来写成未使用变量的编译
  错误，改成 !rneg 重跑抓到；第 24 个（不查范数的余数）原来存活，因为门用的 7 本来就不是两平方和，门改成偶数范数 10 后抓到。脚本现在
  先把原文件存成 `.mutate_orig`，被杀的一轮下次开始时还原。

## 5. bh

（待测）

## 6. 文件

- `run.sh`、`segs.txt`：bh 的分段（一个进程含建基短于约 6 s）；重测用 `bench/runs/2026-11-05_log_large/retry.py`（RUN_SH=本目录的
  run.sh）。
- `mutate.py`、`mutate.txt`：变异。
