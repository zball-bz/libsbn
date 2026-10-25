# 中间积：把 v4 的 NTT 优化搬进转置配方（2026-10-25）

主人："yes, continue those optimizations, and please migrate the v4 optimizations of NTT into the mulmid"。

量法：`bench/ab/ab.py`（arm 加了 `--driver perf_mulmid_v4`），配对随机布局 5 轮，CPU 3 锁频 4.55 GHz，请求集 `req_mid.tsv`（(2n − 1) × n，n = 17109 … 2.1M 共 25 点，n ≥ 300000 用 4 组操作数）。锁频计时不等降温：`SBN_PERF_GATE_TEMP=100 SBN_PERF_GATE_COOL=99`，`--cool 0`。

## 1. 对照乘积，转置配方少了哪些 v4 改动

| v4 对乘积做的 | 中间积（v3 的 TMP）原来 |
|---|---|
| convL 全展开（0e21fe24） | convLT 没展开，还另读一张逆根表，多一次乘法 |
| emit 线性读取（16358374） | 倒序的 plane 走通用寻址 |
| 逆变换的归一化并进顶层 moth（NOTES §28） | 转置的逆变换另做一遍缩放 |
| 截断变换的分块形式、按填充率选 | 只有 radix-2（下面 §3） |
| 解码一次、A 打包（12f7e658, 3f7c000c） | 没有 |
| Bailey 及其 team | 没有 |

## 2. 第一步（c1）

- `convLT`：直接算 convL 矩阵的转置（同样的 W·a_j，同样顺序的乘积，逐位相同），不要 W⁻¹ 和它的表，全展开；Bailey 的 MID 叶子也不再建 TL1。
- emit：倒序 plane 也用线性指针（往下走）。
- 转置的完整逆变换：缩放并进正向 moth 的第一层（lo 输入乘 s，t1 = w·s），不再单独扫一遍。

阶段探针（np 8，n = 200000）：点乘 690 → 591 µs（乘积 591）。

A/B（`ab-c1.txt`）：NTT48 中间积的点 0.945–0.96（n 52K–700K），850K–1.3M 0.97–0.98；PQ16 环和 NTT48 环的点 1.00。

## 3. 量到的事实

单素数、缓存内（`xf.cpp`）：完整变换的正向走法（DIF，`full<false, ·>`）比逆向走法（`full<true, ·>`）慢约 8%（2^15 点 165 对 151 µs）。转置的逆变换用的是正向走法，所以缩放并进去之后仍比乘积的逆变换慢 5–9%；转置的正向变换用逆向走法，比乘积的正向（分块）慢 3–7%。

## 4. 第二步（c2）

- 转置的正向变换换成乘积 `tft_blk` 的精确转置 `tft_blkT`（部分块的转置、完整块用逆向走法、列 pass 是 8 点核的转置：KF 个输入块、KOUT 个输出块）。和 v3 的 radix-2 转置逐值相同（`xf.cpp` 的检查，9.7M 个值）；缓存内 2^16 点、填充 0.57–0.70 快 8–9%，现在和乘积的正向（分块）一样快。
- 窗口直接写进 r：s0 = 64 (bn − 1 + lead) − T t0 在 T % 8 == 0 时是整 limb，emit 把窗口以下的 limb 写进工作区、窗口内的写进 r、以上的写进尾巴（EmitCtx::head）；不再拷一遍窗口。T = 84（np 4）仍走拷贝。

A/B c2 ÷ c1（`ab-c2.txt`）：整体 0.987；NTT48 中间积 110K–165K、370K–1.3M 0.97–0.98，200K–300K（填充接近满）0.99–1.00；PQ16 环 1.00。

## 5. 第三步（c3）

- 解码一次（乘积的 12f7e658 规则：NP ≥ 6、an + yn ≥ 2.8M）：长边按自然顺序带 lead 打包进各素数的 plane（`flat_decode_all` 加 lead/total），每个素数倒序读回（`flat_unpack` 加 reversed）。A 不打包（两个变换缓冲）。
- 近满填充（≥ 0.95）跑完整长度，和乘积一样（Bailey 的 plan_make 在 v3 就这样做）。

A/B c3 ÷ c2（`ab-c3.txt`）：n 850K 0.973、1M 0.925、1.3M 0.894；n = 17109（填充近满）0.965；其他 0.99–1.01。

## 6. Bailey 的转置配方（新的一级 `ntt48_middle_bailey`）

v3 的 TMP 在 Bailey 布局上的配方（短边的正向行、长边倒序的转置逆向行 `rows_fn<8, 1>`、tile 的转置列和点乘 `block_fn4<8, 1>`、转置正向行 `irow_fn<ARM_TMP>`、倒序 emit；不融合）接成 `ntt48_query_middle(…, bailey)`，加上 v4 的东西：

- 长边的 lead 零 limb（和 Flat 中间积同一套窗口证明）；
- 倒序行也走寄存器里的宽解码（79294a05 对乘积的那种；聚集的步长放得下 pieces，`GBs`）；转置逆向行认零尾（ZT）；
- 行的几何用乘积 v4 量过的线性规则（2^9 槽的行，d10f408b），v3 的 TMP 还是 2^10；
- 转置正向行只算 emit 读的槽（每行 ⌈Zw / C⌉ 个）；窗口直接写进 r；
- team：短边的行条、长边的行、tile、转置正向行、emit 各按项分给 rank（中间三个屏障），store 规则同乘积的 team（> 8 rank NT，8 rank 2 MiB 以下走缓存，2–4 rank 1 MiB）。

探针（`midmt.cpp`，W8，fresh：query + prepare + execute，窗口都核对过）：

| n | np | Bailey 中间积 ÷ Flat 中间积（team 按素数分） | Bailey 中间积 ÷ Bailey 乘积 n × n |
|---|---|---|---|
| 131072 | 8 | 1.558 | 1.047 |
| 300000 | 8 | 0.876 | 1.139 |
| 600000 | 8 | 0.701 | 1.203 |
| 1000000 | 8 | 0.411 | 1.207 |
| 2000000 | 8 | 0.362 | 1.123 |

W1（`tmpb.cpp`）：Bailey 中间积 ÷ Flat 中间积 1.14–1.23（1M–3M），÷ Bailey 乘积 1.09（2M，np 10）：单线程 Flat 仍然更快。

调优器加了这一级的候选（`mid_ntt48mb`）：team 上从键 2^18、单线程从 2^21 起，每个素数个数在 1/8 倍频程网格上，加上整个变换（列 × 行）翻倍处的两侧。
