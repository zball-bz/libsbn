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
