# 整数除法：fdiv_residue（2026-10-29）

主人 2026-10-29："你想想有没有什么对于qn/dn的关系比较一致的算法（或者合理的分派手段），然后进行实现。我仍然认为
fdiv_residue应该成为一个接口用来统一处理div的问题。"此前的讨论：精确整数除法要知道余数（至少正负），近整除的输入
（a = kb + o(b)）总是落在判不了的区间，所以要有算出余数的接口；4n/3n 的分析（商只看顶部，乘回用长度 3n 的环）。

## 1. 一个统一的看法：块

a 有 na 个 limb，b 有 nb 个（最高 limb 非零），qn = na − nb + 1。把 a 写成 [顶部 nb − 1 个 limb | 其余 qn 个 limb]。
顶部当作初始余数 R（R < B^(nb−1) ≤ b），其余 qn 个 limb 从高到低分成块，每块 s_j 个 limb：

    窗口 W = R·B^(s_j) + N_j（N_j 是这一块的 limb），W < b·B^(s_j)
    q_j = ⌊W / b⌋（s_j 个 limb），R ← W − q_j·b（0 ≤ R < b）

最后的 R 就是余数。各种除法只是块长不同：

| 块长 s | 一块的商 | 一块的余数 | 就是 |
|---|---|---|---|
| qn（一块） | fdiv（Karp-Markstein，S 级内核或路由） | 环积 / 低积，长度 ≥ nb | 4n/3n 的做法 |
| ≈ nb（多块） | b 的倒数预先算到块长，每块一个高积（Barrett） | 同上，b 的谱存一次 | mu_div |
| 1 | 3/2 字除法 | submul_1（线性） | 学校法 |
| 全部，nb ≤ 2 | 2/1、3/2 字除法 | 寄存器里 | core::div_short |

**fdiv_residue** 就是"一块"的接口：给窗口和除数，出带一个保护 limb 的商，再按需要出余数。保护 limb 决定要不要余数：

- 商的估计 z 在格点 B⁻¹ 上（多一个 limb），|z − W/b| < E/B（fdiv：E = 4；块：倒数 4 + 高积 4 + 截断 1 = 9）。
  保护 limb g 在 [G, B − 1 − G]（G = 16）里时 ⌊W/b⌋ = ⌊z⌋ 确定，而且 W/b 不是整数（余数 > 0）。
- 否则取最近的整数 q_n，|R_n| = |W − q_n b| < 26 b / B；余数算出来以后 R_n < 0 时 q − 1、R + b。
- **余数的长度**：上面两种情况 R 所在区间的宽度都小于 B^nb − 1，所以余数取 mod (B^L − 1)（环，L ≥ nb）或
  mod B^L（低积，L = nb）就唯一确定 R。和 qn 无关：qn > L 时 q 先折到 L 个 limb（环）或只取低 L 个 limb（低积）。
- **调用方给出的上界**（近整除）：保证 |a − k b| < B^t（t ≤ nb − 2）时，一块的计划里余数只要 t + 1 个 limb。

## 2. 接口

`api/div.hpp`（数值部分，0 ≤ r < b；contract 04）：
- `divrem(e, q, r, a, na, b, nb)`：q = ⌊a/b⌋（qn 个 limb），r = a − q b（nb 个 limb）。
- `div_q(e, q, a, na, b, nb)`：只要商；余数只在保护 limb 判不了时算。
- `divexact(e, q, a, na, b, nb)`：调用方保证 b | a；一块的计划里取最近的整数，不算余数。
- `divrem_near(e, q, r, a, na, b, nb, t)`：调用方保证 |a − k b| < B^t；一块的计划里余数只算 t + 1 个 limb。
  前提不成立时结果没有定义（和 divexact 一样）。

`plan/div.hpp`：`fdiv_residue`（一次调用，内部分派）、`div_query` / `div_execute`（先查后跑：纯的查询、精确的报价，
执行不失败，contract 05）、`div_describe`。

## 3. 分派（块长怎么选）

- nb ≤ 2：div_short（线性）。
- nb 小：学校法（块长 1）。门槛按实测（§5）。
- 其余：块数 t = max(1, round(qn / (f·nb)))，块长 s = ⌈qn / t⌉。t = 1 是一块（fdiv），t ≥ 2 是多块（倒数预先算到
  s + 2 个 limb）。f 按实测。
- 余数：nb 不小于环的门槛并且有 PQ16 形状时用环（多块时 b 的谱只算一次），否则用低积（mullo）。

## 4. 代价（4n/3n 的估算，以 mul(n) 为单位，FFT 段）

一块：fdiv(n) ≈ 2.0，环 3n ≈ mul(1.5n) ≈ 1.6。多块（qn ≫ nb）：每块 ≈ 高积(s) + 环(nb)，块长约 nb 时每个商 limb
约 1.5 M(nb)/nb；一块的 fdiv(qn) 每个商 limb 约 2 M(qn)/qn，所以长商要分块。

## 5. 实测与门槛

（待填）
