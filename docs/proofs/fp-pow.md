# fp root x^(1/n)：误差界

代码：`src/plan/fpow.cpp`（`plan/fpow.hpp`；公开入口 `api/fp.hpp` 的 `fp::root`），组合用的辅助函数 `src/plan/fcompose.hpp`；
大小：`src/core/fp/format.hpp` 的 `root_top`、`root_need`。门：`tests/gate/fp_rootn_gate.cpp`。设计：`docs/design/functions.md`
4.1。主人 2026-11-06："ok，开始做0,1两步"（路线图阶段 0 第 3 项：pow 和一般 n 次根）。

2026-11-06 新写，推导都是**本稿新写**，需要独立复核。这一版只有组合的路线（sqrt、cbrt、exp/log）；Newton 的倒数根迭代
（n 不大时比 exp/log 快）是下一步，按 (n, k) 实测切换（functions.md 4.1）。

## 记号

B = 2⁶⁴。L2 = ⌊(leps − 2)/64⌋，单位 u = B^L2 ≤ 2^(leps−2)，契约 |z − R| < 4u ≤ 2^leps，R = |x|^(1/n)（奇数 n 再带上 x 的
符号）。k = top − L2。每一块（sqrt、cbrt、log、exp）各自的契约：在它自己的网格上 < 4 个单位。"拟合到 m"（`fit`）：取高 m 个
limb，低的补零：sf = s(1 − δ)，0 ≤ δ < B^−(m−1)。N = k + 2。

## 1. 大小（`root_top`）

|x| ∈ [B^(e−1), B^e)（e = x.e），所以 R ∈ [B^((e−1)/n), B^(e/n))，R < B^⌈e/n⌉。
- e > 0：⌈e/n⌉ = 1 + ⌊(e − 1)/n⌋，并且 R ≥ B^((e−1)/n) ≥ B^⌊(e−1)/n⌋，所以 R 的 limb 指数恰好是它。
- e ≤ 0：⌈e/n⌉ = −⌊−e/n⌋；R 的 limb 指数 ≥ ⌊(e − 1)/n⌋ + 1 ≥ ⌈e/n⌉ − 1：至多高一个（结果的顶 limb 这时为零，去掉）。
- n 用无符号除法，n 到 2⁶⁴ − 1 都成立（n > |e| 时 e > 0 给 1，e ≤ 0 给 0）。

## 2. 共同的做法

每块经它的调用走：S 核（内联范围）或它的计划。操作数先拟合到 N = k + 2 个 limb，块的结果 limb 数取在 k + 1 .. k + 3
（`piece_grid`：更粗时改用更细的网格，让它至少 k + 1 个 limb），查询按这几个大小报价：这样每块跑的都是报过价的形状。最后
`cut_grid` 把更细网格上的结果截到 L2（下取整）：再加 < 1 个单位。

## 3. n = 1、2、3

- n = 1：|x| 在 L2 上下取整，< u。
- n = 2、3：sf = 拟合到 N 的 |x|，sqrt（cbrt）在 L2 − 1 上：< 4B^(L2−1)。拟合：|sf^(1/n) − R| ≤ R·δ/n < B^top·B^−(k+1)/n =
  B^(L2−1)/n。截到 L2：< u。合计 < u(1 + 5/B) < 4u。

## 4. n ≥ 4：exp(log(s)/n)

ℓ = log s，w = ℓ/n，R = e^w。
- sf = 拟合到 N 的 s：log sf = ℓ + log(1 − δ)，|log(1 − δ)| < 1.01δ < 1.01B^−(k+1)。
- L = log(sf) 在网格 g1 ≤ −(k + 1) 上（`piece_grid`：log_top(sf) ≤ 1，所以 log 至多 k + 2 个 limb；s 很靠近 1 时网格更细）：
  |L − log sf| < 4B^g1 ≤ 4B^−(k+1)。
- W = ⌊|L|/n⌋（在 L 的网格上，L 的符号）：|W − L/n| < B^g1 ≤ B^−(k+1)。
- 所以 |W − w| < 4B^−(k+1)/n + B^−(k+1) + 1.01B^−(k+1)/n < 2.3B^−(k+1)（n ≥ 4）。
- |e^W − R| ≤ R(e^|W−w| − 1) < 1.01·R·2.3B^−(k+1) < 2.4B^top·B^−(k+1) = 2.4B^(L2−1)。
- Y = exp(W) 在 L2 − 1（更细时更好）：|Y − e^W| < 4B^(L2−1)。exp 的大小：e^W < R(1 + B^−k)，exp_top 至多比 R 的高两个
  limb（e^W 恰好越过 B^top 时高一个，exp_top 自己再高一个）：至多 k + 3 个 limb，在报价内。
- W = 0（|L| < n 个单位）：e^W = 1，直接取 1，同样的界。
- 截到 L2：< u。合计 < u(1 + 6.4/B) < 4u。

## 5. 报价（`pieces`）

own：4 个缓冲区，每个 N + 8 个 limb。n = 2、3：sqrt / cbrt 在 k + 1 个结果 limb、N 个 limb 的操作数上的查询；n ≥ 4：k + 1 ..
k + 3 的每个大小上 log 和 exp 的查询（带基时用同一个基），取最大。一次调用（`fp_root_fresh`）先在帧的空间里跑；某一块不够时
查询（insufficient 带报价），再按计划跑。

基：log 和 exp 至多在 k + 3 个 limb 上跑，所以 `fp_root_basis_k(k)` = k + 3（`fhyp.hpp` 的 `fp_hyp_basis_k` 同理）。

## 6. 门和变异（2026-11-06）

- 门 `fp_rootn_gate`（6966 个用例，0 失败，0.46 s；checked、ASan 通过）：k 1..64（20 个点，每点 3 次），n = 1..10、16、17、
  31、32、33、64、65、100、1000、65537、2⁴⁰、2⁶³ + 5；x 在 [1/2, 1)、大于 1、小于 B^−3、贴近 B^(nj)、贴近 1 的两侧；计划的
  505、1100、4200 limb（n = 2、3、4、5、7、17、64）在恰好的报价上（帧末尾接 PROT_NONE 页；少一个字节：insufficient），
  和一次调用的结果逐位相同；定义域（偶数 n 的负 x、n = 0）。判定在整数上：n ≤ 64 时 (z − 2^leps)^n < |x| < (z + 2^leps)^n
  精确；n 更大时用 P 位的有界乘幂（每次乘积向下或向上取整）给出 Zh^n 的下界、Zl^n 的上界。
- 变异（`bench/runs/2026-11-06_pow/mutate.py`，结果 `mutate_root.txt`）：11 个，抓到 8 个。存活 3 个：
  - exp 在结果的网格上、sqrt/cbrt 在结果的网格上：契约上可能到 5 个单位，但这些块的实际误差远小于它们的 4 个单位，门看不到
    （和以前的"报价余量"一样，靠推导）；
  - log 粗一个 limb：`piece_grid` 让 log 至少 k + 1 个 limb，误差约 3 个单位，仍在契约内（本稿多留一个 limb 的余量）。
