# fp add / sub：误差界和精确条件

内核：`src/fp/x86_64/addsub.S`（从 libsbn v3-u52 616a225 移植，只改了符号前缀）；契约：`src/fp/kernel.hpp`、契约 04。

## 记号

输入 a = (dA, ea, na)、b = (dB, eb, nb)，精确、规范、非零；格点 ga = ea − na，gb = eb − nb（最低 limb 的单位是
2^(64 g)）。sub 把 b 的符号翻过来，之后和 add 相同。σ = 1 表示两数的有效符号相反（做减法），否则 σ = 0。

## 算法

1. 输出格点 g = max(min(ga, gb), L)，L = ⌊(leps − 1 + σ) / 64⌋。
2. 两个窗口 [pa, ea)、[pb, eb)，pa = max(g, ga)，pb = max(g, gb)：每个操作数低于 g 的 limb 直接丢掉（不做粘滞位）。
3. 排序使 pa ≤ pb（A 从更低处开始），从 lo = pa 开始的输出分三段：
   - R1 [pa, pb)：只有 A（拷贝；做减法且 A 的量级较小时取负）；
   - R2 [pb, mid)：A 和 B（加法链或减法链）；
   - R3 [mid, top)：只有较高的那个操作数 H（进位或借位传播）；
   mid = min(ea, eb)，top = max(ea, eb)。两个窗口不相交（ea ≤ pb）时直接拼接。
4. 同号：top 处的进位加一个 limb 1。异号：大减小，再去掉前导零 limb；两窗口相等时结果为零。
5. 快路径（ga = gb 且 L ≤ ga）：两窗口对齐、不截断，直接一条链。

## 误差界

设 u = 2^(64 g)。丢掉的部分是 tA = (A 低于 g 的部分)，tB 同理，0 ≤ tA, tB < u。

- 同号（σ = 0）：结果 = (A − tA) + (B − tB)，误差 tA + tB ∈ [0, 2u)。g = min(ga, gb) 时没有 limb 被丢掉，误差为 0；
  否则 g = L = ⌊(leps − 1) / 64⌋，64 g ≤ leps − 1，误差 < 2u = 2^(64 g + 1) ≤ 2^leps。
- 异号（σ = 1）：结果 = (A − tA) − (B − tB)，误差 tB − tA ∈ (−u, u)，|误差| < u = 2^(64 g)。截断时 g = L = ⌊leps / 64⌋，
  64 g ≤ leps，误差 < 2^leps；不截断时误差为 0。
- 去掉前导零、进位加 limb 只改变表示，不改变值。

所以 |结果 − 精确值| < 2^leps，结果在格点 g 上，且规范（最高 limb 非零，零为 n = 0）。

## 输出容量

结果最多从 lo ≥ max(min(ga, gb), ⌊(leps − 1) / 64⌋) 到 max(ea, eb) + 1（同号的进位），所以
need = max(ea, eb) + 1 − max(min(ga, gb), ⌊(leps − 1) / 64⌋)（σ = 1 时 L 只会更大，need 是上界）：`addsub_need`。

## 精确条件（契约 04）

两种符号下都没有 limb 被丢掉的充分条件：L ≤ min(ga, gb) 对 σ = 0、1 都成立，即 ⌊leps / 64⌋ ≤ min(ga, gb)
（⌊(leps − 1) / 64⌋ ≤ ⌊leps / 64⌋）。这时结果就是精确值：`addsub_exact`。它是充分条件：σ = 0、leps ≡ 0 (mod 64) 且
min(ga, gb) = leps / 64 − 1 时结果也精确，但判断给出假。

## 门禁

`tests/gate/fp_gate.cpp`：用精确的整数运算算出 a ± b，查 |结果 − 精确值| < 2^leps、精确条件为真时逐位相同、输出规范、
不写出 need 之外、输入不变、两次调用逐位相同。
