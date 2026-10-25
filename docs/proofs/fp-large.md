# fp 的大尺寸方法：误差界

入口：`src/api/fp.hpp`（带 exec 的 `sbn4::fp::mul`、`sqr`，以后的 inv、rsqrt、div、sqrt），计划层 `src/plan/fp.hpp`、`fp.cpp`。
计划和顺序：`docs/design/fp-large.md`。契约：契约 04 的 fp（|结果 − 精确值| < 2^leps），S 级的证明（`fp-mul.md` 等）在 k ≤ 200
和路由选 S 级内核的地方原样适用。下面只写 S 级之外的方法。

记号同 `fp-mul.md`：B = 2⁶⁴，k = ea + eb − L2，单位 = B^L2，操作数的窗口是各自最高的 ka、kb 个 limb（`fp::mul_shape`）。

## 1. fmul / fsqr（第 1 步，2026-10-26）

路由（`plan::fp_route_method`）：k ≤ 200 内联 S 级内核；之上查调优表（`tuning::fp`，默认表 `tuning-2026-10-26a`：fmul 的 S 级
内核到 310，fsqr 到 458，之上 full，某些区间 middle），表里只会有能跑它那段 k 的方法（`fp_entry_runs`：S 级内核只到 512，
middle 只用于 mul）。没有表时的规则：mul 到 400、sqr 到 512 用 S 级内核，之上 full。

### 1.1 full：窗口的整个积（`sbn4::mul` / `sbn4::sqr`）

- **全乘积形状**（min(na, nb) < k）：和 S 级完全相同的数学（`fp-mul.md`"全乘积形状"），只是窗口的积由整数层算（精确，
  `docs/proofs/exact-integer.md`）。误差 < 1 单位；两个窗口是整个操作数时精确。积直接写进 z（容量 ka + kb，`mul_need`）。
- **高半形状**（min(na, nb) ≥ k）：P = A'B' 由整数层精确算出（2k limb，帧里），z = P 的高 k limb（P[k .. 2k)）。
  截断操作数 < 2 单位（`fp-mul.md` §高半形状），截掉 P 的低 k limb < 1 单位：|误差| < 3 单位 < 4 单位 ≤ 2^leps。

### 1.2 middle：零扩展窗口的中间积（`sbn4::mulmid`，只用于 mul 的高半形状）

X = A' 扩成 2k limb（低 k limb 是 A'，高 k limb 为零），W = mulmid(X, B') 的窗口：从第 k − 1 个 limb 起 k + 1 个 limb。
中间积的契约（契约 04"近似整数乘积"，`mulmid-error.md`）：W ≡ T + c (mod B^(k+1))，T = ⌊P / B^(k−1)⌋，c ∈ [−1, 1]，
P = X·B' = A'B'（高位的零不改变积）。

- **不绕回：** A'、B' 的最高 limb 非零，所以 B^(2k−2) ≤ P ≤ (B^k − 1)²，于是 B^(k−1) ≤ T ≤ B^(k+1) − 2B，T + c 在
  [0, B^(k+1)) 里，W = T + c 是等式，不是同余。
- z = W 的高 k limb = ⌊W / B⌋。T/B ≤ P/B^k < (T + 1)/B，⌊(T + c)/B⌋ 与 (T + c)/B 差 < 1，所以
  |z − P/B^k| < 1 + 2/B < 2 单位。
- 加上截断操作数的 < 2 单位：|误差| < 4 单位 ≤ 2^leps。

### 1.3 共同的部分

- **最高 limb：** 两个最高 limb 非零的数的积最多有一个零 limb 在顶上（`fp-mul.md`"最高 limb"）；z 的最高 limb 为零时
  n − 1、e − 1，不移位（`fp.cpp` 的 `finish`）。符号：两个操作数符号的异或（平方为正）。
- **精确条件**（契约 04）：和 S 级相同（`fp::mul_exact`）。成立时是全乘积形状且窗口是整个操作数，full 方法给精确值；
  路由在全乘积形状上不选 middle（`fp_mul_query`），S 级内核本身在精确条件下也精确。
- **资源：** 自己的缓冲（高半形状 full 的 2k limb；middle 的 2k + k + 1 limb）从 exec 的帧取，每次取都按 64 字节对齐计价
  （`plan::take_bytes`）；积的帧由它们自己的查询报价。机器栈：S 级路径是 `mul_stack_bytes`，之上是整数积的（NTT48 的
  131,072 B 最深）加 fp 层的帧，声明 135,168 B（`spec/entries.json` fp_mul_x / fp_sqr_x）。

### 1.4 门禁

`tests/gate/fp_large_gate.cpp`：k 201..65537（路由的范围、S 级内核的尽头 512、积的各级），每个方法强制，在恰好等于报价、
末尾接 PROT_NONE 页的帧里执行，和整个操作数的精确积比较（参照积到 2000 × 2000，之上 `sbn4::mul`，它有自己的门禁），
|z B^L2 − ab| < 4 B^L2 精确判定，精确条件下逐位相同；短操作数（全乘积形状）；平方；一次调用的入口；比报价小的帧（失败时 z
不动，或者积的预算阶梯走到更小的一级、结果仍对）。最坏误差 2 单位（2026-10-26）。
