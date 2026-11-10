# fp 的大尺寸方法：误差界

入口：`src/api/fp.hpp`（带 exec 的 `sbn4::fp::mul`、`sqr`，以后的 inv、rsqrt、div、sqrt），计划层 `src/plan/fp.hpp`、`fp.cpp`（路线、描述；2026-11-11 起各运算在 `fp_mul.cpp`、`fp_inv.cpp`、`fp_rsqrt.cpp`、`fp_km.cpp`、`fp_root.cpp`、`fp_cbrt.cpp`，共用的在 `fp_parts.hpp`）。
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
  n − 1、e − 1，不移位（`fp_parts.hpp` 的 `finish`）。符号：两个操作数符号的异或（平方为正）。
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

## 2. inv（第 2 步，2026-10-26）

路由（`plan::fp_route_method`）：k ≤ 200 内联 S 级内核；之上查调优表（默认表 `tuning-2026-10-26b`：S 级内核到 499，Newton
阶梯从 500；没有表时的规则：S 级内核到 400）。表里的 S 级内核只到 512（`fp_entry_runs`）。

记号：b 精确、规范，nb 个 limb，B^(eb−1) ≤ |b| < B^eb；e_top = 1 − eb，r = 1/|b| ∈ (B^(e_top−1), B^e_top]。**第 n 级**：整数
0 ≤ X_n ≤ B^n − 1，x_n = X_n u_n，u_n = B^(e_top − n)；E_n 是误差界：|r − x_n| < E_n u_n。

### 2.1 阶梯、种子、截顶

- **尺寸**（`inv_chain`）：最顶一级 n_L = k；往下 n = ⌈(n' + 2)/2⌉，直到路由在 n 处给 S 级内核（最晚 200）。所以每级
  w = n' − n 满足 1 ≤ w ≤ n − 2（k ≥ 4）。
- **种子**：S 级内核在 leps₀ = 64 (e_top − n₀) + 2（L2 = e_top − n₀，k = n₀）：契约给 |z₀ − r| < 4 u_{n₀}，z₀ 在这个格点上
  （顶 limb 为零时少一个 limb：补零）；短路线的答案 B^e_top（1 在 e_top + 1）截顶成 B^(n₀) − 1。E₀ < 4。
- **截顶引理**：r ≤ B^e_top。x ≥ B^e_top 时换成 x_c = B^e_top − u：r ≥ x_c 时 r − x_c ≤ u，否则 x_c − r < x − r。误差界变成
  max(E, 1)，不会变大。

### 2.2 残差 e = 1 − |b| x_n

K = n' + 2；b_K = |b| 的最高 K 个 limb（nb ≤ K 时就是 |b|）：0 ≤ |b| − b_K < B^(eb−K)。e_K = 1 − b_K x_n。
|e| = |b| |r − x_n| < B^eb E B^(e_top−n) = E B^(1−n)；0 ≤ e_K − e = (|b| − b_K) x_n < B^(eb−K) B^e_top = B^(1−K)。

- **窗口**（nb > n，`residual_window`）：A = [b_K 的 K 个 limb（nb < K 时下面补零），0]（K + 1 个 limb），
  W = mulmid(A, X_n) ≡ ⌊P / B^(n−1)⌋ + c (mod B^(w+4))，P = A X_n，c ∈ [−1, 1]（契约 04，`mulmid-error.md`）。
  b_K x_n = P B^(1−K−n)；记 Ẽ = B^(K+n−1) − P = e_K B^(K+n−1)。n ≥ 2，所以 w + 4 = K − n + 2 ≤ K，B^K ≡ 0 (mod B^(w+4))；
  ⌊P / B^(n−1)⌋ = B^K − ⌈Ẽ / B^(n−1)⌉，于是 W ≡ c − ⌈Ẽ / B^(n−1)⌉。|Ẽ / B^(n−1)| = |e_K| B^K < E B^(w+3) + B，所以
  |c − ⌈Ẽ / B^(n−1)⌉| < E B^(w+3) + B + 2 < B^(w+4)/2（E < B/2 − 2）：W 的补码读数就是这个值。F = −signed(W) =
  ⌈Ẽ / B^(n−1)⌉ − c，F − e_K B^K ∈ [−1, 2)。
- **精确**（nb ≤ n，`residual_exact`）：P₀ = X_n b̄（nb + n 个 limb，精确），|b| x_n = P₀ B^(1−nb−n)，Ẽ₀ = B^(nb+n−1) − P₀ =
  e B^(nb+n−1)，|Ẽ₀| < E B^nb < B^(nb+1)/2，B^(nb+n−1) ≡ 0 (mod B^(nb+1))，所以 Ẽ₀ = −signed(P₀ mod B^(nb+1))。
  F = Ẽ₀ B^(w+3−nb)（nb ≤ w + 3 时精确，否则 |F| 截掉低位，差 < 1）。这里 b_K = |b|，e_K = e，F − e_K B^K ∈ (−1, 1)。

两种情形：ê = F B^(−K)，|ê − e_K| < 2 B^(−K)，|F| < (E + 1) B^(w+3)，放在 w + 4 个 limb 里。

### 2.3 修正 t = x_n ê

以 u_{n'} 为单位，|t| / u_{n'} = X_n |F| B^(n' − n − K) = X_n |F| / B^(n+2)。kt = w + 2 ≤ n；X_w = ⌊X_n / B^(n−kt)⌋，
F_w = ⌊|F| / B²⌋（各 kt 个 limb，顶 limb 可以是零），H = high(X_w, F_w)，方法按 fmul 在 kt 处的路由（`high_fresh`），每种
方法 X_w F_w / B^kt − H ∈ (−1/B, 2)：

- S 级内核（`core::mulhigh`）：⌊·⌋ − {0, 1}（`mulhigh.md`）。
- full：整个积的最高 kt 个 limb，⌊·⌋。
- middle：W' = mulmid([X_w, 0], F_w) ≡ T' + c' (mod B^(kt+1))，T' = ⌊X_w F_w / B^(kt−1)⌋ ≤ B^(kt+1) − 2B（两个因子 ≤ B^kt − 1），
  H = ⌊W' / B⌋。T' + c' ≥ 0 时差在 (−1/B, 1 + 2/B)；T' + c' = −1 只在 T' = 0 时出现，读出全 1，而 T' + c' ≥ 0 的读数不会是全 1
  （≤ B^(kt+1) − 2B + 1），所以全 1 读成 H = 0，此时 X_w F_w / B^kt < 1/B。

截断：X_n = X_w B^(n−kt) + X_r（X_r < B^(n−kt)），|F| = F_w B² + F_r（F_r < B²）；X_r |F| / B^(n+2) < (E + 1)/B，
X_w B^(n−kt) F_r / B^(n+2) < 1，两项都 ≥ 0。所以 |t| / u_{n'} − H ∈ (−1/B, 3 + (E + 1)/B)。

### 2.4 一级的误差

X_{n'} = X_n B^w + s H（s = F 的符号；F = 0 时 H = 0），正向溢出截顶成 B^(n') − 1（`newton_update`）。以 u_{n'} 为单位：

r − x_{n'} = [r − x_n (1 + e)] + x_n (e − e_K) + x_n (e_K − ê) + (x_n ê − s H u_{n'})

- r − x_n (1 + e) = r − x_n (2 − |b| x_n) = |b| (r − x_n)² ∈ [0, E² B^(n' − 2n + 1)) ⊂ [0, E²/B)（n' ≤ 2n − 2）。
- |x_n (e − e_K)| < B^e_top B^(1−K) = B^(n'+1−K) u_{n'} = u_{n'}/B。
- |x_n (e_K − ê)| < 2 B^(e_top − K) = 2 u_{n'}/B²。
- |x_n ê − s H u_{n'}| < 3 + (E + 1)/B（§2.3）。

E' < 3 + (E² + E + 2 + 2/B)/B：种子之后 < 3 + 23/B，以后每级 < 3 + 14/B；截顶不增大。E < B/2 − 2，§2.2 的读数成立。
x_{n'} > r − 4 u_{n'} > 0（r > B^(e_top−1)，n' ≥ 2），负的修正不会借位出顶（`newton_update` 的不变量）。

截顶什么时候需要：x_{n'} − r 的正项是 −x_n (e − e_K) < 1/B、−x_n (e_K − ê) < 2/B² 和 H 高出 |t| 的 < 1/B，合计 < 3/B 个
u_{n'}；所以只有 r > B^e_top − 3/B u_{n'}（1/|b| 离 B^e_top 不到 3/B 个单位）时 x_{n'} 才可能到 B^e_top。门禁的随机和构造
输入都走不到它（变异：去掉截顶，门禁不报），它是证明需要的那一行。

### 2.5 输出

最顶一级 n' = k 直接写 z（k 个 limb，格点 e_top − k = L2）：|z − r| < 3 + 23/B < 4 单位 ≤ 2^leps。z ≤ B^k − 1（截顶），
z > B^(k−1) − 4，所以顶 limb 为零时只少一个 limb（z[k−2] ≠ 0），e − 1。符号是 b 的。inv 没有精确性的要求（契约 04）。

### 2.6 资源

- **自己的缓冲**（`inv_sizes`，各取一次，按 `take_bytes` 计价）：X（ns[L−1] 个 limb：最顶一级以下的各级，顶对齐原地更新，
  X_n 正好是 X_{n'} 的高 n 个 limb，X_n B^w 不用移动）、A（各级 n + nb（精确）或 n' + 3 的最大值）、F（w + 4 的最大值）、
  H（w + 2 的最大值）。
- **积**：每级先残差（mulmid (n'+3) × n，或 mul n × nb），再高半积（fmul 在 kt 处的方法：它自己的缓冲和积，同
  `fp_mul_query_method`），先后执行，取最大值。报价 = 缓冲 + 各级的最大值；不够时 needed = 缓冲 + 各级各个积最小一级的
  最大值（每个积都按自己的预算阶梯）。计划只存 k、读到的 limb 数 min(nb, k + 2)、方法，各级的积在执行时按同样的规则重算。
- **一次调用**（`fp_inv_fresh`）：阶梯在帧的剩余空间里跑，积按它们自己的 fresh 路径决定；z 只在最顶一级的两个积都成功以后
  才写，失败时 z 和 out 不动，返回查询的状态（needed）。
- **机器栈**：种子 `inv_stack_bytes(n₀)` ≤ 40,960 B，`core::mulhigh` 的 u52 草稿，整数积（NTT48 最深 131,072 B）；声明
  135,168 B（`spec/entries.json` fp_inv_x），门禁在 k 65537 量到 41,280 B（种子最深）。

### 2.7 门禁

`tests/gate/fp_inv_large_gate.cpp`：k 201..65537（路由的范围、499/500 的切换、S 级内核的尽头 512、积的各级）；除数长度
1、2、3、17、n − 1、n、n + 1（顶一级精确残差的分界）、k − 1 .. k + 3（窗口截断的分界）、2k + 5；八种数字（随机、全 1、2⁶³
后全零、B 的幂（截顶）、1 后随机、1 后全 1、小的顶 limb、B − 1 后全零）；每个方法强制，在恰好等于报价、末尾接 PROT_NONE 页
的帧里执行；报价处同一个计划，少一个字节时更小的一级（也执行）或 needed 恰好等于报价；一次调用的入口；比报价小的帧（失败时
z 不动）；|Z b̄ B^off − B^(k+nb−1)| < 4 b̄ 精确判定（参照积到 2000 × 2000，之上 `sbn4::mul`）。2026-10-26：29,422 项，最坏
1.74 单位，0.9 s。变异：精确残差的位置差一个 limb，被抓住；去掉一级的截顶，不报（§2.4）。

### 2.8 X 的谱存下来的一级（newton_spec，第 5 步，2026-10-26，`docs/design/spectrum.md`）

一级 n → n'（K = n' + 2，kt = w + 2）在 nb > n、积由调用者一个人跑（宽度 1）、并且有 PQ16 形状接受两个积时这样做
（`inv_spec`；否则这一级就是 §2.2–§2.4 的 newton）：形状由 `spectrum_query(K + 1, {(K, n, 环), (kt, n, 线性)})` 给，环长
L ≥ K + 1 个 limb；X_n 的正变换一次，两个积都用它。

- **残差**（环）：R = b_K X_n mod (B^L − 1)，规范（[0, B^L − 1)，和 `mul_pq16_cyclic` 逐位相同）。P = b_K X_n < B^(K+n)，
  P = P_hi B^L + P_lo，P_hi < B^(K+n−L) ≤ B^(n−1)。P_lo + P_hi < B^L + B^(n−1)，所以 R = P_lo + P_hi 或 P_lo + P_hi − (B^L − 1)
  （最多一次）。P_hi + 1 ≤ B^(n−1)，两种情形都有 ⌊R / B^(n−1)⌋ ≡ ⌊P_lo / B^(n−1)⌋ + {0, 1} (mod B^(L−n+1))；L − n + 1 ≥
  K + 2 − n = w + 4，⌊P_lo / B^(n−1)⌋ ≡ ⌊P / B^(n−1)⌋ (mod B^(w+4))。所以 W = R[n − 1 .. K + 1) ≡ ⌊P / B^(n−1)⌋ + c
  (mod B^(w+4))，c ∈ {0, 1} ⊂ [−1, 1]：§2.2 的窗口情形原样成立（A 顶上的零 limb 不改变 P，这里不放）。
- **修正**（线性）：X_n F_w，n + kt = K ≤ L 个 limb，精确；H = 它最高的 kt 个 limb = ⌊X_n F_w / B^n⌋（不截 X_n）。
  |t| / u_{n'} = X_n |F| / B^(n+2) = X_n F_w / B^n + X_n F_r / B^(n+2)，F_r < B²，第二项在 [0, 1)；所以
  |t| / u_{n'} − H ∈ [0, 2)，代替 §2.3 的 (−1/B, 3 + (E + 1)/B)。H 有 kt = w + 2 个 limb，正是 `newton_update` 读的。
- **一级的误差**：§2.4 的四项，最后一项 < 2：E' < 2 + (E² + 1 + 2/B)/B，不超过 §2.4 的界。阶梯里两种级混用（每级按它尺寸的
  路由），每一级都满足 §2.4，截顶、符号、输出同 §2.4、§2.5。
- **资源**：这一级的帧 = 表（`take_bytes(pq16_table_bytes, 128)`）+ 谱（`spectrum_bytes`，含页内偏移）+ 环的结果（L 个 limb）
  + 一次应用的草稿（两个用法的最大值），各一次 take；缓冲 X、A、F 同 §2.6（A 只在 nb < K 时补零用；R[n .. K) 直接给
  `newton_update`）。这个方法在一级里没有更小的一步：帧不够时 insufficient，needed = 缓冲 + 各级的最大值（newton 的级取它最小
  的一步）。团队宽度 > 1 时不用谱（`spectrum_apply` 是调用者一个人的，积在团队上更快），查询和执行用同一个宽度
  （计划的 threads、exec 的团队）。
- **折回和团队**（第 5 步 5c/5d）：残差是中间积用法（`spectrum_mode::middle`：环 L ≥ K + 2 时上面的推导，c ∈ {0, 1}；环短一点时
  走中间积的折回 `mulmid_fold_window`，c ∈ [−1, 1]，`mulmid-error.md` 的 PQ16 fold），§2.2 的窗口情形都成立；修正是线性用法，
  环短时低位由 mullo、`fold_bnm1`（中国剩余定理）补出，仍是精确积，H 的误差 [0, 2) 不变。形状取残差的路由在这个宽度上的
  PQ16 形状（环或折回，调优量过的），团队上谱的正变换和应用在路由的 rank 上（`pq16_forward_team` / `pq16_apply_team`，和单线程的
  逐位相同），折回的短积按同样的宽度。
- **NTT48**（5e）：残差的路由是 NTT48 的中间积（Flat 或 Bailey 的）时，修正也写成同一个中间积：A₂ = [F_w, 0^(K+1−kt)]
  （K + 1 个 limb），W₂ = mulmid(A₂, X_n) ≡ ⌊X_n F_w / B^(n−1)⌋ + c (mod B^(w+4))，c ∈ [−1, 1]。X_n F_w < B^(n+kt) = B^K，
  ⌊X_n F_w / B^(n−1)⌋ < B^(kt+1)，不绕回；值为 0 而 c = −1 时读出全 1，读作 0（`window_floor`）。H = W₂ 的第 [1, kt + 1) 个
  limb：H − ⌊X_n F_w / B^n⌋ ∈ {−1, 0, 1}，所以 |t| / u_{n'} − H ∈ (−1, 3)，§2.4 的最后一项仍 < 3：E' < 3 + (E² + 1 + 2/B)/B。
  两个积是同一个计划（同样的 (K + 1) × n），X_n（短边）的正变换算一次（`ntt48_forward`：Flat 每个素数的谱，Bailey 的行和列
  之后的 A 平面），两次应用都和 `ntt48_execute` 逐位相同（`ntt48_spectrum_gate`）。
- **门禁**（§2.7 加上这个方法，同样的组合，强制）：2026-10-26，38,699 项，1,572 个 newton_spec 计划（846 个顶一级在谱上；
  其余是精确残差或 PQ16 不接受的尺寸），最坏 1.736 单位，1.13 s。变异：窗口取 R + n（差一个 limb）、修正读 R + (n − 1)，
  都被抓住。谱本身：`pq16_spectrum_gate`，149 个形状，线性 417、环 417（344 个折回），和新算的积逐位相同，存下的谱不变。

## 3. rsqrt（第 3 步，2026-10-26）

路由：k ≤ 200 内联 S 级内核；之上查调优表（默认表 `tuning-2026-10-26c`：S 级内核到 512，Newton 阶梯从 513；inv 同样
到 512；没有表时的规则：S 级内核到 512）。

记号：x > 0 精确、规范，nx 个 limb，B^(ex−1) ≤ x < B^ex；e_top = ⌊(2 − ex)/2⌋，c₀ = ex + 2 e_top ∈ {1, 2}（ex 奇 1、偶 2），
r = 1/√x ∈ (B^(e_top−1), B^e_top]（等号只在 ex 奇、x = B^(ex−1)）。第 n 级：0 ≤ Y_n ≤ B^n − 1，y_n = Y_n u_n，
u_n = B^(e_top−n)，|r − y_n| < E u_n。δ = (r − y_n)/r，|δ| < E u_n / r < E B^(1−n)。

### 3.1 阶梯、种子

尺寸 n = ⌈(n' + 3)/2⌉（`rsqrt_chain`：w = n' − n ≤ n − 3），种子是 S 级内核在 leps₀ = 64 (e_top − n₀) + 2（契约：< 4 u_{n₀}），
放法和截顶同 §2.1（截顶引理用 r ≤ B^e_top）。

### 3.2 Newton 的代数

e = 1 − x y_n² = 2δ − δ²，y_n (1 + e/2) = r (1 − δ)(1 + δ − δ²/2) = r (1 − 3δ²/2 + δ³/2)，所以
r − y_n (1 + e/2) = r δ² (3 − δ)/2 ∈ [0, 1.51 E² u_n² / r)，以 u_{n'} 为单位 < 1.51 E² B^(n' − 2n + 1) ≤ 1.51 E²/B²（n' ≤ 2n − 3）。
|e| < 2.01 E B^(1−n)。

### 3.3 残差

S = Y_n²（精确，2n 个 limb，`sbn4::sqr`），y_n² = S B^(2e_top − 2n)。K = n' + 3，x_K = x 的最高 K 个 limb（nx < K 时下面补零，
就是 x），0 ≤ x − x_K < B^(ex−K)；e_K = 1 − x_K y_n²，0 ≤ e_K − e = (x − x_K) y_n² < B^(c₀ − K)(1 + ε)。

- **窗口**（nx > n）：长操作数 [S, 0]（an = n + n' + 4 个 limb，两种奇偶同一个形状），短操作数 x_K（bn = K），
  W = mulmid ≡ ⌊P / B^(K−1)⌋ + c (mod B^(n+2))，P = S X_K，x_K y_n² = P B^(c₀ − K − 2n)。Ẽ = B^(K+2n−c₀) − P = e_K B^(K+2n−c₀)；
  n ≥ 3 时 B^(2n − c₀ + 1) ≡ 0 (mod B^(n+2))，⌊P / B^(K−1)⌋ = B^(2n−c₀+1) − ⌈Ẽ / B^(K−1)⌉。
  |Ẽ / B^(K−1)| = |e_K| B^(2n−c₀+1) < 2.01 E B^(n−c₀+2) + 1.01 B^(2n+1−K)，而 2n + 1 − K ≤ n − c₀ + 1（n' ≥ n + 1），所以
  |F| < 2.03 E B^(n−c₀+2) + 2 < B^(n+2)/2（E ≥ 1），补码读数精确：F = −signed(W) = ⌈Ẽ / B^(K−1)⌉ − c，
  ê = F B^(c₀ − 1 − 2n)，|ê − e_K| < 2 B^(c₀ − 1 − 2n)。
- **精确**（nx ≤ n）：P₀ = S x̄（2n + nx 个 limb），x y_n² = P₀ B^(c₀ − 2n − nx)，Ẽ₀ = B^(2n+nx−c₀) − P₀ = e B^(2n+nx−c₀)，
  |Ẽ₀| < 2.01 E B^(n+nx−c₀+1) < B^(n+nx+1)/2，n ≥ 3 时 B^(2n+nx−c₀) ≡ 0 (mod B^(n+nx+1))，所以
  Ẽ₀ = −signed(P₀ mod B^(n+nx+1))；F = ⌊|Ẽ₀| / B^(nx−1)⌋（n + 2 个 limb，同一个刻度 B^(c₀−1−2n)），|ê − e| < B^(c₀−1−2n)。

### 3.4 修正 t = y_n ê / 2

以 u_{n'} 为单位，2|t| / u_{n'} = Y_n |F| B^(n' − 3n + c₀ − 1)。kt = w + 2；Y_w = Y_n 的最高 kt 个 limb，F_w = |F| 的第
[n − c₀ + 1 − w, n − c₀ + 3) 个 limb（|F| 的有效部分的最高 kt 个），H = high(Y_w, F_w)（同 §2.3，Y_w F_w / B^kt − H ∈ (−1/B, 2)），
H_h = ⌊H/2⌋（`halve`）。截断：Y_r |F| ... < 2.03 E / B，Y_w B^(n−kt) F_r ... < 1，所以 2|t|/u_{n'} − H ∈ (−1/B, 3 + 2.03 E/B)，
|t|/u_{n'} − H_h ∈ (−1/(2B), 2 + 1.015 E/B)。

### 3.5 一级的误差和输出

Y_{n'} = Y_n B^w + s H_h（s = F 的符号），正向溢出截顶（§2.4 的 `newton_update`）。以 u_{n'} 为单位：

r − y_{n'} = [r − y_n (1 + e/2)] + y_n (e − e_K)/2 + y_n (e_K − ê)/2 + (y_n ê/2 − s H_h u_{n'})

- 第一项 ∈ [0, 1.51 E²/B²)（§3.2）；
- |y_n (e − e_K)/2| < B^(n' + c₀ − K)(1 + ε)/2 ≤ 0.51/B；
- |y_n (e_K − ê)/2| < B^(n' + c₀ − 1 − 2n)(1 + ε) ≤ 1.01/B²；
- |y_n ê/2 − s H_h u_{n'}| < 2 + 1.015 E/B。

E' < 2 + (1.015 E + 0.51)/B + (1.51 E² + 1.01)/B²：种子之后 < 2 + 4.6/B，以后 < 2 + 2.6/B。最顶一级 n' = k 写 z：
|z − r| < 2 + 4.6/B < 4 单位；顶 limb 为零时少一个 limb（r > B^(e_top−1)）。门禁量到的最坏 2.000 单位：界几乎达到（H_h 的
取整和两项截断同号时）。

### 3.6 资源

自己的缓冲（`rsqrt_sizes`）：Y（ns[L−1]）、S（窗口时 n + n' + 4，精确时 2n）、P（精确时 2n + nx）、F（n + 2）、H（w + 2）、
XK（n < nx < n' + 3 时 x 的窗口补零，n' + 3）；没有用到的不取。每级的积：平方 n × n、残差（mulmid (n + n' + 4) × (n' + 3)，
或 mul 2n × nx）、高半积（fmul 在 kt 处的方法），先后执行，报价同 §2.6。机器栈：种子 `rsqrt_stack_bytes(n₀)` ≤ 67,840 B
加积的；声明 135,168 B（`spec/entries.json` fp_rsqrt_x），门禁在 k 65537 量到 54,280 B。

**代价**（2026-10-26 实测）：残差的中间积是 (3n, 2n) 形状，环长 ≥ 3n：PQ16 折回约 1.7 M(n)，NTT48 中间积约 1.35–1.4 M(n)
（262K 以上）；一级 ≈ 平方 0.65 + 残差 1.7 + 高半积 1.0 ≈ 3.4 M(n)（inv 是 2.05）。mulmid 的路由是按 Newton 形状
(k − 1) × ⌊k/2⌋ 调的：键处的环放不下 (3n, 2n) 的形状时（k = 499、2543、5087、10173 等），原来退到整个积（约 3 M(n)，
rsqrt 曲线上 +44 % 的台阶）；现在取后面 8 个区间里第一个能跑它的（更大的 PQ16 环或 NTT48），1.7–2.2 M(n)
（`plan/mulmid.cpp` route_rule 的 larger()，10880253）。

### 3.7 门禁

`tests/gate/fp_rsqrt_large_gate.cpp`：同 §2.7 的结构（k 201..65537，x 的长度 1、2、3、17、n − 1 .. n + 1、k − 1 .. k + 4、
2k + 5，八种数字，两种指数奇偶，每个方法强制在恰好等于报价的帧里，报价的阶梯，一次调用，比报价小的帧，栈）；判定
(Z − 4)² X < B^s < (Z + 4)² X 精确（s = nx + 2k − c₀），由 Z X 和 Z (Z X) 两个积加线性项得到。2026-10-26：31,602 项，最坏
2.000 单位，0.76 s（tsan 1.97 s）。变异：c₀ 固定成 1（偶指数时 F_w 的位置错一个 limb）1,258 个失败；去掉 H 的减半 2,307 个。

## 4. div：倒数上的一级 Karp-Markstein（第 4 步，2026-10-26）

路由：k ≤ 200 内联 S 级内核（它自己在 22..512 也是倒数上的 Karp-Markstein，`div_km.cpp`）；之上查调优表（S 级内核到 512，
之上 km）。

记号：a、b 精确，na、nb 个 limb；e_q = ea − eb + 1（|a/b| < B^e_q，且 > B^(e_q−2)），Q = |a|/|b|，k = e_q − L2，u = B^L2，
u' = u/B（保护 limb 的格点）。h = ⌈(k + 3)/2⌉，K = k + 2，kt = k + 3 − h（≤ h）。

- **y**：1/|b| 在 h 个 limb（inv 的路由：S 级内核或阶梯，契约 < 4 B^(1−eb−h)；放法和截顶同 §2.1）。
  ε = 1 − |b| y，|ε| < 4 B^(1−h)。
- **q₀** = high(a 的最高 h 个 limb（不足时下面补零），Y)：格点 e_q − h。|a| y 的截断 < 1、高半积 < 2（§2.3）、y 的误差 |a| · 4 B^(1−eb−h)
  < 4 B^(e_q − h)：|Q − q₀| < 7 B^(e_q − h)。
- **残差 r = |a| − |b| q₀**：b_K = |b| 的最高 K 个 limb，P = b̄_K Q₀ 在格点 ea + 1 − h − K。W = mulmid([b_K, 0], Q₀) ≡ ⌊P / B^(h−1)⌋ + c
  (mod B^(K−h+2))（nb ≤ h 时 P 精确由 sbn4::mul 得到，c = 0）；A = |a| 在同一格点（ā B^(h+K−1−na)），A_mid = ⌊A / B^(h−1)⌋ mod B^(K−h+2)（a 的第
  na − K 个 limb 起，`sub_from`）。|A − P| < (|b| · 7 B^(e_q−h) + B^(eb−K) B^e_q) / B^(ea+1−h−K) < 7.01 B^K，所以
  R̂ = A_mid − W 的补码读数精确：R̂ = (A − P)/B^(h−1) + θ − c，|θ − c| < 2。以实数计 r̂ = R̂ B^(ea−k−2)，
  r̂ − r = (|b| − b_K) q₀ + δ，0 ≤ (|b| − b_K) q₀ < B^(ea+1−K)，|δ| < 2 B^(ea−k−2)。
- **t = y r̂**：以 u' 计 t/u' = Y R̂ / B^(h+1)；Y_w = Y 的最高 kt 个 limb，R_w = |R̂| 的最高 kt 个（|R̂| 的 K − h + 2 个 limb 去掉最低一个），
  H = high(Y_w, R_w)：截断 < 1 + 7.02/B，高半积 (−1/B, 2)，|t|/u' − H ∈ (−1/B, 3 + 7.02/B)。
- **q** = Q₀ B^(k+1−h) ± H（k + 1 个 limb，格点 L2 − 1，正向溢出截顶，`newton_update`），z = ⌊q / B⌋。

误差（以 u' 计）：Q − (q₀ + t) = (Q − q₀) ε − y (r̂ − r) − (t − ŧ)，其中

- |(Q − q₀) ε| < 28 B^(e_q − 2h + 1)/u' = 28 B^(k + 2 − 2h) ≤ 28/B（2h ≥ k + 3）；
- |y (|b| − b_K) q₀| < B^(1−eb) B^(ea+1−K) = B^(k+2−K) = 1；|y δ| < 2；
- |t − ŧ| < 3 + 7.02/B。

合计 < 6 + 36/B 个 u'，再取 ⌊q/B⌋ 加 < 1 个 u：|z − Q| < 1 + 6.1/B 单位 < 4。Q > B^(e_q−2)，z 的顶上最多两个零 limb，
都去掉（e 跟着减）。符号是两个的异或。资源（`div_sizes`）：Y、Q₀（h）、A（K + 1 或 h + nb）、W（K − h + 2，也放 a 补零的
顶）、H（kt）、Q（k + 1）；积：inv(h) 的计划、q₀ 的高半积、残差（mulmid (k + 3) × h 或 mul h × nb）、t 的高半积，先后执行。
代价 ≈ inv(h) + 3 M(h)。

### 4.1 y 的谱存下来（km_spec，第 5 步，2026-10-26）

在调用者一个人跑（宽度 1）并且有 PQ16 形状接受两个积时（`km_spec_plan`：环 ≥ 2h，用法 (h, h)、(kt, h) 都是线性）：Y 的正变换
一次；q₀ = ⌊A_h Y / B^h⌋（A_h Y 精确，取最高 h 个 limb），H = ⌊Y R_w / B^h⌋（Y 不截断，精确积的最高 kt 个 limb）。

- q₀：⌊·⌋ 的误差 [0, 1) 在 §4 的"高半积 < 2"之内，|Q − q₀| < 7 B^(e_q − h) 不变。
- t：t/u' = Y |R̂| / B^(h+1)，|R̂| = R_w B + R₀（R₀ < B），Y R₀ / B^(h+1) < 1；所以 |t|/u' − H ∈ [0, 2)，代替 §4 的
  (−1/B, 3 + 7.02/B)。
- 误差合计 < 5 + 28/B 个 u'，|z − Q| < 1 + 5.03/B 单位。
- 资源：Y 的谱、表和积的结果（环长个 limb）从 q₀ 一直留到 t（`spec_hold_bytes`），残差的积在剩下的空间里报价；这一级的帧 =
  自己的缓冲 + max(inv(h)，留着的 + max(一次应用，残差的积))。帧不够时 insufficient（这个方法没有更小的一步）。
- 门禁 `fp_div_large_gate`（km_spec 强制，同样的组合）：2026-10-26，33,728 项，1,329 个 km_spec 计划都在谱上，最坏 1.106 单位。
  变异：q₀ 取 RP + (h − 1)，被抓住（1,329 处）。两个积是线性用法：环短于 2h 时折回（mullo + `fold_bnm1`，精确），上面的误差
  不变；形状和 rank 取 h × h 积的路由的（§2.8 的"折回和团队"）。NTT48（(2h + 1) × h 的中间积的路由是 NTT48 的中间积时）：两个积
  都写成这个中间积（因子补零到 2h + 1 个 limb，§2.8 的 NTT48），窗口 h + 2 个 limb，取第 [1, ·) 个 limb：q₀ − ⌊a_h Y / B^h⌋ ∈
  {−1, 0, 1}，|q₀ − a_h Y / B^h| < 2，在 §4 的"高半积 < 2"之内；H 同样，|t|/u' − H ∈ (−1, 3)，在 §4 的
  (−1/B, 3 + 7.02/B) 之内，误差界和 §4 一样。

## 5. sqrt：平方根倒数上的一级 Karp-Markstein（第 4 步，2026-10-26）

路由：k ≤ 200 内联 S 级内核；之上查调优表（S 级内核到 512，之上 km）。

记号：x > 0，nx 个 limb；e_s = ⌈ex/2⌉（√x < B^e_s，> B^(e_s−1)），e_r = ⌊(2 − ex)/2⌋，c₀ = ex + 2 e_r ∈ {1, 2}，ex + e_r =
e_s + c₀ − 1，e_s + e_r = 1。k = e_s − L2，u = B^L2，u' = u/B。h = ⌈(k + 5)/2⌉，kt = k + 2 + c₀ − h ≤ h，w = k + c₀ − h。

- **y**：1/√x 在 h 个 limb（rsqrt 的路由，< 4 B^(e_r − h)）；ε = 1 − y√x，|ε| < 4 B^(1−h)。
- **s₀** = high(x 的最高 h 个 limb, Y)：格点 g_s = e_s + c₀ − 1 − h；|√x − s₀| < (4 + 1 + 2) B^(g_s) = 7 u_s。
- **残差 r = x − s₀²**：P = S₀²（精确，`sbn4::sqr`，格点 2 g_s）；x 在 P 的格点上是 x̄ B^(2h − c₀ − nx)；|r| = |√x − s₀|(√x + s₀)
  < 14.1 B^(e_s + g_s)，以 P 的单位 < 14.1 B^(h+1−c₀)。取 P 和 x 的第 [0, L) 个 limb（L = h + 3，x 的第 nx + c₀ − 2h 个 limb 起，
  更低的 x 舍去：δr ∈ [0, 1)），R̂ = x 的窗口 − P 的窗口 (mod B^L)，|r| < B^L/2，补码读数精确。
- **t = y r̂ / 2**：以 u' 计 2t/u' = Y R̂ B^(2c₀ + k − 3h)；Y_w = Y 的最高 kt 个 limb，R_w = |R̂| 的第 [h + 2 − c₀ − kt, h + 2 − c₀) 个
  limb，H = high(Y_w, R_w)，H_h = ⌊H/2⌋：截断 < 1/2 + 7.1/B，|t|/u' − H_h ∈ (−1/(2B), 2 + 7.1/B)。
- **s** = S₀ B^w ± H_h（w + h = k + c₀ 个 limb，格点 L2 − 1；溢出截顶，c₀ = 2 时再截到 B^(k+1) − 1：√x < B^e_s），z = ⌊s/B⌋。

误差（以 u' 计）：√x − (s₀ + y r/2) = (√x − s₀)(ε + d/2 − ε d/2)，d = (√x − s₀)/√x：< 7 u_s (4 B^(1−h) + 3.5 B^(c₀−h))，以 u'
计 < 25 B^(c₀ + k − 2h + 2) ≤ 25/B（2h ≥ k + 5）；y (r − r̂)/2 < B^(2c₀ + k − 2h)/2 ≤ 1/(2B)；|t − ŧ| < 2 + 7.1/B。合计
< 2 + 33/B 个 u'，|z − √x| < 1 + 2.1/B 单位 < 4。z 的顶 limb 为零时少一个。资源（`sqrt_sizes`）：Y、S₀（h）、P（2h，也放 x
补零的顶）、W（h + 3）、H（k + 4 − h）、Q（k + 2）；积：rsqrt(h) 的计划、s₀ 的高半积、S₀²、t 的高半积（两种奇偶的 kt 都报价）。
代价 ≈ rsqrt(h) + 2.65 M(h)。

### 5.1 y 的谱存下来（km_spec，第 5 步，2026-10-26）

同 §4.1：环 ≥ 2h，用法 (h, h) 和两种奇偶的 (kt, h)，都是线性。s₀ = ⌊X_h Y / B^h⌋（误差 [0, 1)，在 §5 的"高半积 < 2"之内），
H = ⌊Y R_w / B^h⌋（Y 不截断）。2t/u' = Y |R̂| B^(2c₀ + k − 3h)；R_w 是 |R̂| 的第 [s_lo, s_lo + kt) 个 limb（s_lo = h + 2 − c₀ − kt），
|R̂| < B^(h+2−c₀)（§5 的 |r| 界），所以 |R̂| = R_w B^(s_lo) + R_lo，R_lo < B^(s_lo)，而 s_lo + 2c₀ + k − 3h = −h：
2t/u' = Y R_w / B^h + Y R_lo / B^(h + s_lo)，后一项 < 1。2t/u' − H ∈ [0, 2)，|t|/u' − H_h ∈ [0, 3/2)，代替 (−1/(2B), 2 + 7.1/B)；
误差合计 < 3/2 + 26/B 个 u'，|z − √x| < 1 + 1.6/B 单位。资源同 §4.1（残差的积是 S₀²）。门禁 `fp_sqrt_large_gate`（km_spec
强制）：49,579 项，1,681 个 km_spec 计划都在谱上，最坏 1.000 单位。变异：H 取 RP + (h + 1)，被抓住（1,656 处）。NTT48 同
§4.1：s₀ 和 H 都是 (2h + 1) × h 的中间积的窗口，误差各 ±1，|t|/u' − H_h ∈ (−1/2, 3/2)，在 §5 的界之内。

## 6. rsqrt 的三阶（Halley）级（2026-10-26，主人："fix the rsqrt/sqrt performance issue"）

一级的方法按它自己的尺寸的路由（`rsqrt_ladder`：S 级内核、newton（§3）或 halley），默认表 `tuning-2026-10-26f`：S 级内核
到 512，之上都是 halley。记号同 §3（x、ex、e_top、c₀、r、u_n、E、δ）。一级 n → n'，n' ≤ 3n − 4（n = ⌈(n' + 4)/3⌉），
K = n' + 3，len = K − n + 3，w = n' − n。

### 6.1 代数

e = 1 − x y² = 2δ − δ²；y (1 + e/2 + 3e²/8) = r (1 − δ)(1 + δ + δ² − 1.5δ³ + 0.375δ⁴) = r (1 − 2.5δ³ + 1.875δ⁴ − 0.375δ⁵)，
所以 |r − y (1 + e/2 + 3e²/8)| < 2.51 r |δ|³ < 2.51 E³ B^(e_top + 3 − 3n)，以 u_{n'} 计 < 2.51 E³ B^(n' + 3 − 3n) ≤ 2.51 E³/B。

### 6.2 残差

S = Y_n²（精确，2n 个 limb）。x_K = x 的最高 K 个 limb（不足时下面补零），P = X_K S，x_K y² = P B^(c₀ − K − 2n)，
Ẽ = B^(K+2n−c₀) − P = e_K B^(K+2n−c₀)。

- **窗口**（nx > n）：长操作数 [x_K, 0^(n+2)]（K + n + 2 个 limb），短操作数 S（bn = 2n），W ≡ ⌊P / B^(2n−1)⌋ + c (mod B^len)。
  n ≥ c₀ + 2 时 B^(K+1−c₀) ≡ 0 (mod B^len)，⌊P / B^(2n−1)⌋ = B^(K+1−c₀) − ⌈Ẽ / B^(2n−1)⌉；|Ẽ / B^(2n−1)| = |e_K| B^(K+1−c₀)
  < 2.01 E B^(K+2−c₀−n) + 1 ≪ B^len / 2，补码读数精确：F = −signed(W)，ê = F B^(c₀−1−K)，|ê − e_K| < 2 B^(c₀−1−K)，
  |F| < 2.03 E B^(K+2−c₀−n)。
- **精确**（nx ≤ n）：P₀ = S x̄，Ẽ₀ = −signed(P₀ mod B^(n+nx+1)) = e B^(2n+nx−c₀)（同 §3.3），F = Ẽ₀ B^(K+1−2n−nx)（精确，
  K + 1 − 2n − nx ≥ 0），ê = e。

### 6.3 c = e/2 + 3e²/8

F_t = |F| 去掉低 n − 3 个 limb（|F| = F_t B^(n−3) + F_r），F2 = ⌊F_t² / B^(K+7−c₀−2n)⌋：F² / B^(K+1−c₀) − F2 ∈ [0, 1 + 4.06 E/B)
（截掉的 2|F| F_r + F_r² 除以 B^(K+1−c₀) < 4.06 E B^(c₀−3)，再加取整）。F2 是 ê² 在 F 的刻度上（ê² = F² B^(2(c₀−1−K))）。
C = 4 s_F |F| + 3 F2（有符号整数，|C| < len 个 limb），ĉ = C B^(c₀−1−K)/8：|ĉ − (ê/2 + 3ê²/8)| < (3/8)(1 + 4.06 E/B) B^(c₀−1−K)。

### 6.4 修正 t = y ĉ

以 u_{n'} 计 y ĉ / u_{n'} = Y |C| B^(c₀−n−4) / 8。C_w = |C| 去掉低 d = 3 − c₀ 个 limb，T = ⌊Y C_w / (8 B^(n+1))⌋（整个积 Y × C_w，
`sbn4::mul`，再右移 n + 1 个 limb 和 3 位）：y ĉ / u_{n'} − T ∈ [0, 1 + 1/(8B))（C 的低 d 个 limb < B^(d+c₀−4)/8 = 1/(8B)，取整 < 1）。
|t| / u_{n'} < 1.03 E B^(w+1)，T 在 w + 2 个 limb 里（`halley_level`，checked 构建断言其余为零）。

### 6.5 一级的误差

Y_{n'} = Y_n B^w + s_C T（`newton_update`，正向溢出截顶，§2.4），以 u_{n'} 计：

- §6.1 < 2.51 E³/B；
- e 和 e_K（x 的截断，e_K − e ∈ [0, B^(c₀−K)(1 + ε))）：y (1/2 + O(e)) (e_K − e) < B^(n' + c₀ − K)/2 (1 + ε) ≤ 0.51/B；
- e_K 和 ê：< B^(c₀ − 4)(1 + ε) ≤ 1.01/B²；§6.3：< (3/8)(1 + 4.06 E/B) B^(c₀ − 4)；e² 的这两项差的平方项 O(E B^(−n)) 可以忽略；
- §6.4：< 1 + 1/(8B)。

E' < 1 + (2.51 E³ + 0.52)/B + 2/B² < 1.02（E < 4）；最顶一级直接写 z，|z − r| < 1.02 单位。门禁（`fp_rsqrt_large_gate`，每个方法
强制）：halley 最坏 1.000 单位，newton 1.302，S 级内核 2.000（2026-10-26，44,019 项）。

### 6.6 资源和代价

缓冲（`rsqrt_sizes`，按每级的方法取最大）：Halley 级 S（2n）、XA（K + n + 2）或 P（2n + nx）、F（len）、Q（2(len − n + 3) + 1）、
C（len）、PF（n + len − 1）、H（w + 4）。积：平方 n × n、残差（mulmid (K + n + 2) × 2n 或 mul 2n × nx）、平方 F_t（约 n + 9 limb）、
整个积 (len − d) × n（两种奇偶都报价）。实测（2026-10-26，W1）：一级（n = k/3 → k）的积约 5.0–6.2 M(k/3)，和 Newton 一级
（k/2 → k）差 −5..+8 %，下面的各级从 k/3 开始，整个 rsqrt 比全 Newton 快 12–26 %（k 513..4M）。

## 7. fsqrt：S 级的根延伸到 512 以上（km_root，2026-10-26）

512 < k ≤ 1019（`fp_sqrt_root_max`），默认表 `tuning-2026-10-26g`：S 级内核到 512，km_root 513..1019，km（§5）从 1020。
记号同 §5（e_s、e_r = 1 − e_s、c₀、u' = B^(e_s − k − 1)）。h₀ = 512，h_y = k + 5 − h₀ ≤ 512。

- **s₀**：块根（S 级内核）在 h₀ 个 limb（格点 e_s − h₀，顶 limb 非零）：Δ = √x − s₀，|Δ| < 4 B^(e_s − h₀)。
- **y**：1/s₀ 的 S 级内核在 h_y 个 limb（格点 e_r − h_y；1/s₀ ≤ B^(e_r)，截顶同 §2.1）：η = y − 1/s₀，|η| < 4 B^(e_r − h_y)。
- **一级**：s = s₀ + y (x − s₀²)/2，精确时 √x − s = (√x − s₀)(1 − y (√x + s₀)/2) = −Δ²/(2 s₀) − η Δ (s₀ + Δ/2)：
  |Δ²/(2 s₀)| < 8 B^(e_s − 2h₀ + 1)，以 u' 计 8 B^(k + 2 − 2h₀) ≤ 8/B³（k ≤ 2h₀ − 5）；|η Δ s₀| < 16 B^(e_s + 1 − h_y − h₀)(1 + ε)，
  以 u' 计 16 B^(k + 2 − h_y − h₀) = 16/B³。
- **残差**：P = s₀² 在格点 2(e_s − h₀)；|r| = |Δ|(√x + s₀) < 8.04 B^(2e_s − h₀)，以 P 的单位 < 8.04 B^h₀。窗口 [p₀, p₀ + L)，
  p₀ = 2h₀ − k − 4，L = h_y + 1：中间积 [0^(k+3−h₀), S₀, 0, 0]（k + 5 个 limb）× S₀（h₀）的窗口 [h₀ − 1, k + 5) 正好是 P 的
  [p₀, p₀ + L)，误差 c ∈ [−1, 1] 在 p₀；x 在 P 的格点上是 x̄ B^(2h₀ + c₀ − 2 − nx)（2e_s = ex + 2 − c₀），取它的第 nx − k − 2 − c₀
  个 limb 起（更低的舍去）。|r| 在第 L − 2 个 limb，补码读数精确。r̂ − r < 3 个 P 的 p₀ 单位，乘 y/2 以 u' 计 < 1.5/B²。
- **修正**：t = y r̂/2，以 u' 计 Y |R̂| / (2 B^(h_y + 2))，T = ⌊Y |R̂| / B^(h_y+2)⌋（整个积）再 ⌊/2⌋：t − T ∈ [0, 1.5)；
  |t| < 4.02 B^(h_y − 3) u'，T 在 w + 2 = h_y − 2 个 limb 里（w = k + 1 − h₀）。
- **输出**：q = S₀ B^w ± T（k + 1 个 limb，格点 L2 − 1，截顶在 B^(k+1) − 1），z = ⌊q/B⌋：|z − √x| < 1 + (1.5 + 18/B)/B 单位。

门禁（`fp_sqrt_large_gate`，k 513、514、600、800、1019 强制 km_root，1020 以上 unsupported）：440 个计划，最坏 ≤ 1.000 单位；
变异：x 的窗口差一个 limb，69 个失败。代价：S(512) + inv(h_y) + 带状中间积 (k + 5) × 512 + h_y × (h_y + 1) 的积，随 k − 512
增长：513 处 5.46 µs（S 级 512 是 4.93，原来 km 7.31），560 处 6.8（km 8.4）。

## 8. 短操作数（short_div、short_root；docs/design/unbalanced.md 第 6 步，2026-10-27）

按操作数的长度选，不查路由表：除数 b（inv、div）或 x（sqrt）至多 `fp_short_limbs` = 2 个 limb。

### 8.1 除法核心（core::div_short）

q = ⌊(R B^(nn+s) + N B^s) / D⌋，D 是一或两个 limb，R < D。D 左移 c 位（顶位为 1，D' = 2^c D），被除数一起左移：每一步的余数
r' = 2^c r < D'，商的每个 limb 是一次 2/1（D 一个 limb）或 3/2（两个 limb）带预计算倒数的除法（Möller、Granlund 2011 的算法
4、5、6），商和余数都精确；最后 r = r' / 2^c。低 s 个 limb 的被除数是零，商只取决于余数：r'_{i+1} = (r'_i B) mod D'。所以把这
s 个 limb 分成 J 条链（一个 limb J = 8，两个 J = 4），第 j 条从位置 s − jS 往下走 S = ⌊s/J⌋ 步，起点
r'_j = (r'_0 B^(jS)) mod D' = r'_{j−1} X mod D'，X = B^S mod D'（平方乘，模乘是一次乘积加一或两次 3/2 步）。2^c 的因子在
r' 和 D' 里一致，所以在 D' 下算模乘就对。最后一条链接着往下做剩下的 s − JS 个 limb，它的余数就是整个的余数。门禁
`div_short_gate`：q D + r_out = r_in B^(nn+s) + N B^s 逐字成立，r_out < D，两段（被除数的 limb、零尾）和一次相同。

### 8.2 inv、div（short_div）

- **inv**：b = D B^(eb − nb)，1/b = B^(nb − eb) / D。k = inv_need，格点 L2 = e_top − k（e_top = 1 − eb），以单位计 1/b =
  B^(k + nb − 1) / D，z = ⌊B^(k + nb − 1) / D⌋（R = B^(nb − 1) < D 再接 k 个零 limb）。D < B^nb 时 z > B^(k − 1)，k 个 limb、顶
  limb 非零；D = B^(nb − 1)（b 是 B 的幂）时 1/b = B^e_top 精确，z = 1 在 e_top + 1。误差 < 1 单位。
- **div**：a = A B^(ea − na)，k = div_need，L2 = ea − eb + 1 − k，以单位计 a/b = A B^s / D，s = nb − na + k − 1。s ≥ 0：被除数
  A 接 s 个零 limb；s < 0：A 的低 −s 个 limb 舍去，⌊⌊A / B^(−s)⌋ / D⌋ = ⌊A / (B^(−s) D)⌋，同一个 floor。两个 limb 时 A 的顶 limb
  作余数输入（< B ≤ D）。z = ⌊a/b 以单位计⌋，误差 < 1 单位；A ≥ B^(na − 1) 时 z > B^(k − 2)，顶 limb 至多一个零；k = 1 时 z 可以是
  0（|a/b| < 1 单位），输出零（e = ns = 0）。
- 符号：商的大小按 |a|、|b| 取 floor（向零截断），误差界对称。没有帧（z 的 k 个 limb 就够），从不失败。

### 8.3 sqrt（short_root）

k = sqrt_need，L2 = ⌈ex/2⌉ − k。y = 1/√x 用 rsqrt 的路由在 k + 2 个 limb：L2y = ⌊(2 − ex)/2⌋ − k − 2 = −⌈ex/2⌉ − k − 1，
leps_y = 64 L2y + 2，|y − 1/√x| < 2^(leps_y) = 4 B^L2y。z = ⌊x y / B^L2⌋：x y 的精确积 P = X Y（nx + n_y 个 limb）在格点
(ex − nx) + L2y = ⌊ex/2⌋ − nx − k − 1，比 L2 低 nx + 1（ex 奇数再加 1）个 limb，舍去。
|x y − √x| = x |y − 1/√x| < B^ex · 4 B^L2y = 4 B^(ex − ⌈ex/2⌉ − k − 1) ≤ 4 B^(L2 − 1)，即 < 4/B 单位；截断 < 1 单位，合计
< 1 + 2^−62 单位。√x < B^e_top，ex 偶数时离 B^e_top 至少 B^(k − nx)/2 单位（x ≤ B^ex − B^(ex − nx)），奇数时 √x < B^(e_top − 1/2)；k ≥ nx 时这个差大于 4/B 单位，z 在 k 个 limb 内（查询在 k < nx 时 unsupported）。
帧：y（k + 2）和 P（k + 2 + nx）两块，加 rsqrt 在 k + 2 的报价。门禁 `fp_sqrt_large_gate`（nx ≤ 2 时强制 short_root，按 2 个
单位查）。

### 8.4 代价（同进程探针，W1，2026-10-27）

- div_short：零尾一个 limb 0.74 ns/limb（8 条链），两个 limb 1.31；有被除数 limb 的部分是一条链，2.6、3.2 ns/limb。
- inv、div ÷ S 级内核（k ≤ 512）：一个 limb 的 inv 0.51–0.68（k 3..64）、0.34（128）、0.12（384）；两个 limb 0.74–1.00（3..64）、
  0.56（128）、0.21（384）；div（a 有 k 个 limb、b 一个 limb）0.42–0.60，a 一个 limb 0.10–0.55。k = 2 时 S 级内核快（1.44–1.96），
  所以从 k = 3 起（`fp_short_div_min`）。
- sqrt：x y 比路由（km_root、km_spec）在 k 520..544 是 0.96–1.06，576 起 0.70–0.85（到 2²⁰）；S 级范围里（k ≤ 512）S 级的根更快
  （1.02–1.51），所以从 576 起（`fp_short_root_min`）。
