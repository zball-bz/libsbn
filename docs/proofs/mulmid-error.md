# 中间积的误差界

定义见 `../design/mulmid.md` §2：a（an limb）、b（bn limb），bn ≤ an，B = 2⁶⁴，P = a·b，lo = bn − 1，len = an − bn + 1，T = ⌊P / B^lo⌋ mod B^len。各实现返回 r ≡ T + c (mod B^len)。下面给出每种实现的 c。

## 共同的引理

记 D_k = Σ_{i+j=k} a_i b_j（第 k 条对角线），P = Σ_k D_k B^k。D_k ≤ min(k+1, bn)·(B−1)²。

**引理 1（漏掉的低位）。** 对任意 s ≥ 1，L_s = Σ_{k<s} D_k B^k < bn·(B−1)·B^s。
证明：L_s ≤ bn (B−1)² Σ_{k<s} B^k = bn (B−1)² (B^s − 1)/(B − 1) < bn (B−1) B^s。∎

**引理 2（高位不进窗口）。** 只含 i + j ≥ an 的项是 B^an = B^(lo+len) 的倍数，除以 B^lo 后是 B^len 的倍数，对 T 没有影响。所以只要计算 i + j < an 的项，再对 B^len 取模，就不用管高位。

## 基例的带（`core::mulmid_basecase`）

取 g = min(2, lo) 条保护对角线，s = lo − g。算 V = Σ_{s ≤ i+j < an} a_i b_j B^(i+j−s) mod B^(len+g)，返回 r = ⌊V / B^g⌋（低 g 个 limb 只把进位传上去）。

实现：bn ≥ 3 时整个帧（保护和窗口，len + 2 个 limb）在寄存器里（`src/core/x86_64/mulmid_rows.S`），窗口超过 8 limb 时按 8 limb 分块，块间的两个溢出寄存器原样带进下一块（块值 < bn·B^9 + B² < B^10，不丢位），只有最高块的溢出丢掉（mod B^(len+g)）；所以算的正是 V。bn = 2 的 16 limb 以内是整个乘积取窗口。

- g = lo（bn ≤ 3）：s = 0，没有漏项，r = T，c = 0。
- g = 2：由引理 2，⌊P/B^lo⌋ ≡ ⌊(V' + x) / B²⌋ (mod B^len)，其中 V' 是 V 的真值（不取模），x = L_s / B^s。由引理 1，x < bn (B−1) < B²，所以 ⌊(V' + x)/B²⌋ − ⌊V'/B²⌋ ∈ {0, 1}。r = ⌊V'/B²⌋ mod B^len，所以 c ∈ {−1, 0}。

## u52（`core::mulmid_u52`）

v3 的带内核在 52 位数字上精确地算出对角线 [na − 1 − G, nb − 1] 的带和 V，G = 3（v3 用 4），na、nb 是短边、长边的数字数（na = ⌈64·bn/52⌉）。V 的第 0 个数字在乘积的第 52 (na − 1 − G) 位。

- 漏掉的低位：由引理 1 的同一论证（数字 y = 2⁵²，项数不超过 na），x < na·y，以 2^(52(na−1−G)) 为单位。
- 窗口底在 V 的第 s = 64 lo − 52 (na − 1 − G) 位。52 na < 64 bn + 52，所以 s > 64 (bn − 1) − 64 bn − 52 + 52 + 52 G = 52 G − 64 = 92；s 是 4 的倍数，所以 s ≥ 96。
- x 移到窗口单位后 < na·2⁵²·2⁻⁹⁶ = na·2⁻⁴⁴ < 1（na ≤ 2¹⁴），所以 c ∈ {−1, 0}。G = 2 只保证 s ≥ 44，界变成 na·2⁸，不够：3 是最少的保护数字。
- 带的上端是长边的最高数字所在的对角线 nb − 1，它之上的项都在 52·nb ≥ 64·an 位以上，由引理 2 不影响结果。
- V 转成 W = ⌈52 (rn + G + 2)/64⌉ 个字（rn = nb − na + 1）：窗口要用到第 s + 64 len 位，s + 64 len = 64 an − 52 (na − 1 − G) ≤ 52 (nb − na + 1 + G) < 64 W。

## 减环（PQ16、NTT48）

环长 L ≥ an + 1 limb，R = P mod (B^L − 1)，取 R 的第 [lo, an) 个 limb。

- 写 P = H·B^L + L₀，0 ≤ L₀ < B^L。总长度 an + bn ≤ L + bn − 1，所以 H < B^(bn−1) = B^lo。
- 若 H + L₀ < B^L − 1：R = H + L₀，⌊R / B^lo⌋ = ⌊L₀ / B^lo⌋ + ⌊((L₀ mod B^lo) + H)/B^lo⌋，后一项 ∈ {0, 1}。an ≤ L，所以 ⌊L₀/B^lo⌋ mod B^len = T。
- 否则 R = H + L₀ + 1 − B^L。减去的 B^L 除以 B^lo 后是 B^len 的倍数（L − lo ≥ len），同样得到后一项 ∈ {0, 1}。
- 所以 c ∈ {0, 1}。

## NTT48 中间积（转置截断变换，`ntt48_query_middle`）

v3 的 TMP（`SBN3_PRODUCT_TMP`）：短边 b 的 nat 个 trunk（T 位）正向截断变换，长边 a 倒序后过截断逆变换的转置，逐点乘的转置，再过截断正变换的转置，emit 出 trunk 窗口 [t0, t0 + nwt)，t0 = 8⌊(nat − 1)/8⌋。

- 变换长度 N ≥ nat + nwtp − 1（`plan_window`），窗口里每条对角线的系数 c_d = Σ a_i b_j（i + j = d，按 trunk）没有循环混叠，每个素数下精确；c_d < nat·2^(2T) 在 CRT 的范围里（`plan_T_ok`），所以 emit 出的是 V = Σ_{d ≥ t0} c_d·2^(T(d − t0)) mod 2^(T·nwt)，即 ⌊P/2^(T t0)⌋ 去掉更低对角线的进位。
- 漏掉的低位：Σ_{d < t0} c_d 2^(Td) < nat·2^T·2^(T t0)（同引理 1），所以 V = ⌊P/2^(T t0)⌋ − x mod 2^(T nwt)，0 ≤ x < 2^E，E = T + 1 + ⌈log₂ nat⌉（v3 的证书）。
- 窗口底在 V 的第 s = 64 (lo + lead) − T t0 位：查询在长边下面补 lead 个零 limb（乘 B^lead，窗口跟着上移），使 s ≥ E。所以 ⌊V/2^s⌋ 比 ⌊P/B^lo⌋ 最多少 1：c ∈ {−1, 0}。
- 窗口顶：证书覆盖到 T (8Zv − dlt) 位，查询在长边上面补 top 个零 limb 使它 ≥ 64 (lead + an)；更高的 trunk 只影响窗口之上的位（进位只往上走）。

## PQ16 折回的减环（`pq16_fold_run`，2026-10-25）

环长 c ≤ an limb（比 an + 1 短），d = an + 1 − c ≥ 1，M = B^c − 1，t = an + bn。条件：bn ≥ d + 2，c ≥ bn + d + 1，an < 2c，以及 PQ16 的包络准入 (环, bn) 这个切分（长操作数是 a mod M，整个环；`core::pq16_ring_rest`，`pq16-envelope.md` §8）。

算：lo = P mod B^d（mullo，精确）；H = H' + 1，H' 是 a、b 各最高 k = d + 2 个 limb 的整个乘积去掉低 k + 1 个 limb（剩 h = d + 1 个）；R = (a mod M)·b mod M ∈ [0, M)（PQ16 把全 1 规范成 0）；X' = (R − lo) mod B^d；V = R − B^(bn−2)·H − X' + B^c·X' mod B^an；返回 V 的第 [lo, an) 个 limb。

- **H。** 记 P 的最高 h 个 limb Y_top = ⌊P / B^(t−h)⌋。丢掉的部分 a 的低 an − k 个 limb 乘 b、a 的高 k 个 limb 乘 b 的低 bn − k 个 limb，两项都 < B^(t−k)，合起来以 B^(t−h) 为单位 < 2B^(h−k) = 2/B < 1。所以 Y_top ∈ {H', H' + 1}，H ∈ {Y_top, Y_top + 1}，δ = Y_top − H ∈ {−1, 0}。
- **环。** 写 X = P mod B^(an+1)，Y = ⌊P / B^(an+1)⌋（< B^(bn−1)），X = X_lo + B^c X_hi（X_lo < B^c，X_hi < B^d）。B^(an+1) = B^(c+d) ≡ B^d (mod M)，所以 R ≡ Z := X_lo + X_hi + B^d Y。Z < B^c + B^d + B^(d+bn−1) < 2M（c ≥ bn + d + 1），所以 R = Z − wM，w ∈ {0, 1}。PQ16 的环值分不出 w，下面也不需要。
- **Y 的分解。** Y = Y_top·B^(bn−1−h) + Y_low，Y_low < B^(bn−1−h)（bn ≥ h + 1），B^d Y = B^(bn−2) Y_top + B^d Y_low。
- **X'。** E := R − B^(bn−2) H = X_lo + X_hi + B^d Y_low + B^(bn−2) δ − wM。对 B^d 取模：X_lo ≡ lo（d ≤ c），B^d Y_low ≡ 0，B^(bn−2) δ ≡ 0（bn − 2 ≥ d），−wM ≡ w。所以 X' = (E − lo) mod B^d = (R − lo) mod B^d = (X_hi + w) mod B^d。
- **V。** V = E + M·X'。若 X_hi + w < B^d：V = X_lo + B^c X_hi + ε = X + ε，ε = B^d Y_low + B^(bn−2) δ ∈ [−B^(bn−2), B^(bn−2))。否则（X_hi = B^d − 1，w = 1，X' = 0）：V = E = X − B^(an+1) + B^d + ε ≡ X + B^d + ε (mod B^(an+1))。两种情况下 V ≡ X + ε'（mod B^an），|ε'| < 2B^(bn−2) < B^(bn−1)。
- **窗口。** T = ⌊X / B^lo⌋ mod B^len（P ≡ X mod B^(an+1)，len ≤ an + 1 − lo）。⌊(X + ε')/B^lo⌋ − ⌊X/B^lo⌋ ∈ {−1, 0, 1}，V 的 [lo, an) limb 就是 ⌊(X + ε')/B^lo⌋ mod B^len（V 按 mod B^an 的补码算）。所以 c ∈ {−1, 0, 1}。

门禁（`mulmid_gate`）：每 5 个有 (环, 余下) 上限的形状取一个（环 ≤ 24576 limb）加 16 位无符号 PFA M1 的 32768 limb 环，在折回能跑的第一、中间、最后一个 Newton 键上，以及最短（bn = d + 2）和最长的短边，带全 1 和接近全 1 的模式。

## 整个乘积

算出 P，取第 [lo, an) 个 limb，c = 0。
