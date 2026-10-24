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

## 整个乘积

算出 P，取第 [lo, an) 个 limb，c = 0。
