# 二进制分裂与常数的正确性

入口：`series_query`/`series_execute`（`src/series/plan.hpp`：|N/D − S| ≤ 2^−bits）、`harmonic_query`/`harmonic_execute`（`series/harmonic.hpp`：A、B 各在相对 2^−bits 内）、`constant_query`/`constant_execute`（`series/constant.hpp`：|z − c| < 2^leps）、`constant_digits_query`/`constant_digits`（返回的小数位都是真值的位）。设计：`docs/design/bsplit.md` 3.1–3.7、9.3，`gamma.md` 1–6，`logn.md` 4、11。
本层借用的保证：乘积（`sbn4::mul` 的规则：基例、u52、NTT48 见 `exact-integer.md`；PQ16 是最坏情况经验正确，`pq16-envelope.md`），fp 的 div、rsqrt、mul（`fp-large.md` 1、3、4 节，S 级 `fp-div.md` 等），`core::fp::add`（`fp-addsub.md`），format 的 ENCLOSED（`docs/design/radix.md` §3.6，exact-integer.md#radix 的 enclosed）。

## chain

`series_execute`（`series/plan.hpp`）：|N/D − S| ≤ 2^−bits，S 是级数的和。三步：精确树（#exact）、项数（#terms）、限精度的链（#limited）。

### exact

- 项（`series/term.hpp`）：term_k = P(k)/Q(k)·Π_{begin≤j<k} R(j)/Q(j)；binary 为 P(k)/Q(k)·2^(shift − stride·k)。
- 不变量：结点 [a,b) 的 D = Π Q(k)，U = Π R(k)，T = Σ_k P(k)·Π_{a≤j<k} R(j)·Π_{k<j<b} Q(j)，于是 T/D = Σ_{k∈[a,b)} P(k)/Q(k)·Π_{a≤j<k} R(j)/Q(j)。叶子 (P, Q, R)(k) 满足它；合并 T = T_L D_R + U_L T_R、D = D_L D_R、U = U_L U_R 代入即保持（`series/merge.hpp` `merge_program_of`，bsplit.md 3.3）。hyper 是 R ≡ 1、U = 1 的特例；binary 的不变量是 T/D = Σ P(k)/Q(k)·2^(stride(b−1−k))，合并 T = T_L D_R 2^(stride(b−m)) + D_L T_R 保持它。根 [begin, end) 的 T/D 就是前 end 项之和（binary 再乘 2^(shift − stride(end−1))）。
- 同一组整数等式的其他求值方式也是精确的：叶批（`series/leaf/exact.cpp`）是一项右孩子的合并链；差分叶子在 W limb 补码下每次加法模 2^(64W) 精确，只要求值本身放得下 W（`leaf/diff.hpp`）；分叉和串行子树只改变求值顺序；存谱和点积路线的异号项用 a′ = B^m − 1 − a 再线性修正（`series/engine.hpp` merge_route）。
- 约分（`series/cancel/cancel.hpp`）：g 整除 U_L 和 D_R 时 U = (U_L/g)U_R、D = D_L(D_R/g)、T = T_L(D_R/g) + (U_L/g)T_R，三个输出各除以 g，所有比值不变。素数指数只会少计（截顶、饱和），所以记下的 g 总整除真值。
- 因此精确树的正确性归结为乘积精确。乘积走 PQ16 时，这一步继承 PQ16 的经验保证。

### terms

- `series_query`：end = series_terms(F, bits + 1)，尾 Σ_{k≥end} |term_k| < 2^−(bits+1)（`series/plan.cpp` chain_bits：一半误差给尾，一半给链）。
- `series_tail_bits(n)`（`series/facts.cpp`）：k ≥ n 时 |P(k)/Q(k)| ≤ M·(k/n)^(degP−degQ) ≤ M·e^((degP−degQ)(k−n)/n)（线性因子取端点的上下界 `product_log2_edge`，a(k) 取 Σ|a_i| n^i）；权重比 |R(k)/Q(k)| ≤ R̄(n)/Q̲(n)，因为收敛性已由结构判定 deg R ≤ deg Q（`series_analyze`：deg R < deg Q，或等次且极限 < 1；否则拒绝，limit 304）。于是尾 ≤ 2^−attenuation(n)·M/(1 − ρ)，ρ 含 e^((degP−degQ)/n) 这一项。
- `series_attenuation`：Σ log₂(αk+β) 的区间（`log2_linear_sum`）。z < 8.5 或短区间时直接连乘，误差 1.5n·2^−50（注释里有推导）；其余用 lnΓ(z+h) − lnΓ(z) 的 Stirling 展开，余项 |E| ≤ 1/(360z³) + 1/(360(z+h)³)。下界用于证书，上界用于容量，从不取中点（facts.hpp）。
- 有限和（`term.end`，γ 的修正项 C）用 `series_range_log2` 的分段界；先增后减的项（γ 的 B）在几何界的起点之前也用分段界（`abs_tail_of`）。
- `series_terms` 返回的 n 都直接经过 tail_bits(n) ≥ bits 的检验（`least_passing`："Any n returned satisfies f"）；单调性只影响 n 是不是最少，不影响界。
- 经验成分：binary64 的舍入半径（facts.cpp `unit = 16·DBL_EPSILON`，"a short chain of binary64 operations"）是逐处估计的，没有逐运算的分析。`series_facts_gate` 检查区间和包含直接求和的值，尾界不低于真尾（lgamma、mpmath）。

### limited

- 规则只有一处（`series_kept_words`，facts.hpp 有论证）：w = ⌈(bits + log₂ tail(a) + log₂(16·blocks))/64⌉ + 1，tail(a) = Σ_{k≥a} |term_k| 的上界。
- 截断（`series_truncate`）丢掉低位，最高 limb 非零，所以相对误差 < 2^−64(w−1)。合并的两个乘积先对齐到较大者顶部以下 w+2 个字的窗口（`series/chain.cpp` series_chain 的 B.window）。被截的每个量（尾的 N、D，块的两个乘积）在和里的权重不超过 tail(a)，所以每处截断对和的影响 ≤ tail(a)·2^−64(w−1) ≤ 2^−bits/(16·blocks)。
- 每块 4 处，合计 ≤ 2^−bits/(4·blocks)；所有块合计 ≤ 2^−bits/4。合并里 (1+δ) 因子的积 < 2，所以链的误差 < 2^−bits/2。以 bits + 1 调用时 < 2^−(bits+2)，加上尾，得 |N/D − S| < 2^−bits。
- 未找到论证："(1+δ) 因子的积 < 2"只有一句话，没有写出块数（≤ 2048）和 δ 的条件；"每块 4 处"的计数和 chain.cpp 的截断点要对应着核对。`series_limited_gate` 在整数上精确检查 |N·D′ − T·D|·2^bits ≤ |D·D′|（1..8 块，300..20000 位）。

## harmonic

`harmonic_execute`（`series/harmonic.hpp`）：n、项数 N，根 [1, N) 的 B = 1 + T/D²、A = E/D³（开 lcm 时 A = E/(M D²)），各在相对 2^−bits 内。

- **精确结点。** (U, D, T, C, E) 的定义、叶子 (n², k, n², 1, n²) 和合并式写在 harmonic.hpp 文件头；gamma.md §2.2 推导了 E 那一行（左右两部分的项分别给出 E_L/D_L³ 和 (U_L/D_L²)[(C_L/D_L)(T_R/D_R²) + E_R/D_R³]，两边乘 D³），"其余同理"；C、E 是整数因为 H(a,k) 的分母整除 D。设计时用 90 棵随机切点的树和直接求和的有理数核对过（`recursion.txt`，不在门禁里）。乘积走 PQ16 时继承它的经验保证。
- **块链**（gamma.md 3.4、4.3，`harmonic.cpp` `merge_chain`）：项全为正，块的尾作右操作数，只留 D、T、E，各截到它在 B 中的份额所需的 limb（`keep`）；项为正，所以截断误差相对于份额，不会被抵消放大。
- 未找到论证：调和块链"相对 2^−(P+10)"所需的计数（keep 的余量 3 + log₂ 512：每块截断几处乘以块数，以及 E 的截断用 B 的份额 share_log2，差一个约 H_N/(A/B) 的因子）只出现在 harmonic.cpp merge_chain 的注释和 gamma.md 3.3 的"c·m·ε"里，c 没有给出。另外 keep 多留的 2 个 limb 是很大的余量。`series_gamma_gate` 拿块链和精确树比，检查到这个相对界。

## constant

`constant_execute`（`series/constant.hpp`）：|z − c| < 2^leps。由三部分组成：每个级数由 #chain（或 #harmonic）给到指定的位数，终端把级数值合成常数，常数的公式本身是恒等式。

### terminal

- ratio（`constant.cpp` constant_query/constant_execute）：value = Σ c_i S_i/divisor + offset，L = ⌈log₂ n⌉。分量 i 的级数到 bits_i = −leps + 1 + L + log₂(|c_i|/divisor)，它的除法 fp::div 到 2^(leps−1−L)。于是每个分量 < 2^(leps−L)，n ≤ 2^L 个合计 < 2^leps。乘 c_i、乘 divisor、加 2 的指数都是精确的；求和与 offset 在 leps − 256 上做（所有操作数在格点之上，不丢 limb，精确）。
- root_ratio（π = C√R/S）：y = rsqrt(R)，q = D/N，r = q·y，z = C·R·r，最后的 mul_1 精确。四个误差源按各自对值的一阶权重（v/S、v√R、C√R、C·R）各分 2^(leps−2)；rsqrt 和 q 还要再细，比 r 的格点低 128 位。未找到论证：二阶项（1/S_N − 1/S 里的 S/S_N 因子，e_q·e_y）注释没写。它们比剩下的余量（rsqrt 和 q 的两份几乎没用）小得多，但没有写下来。
- table（9.3）：g = ⌊(leps−1)/64⌋，截断 < 2^(64g) ≤ 2^(leps−1)；表本身的误差 < 2^−8192 ≤ 2^(leps−1)（leps ≥ 1 − 8192）。合计 < 2^leps。表由 `tools/series/gen_constant_tables.py` 生成：用另一组公式、Python 整数、128 个保护位，每次截断都计入；保护位离边界不比误差界远时，脚本失败而不取 floor。

### formulas

- 公式恒等式（`series/catalog.hpp`）：Chudnovsky、Σ1/k!、Machin、acoth、Amdeberhan–Zeilberger、Zuniga 的 log 2（2024-ii）和 ζ(3)（2023-vi）、Pilehrood 的 Catalan 都是文献公式，仓库里没有推导，只有"checked against mpmath to 50 digits"。`series_constant_gate` 用 y-cruncher 的校验位和独立公式（pi_machin、log2_machin、zeta3_az）核对。
- log n（`series/logn.hpp`）：Π(u_i/v_i)^{a_i} = n^d 由精确有理消元构造（logn.cpp exact coefficients），于是 d·log n = Σ a_i log(u_i/v_i)。运行时不复核；`series_logn_gate` 在两个接近 2^61 的素数下检查这个恒等式。`zuniga_log(u, v)`（2026-11-07 补）：一般恒等式是 J. Zuniga, *Fast Ramanujan-type Series for Logarithms. Part I*
  (arXiv:2506.08245, 2025) 的式 (45)：log p = −(1/12) Σ_{n≥0} (p−1)^{6n+1} / (108ⁿ p^{2n+2} (p+1)^{2n+1}) · P(n,p) / ((6n+1)(6n+5)) ·
  [1, 1/2; 1/6, 5/6]_n，P(n,p) = 2(p²−14p+1)(p²+4p+1)·n + p⁴−14p³−94p²−14p+1，对 |p−7| < 4√3 成立；论文用 Beta 积分加超几何
  闭式证明（从 Hakimoglu 已证的式 2.9 代换 v = iu、p = (u+√(1+u²))² 得到），并说也有 WZ 对。取 p = u/v、n = k − 1：
  R(k)/Q(k) = ρ·k(k−½)/((k−1/6)(k−5/6))，ρ = (u−v)⁶/(108u²v²(u+v)²)，于是 Π_{j<k} R/Q = ρ^{k−1}[1,1/2;1/6,5/6]_{k−1}；
  A = −2(u+v)(u⁴−10u³v−54u²v²−10uv³+v⁴)、B = (u+v)(u⁴−6u³v−14u²v²−6uv³+v⁴)，A·k + B = −(u+v)v⁴·P(k−1, u/v)（逐项展开核对），
  常数正好给出 S = 2 log(u/v)/(u − v)。成立范围 |p−7| < 4√3 就是收敛范围 ρ < 1；`series_analyze` 在 lim |R/Q| = ρ ≥ 1 时拒绝
  （`series_limit_divergent`），所以凡是接受的实例都在范围内。A、B 当初是从 y-cruncher 的 10 个实例拟合的（`bench/runs/2026-11-04_logn2/README.md`），
  与式 (45) 相同。门禁：`series_logn_gate` 的恒等式模两素数、对 mpmath。

### gamma

- γ（gamma.md 1、6；`constant.cpp` gamma 的预算注释，以 2^leps 为单位）：
  - Brent–Johansson 定理 1，N = harmonic_terms(n)：条件按安全方向取界（H_N ≤ ln N + 1，log₂ N! 取下界，再留 1 位），n 取到 24e^−8n ≤ 2^(leps−3)：1/8。
  - 去掉 [M, N) 的项：A_N/B_N − A_M/B_M = Σ_{k∈[M,N)} t_k(H_k − A_M/B_M)/B_N，|·| ≤ H_N·t_M/((1 − n²/M²)·t_n)（harmonic.cpp `harmonic_terms(n, bits)`、`share_log2`）：1/32。
  - A、B 各相对 2^−(P+10)：1/16。商 q、Y、Z：1/64 + 1/512。C/B²：3/128。ln n：1/32。两次求和：1/16 + 1/2。合计 0.854 < 1。
  - A、B 的相对误差 1/16 用的是 #harmonic 的保证（其中的缺口见那里）。

## digits

- leps = −⌈d·log₂10⌉ − 66。z 在格点 2^(64g) 上，真值在 (Z − E, Z + E)·2^(64g) 内，E = 2^t，t = leps − 64g（`constant.cpp` enclosure_cut）。lo = Z − E，j 是使 [lo, lo + 2E) 落进一个 2^j 对齐格子的最小值；按 ENCLOSED 格式化 X = (lo >> j)·2^(64g+j)，真值 v ∈ [X, X + 2^(64g+j))。
- ENCLOSED 只返回区间内所有 v 共有的位（`docs/design/radix.md` §3.6，`plan/radix_format.hpp`；exact-integer.md#radix），所以返回的每一位都是常数的真值位。这一步继承 ENCLOSED 的保证：exact-integer.md#radix 指出两组及以上叶组的 ENCLOSED 缺论证，位数大时 constant_digits 走的正是这种情形，所以"每一位都是真值位"在那里同样未论证完。j = t + 1 时 2^(leps+1)·10^(d+8) ≤ 2^−65·10^8 < 1/4，在 ENCLOSED 的位数上限之内。
- 未找到论证：头文件说返回"至少 digits 位，除非值离某个数字边界在 2^−66 之内"。可是 j 远大于 t + 1 时（lo 从 t+1 位起是一长串 1，即值靠近某个二进制格点，那不一定是十进制边界）上限会减少返回位数；保护组的失败区间约为 (h+1)·10^−(d+8)，也和"2^−66"对不上。这一条只影响返回几位，不影响返回的位对不对。

谁检查实现：`series_facts_gate`（界对精确结点和 lgamma/mpmath）、`series_engine_gate`（精确结点逐位，含分叉、路线、约分）、`series_limited_gate`（链的界，精确整数比较）、`series_constant_gate`（y-cruncher 校验位、独立公式、表）、`series_gamma_gate`（校验位、mpmath 8448 位、块链对精确树、强制 n）、`series_logn_gate`（恒等式、mpmath、主副公式）、`prepared_gate`（常数计划）、`limits_gate`（301–309、321–324），以及下层的 `mul_gate`、`pq16_gate`、`ntt48_gate`、`fp_large_gate`、`fp_div_large_gate`、`fp_rsqrt_large_gate`、`radix_format_gate`。
