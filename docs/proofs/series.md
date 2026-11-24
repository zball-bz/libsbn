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
- binary64 的舍入半径（facts.cpp `unit = 16ε`，ε = DBL_EPSILON = 2^−52，u = ε/2；2026-11-07 补）。用到的地方和论证：
  1. `product_log2_at`、`product_log2_edge`（以及常数的 `log2_constant`，它的值是前者的起点）：v = log₂c + Σ_i p_i·log₂ e_i，
     c ≥ 1、e_i ≥ 1 是整数，所以每一项 ≥ 0，部分和都不超过 v。每项的误差：`as_real(e)` 在 e < 2^53 时精确，否则两次转换加一次
     加法，相对 ≤ 2u + u²，log₂ 上 ≤ 2.01u/ln2 < 1.45ε，而这时 log₂ e ≥ 53，所以 ≤ 0.03ε·log₂ e；libm 的 log₂ ≤ 1 ulp ≤ ε·|log₂ e|
     （glibc 的上界是 0.55 ulp；log₂ 1 = 0 精确）；乘 p_i 再舍入 u。每项相对 ≤ τ = 1.53ε。逐项累加 n 项正数的舍入 ≤ (n − 1)u·v。
     n = 1 + nc + nf（常数的余因子、素数幂，再加线性因子），所以 |误差| ≤ (1.53 + (nc + nf)/2)·ε·v，nc + nf ≤ 28 时 ≤ 16ε·v ≤
     unit·(|v| + 1)。结构上 nc ≤ 16、nf ≤ 16（term.hpp `max_constant_primes`、`max_factors`），nc + nf 可到 32：两个函数的半径
     取 `product_unit(x)` = max(unit, (2 + (nc + nf)/2)·ε)（2026-11-07 补；28 项以内仍是 unit，目录里的乘积 nc + nf ≤ 6）。
  2. `log2_linear_sum` 的直接连乘：注释给了推导（n ≤ 25 项，相对 n·2^−50，log₂ 后 1.5n·2^−50），`point(ex + log₂ m)`：ex ≥ 0、
     log₂ m ≥ 0，log₂ 的 1 ulp 和一次加法合计 ≤ 1.5ε·v ≤ unit·(v + 1)。
  3. Stirling 部分：四项 h·ln z、(z + h − ½)·log1p(h/z)、−h、−h/(12z(z + h)) 各由至多四次舍入和一次 libm 得到（相对 ≤ 3ε），h 本身
     在 h > 2^53 时舍入 u（对 g 的影响 ≤ u·h·ln(z + h)，不超过前两项之和），四项累加 3u·mass：合计 ≤ 5.5ε·mass < unit·mass。
     z = as_real/α 的舍入 ≤ 3u·z < 4ε·z，|∂g/∂z| ≤ r + h/z²（z ≥ 8），这就是 `(r + h/z²)·4εz` 一项。之后除以 ln 2、加 scale 的舍入
     由 (1 + unit) 和 unit·(|scale| + 1) + unit·|value| 覆盖。
  4. 区间的和、积（`operator+`、`scaled`）：每次运算 u·|结果|，外扩 ε·(|lo| + |hi|) 覆盖。
  `series_facts_gate` 检查区间和包含直接求和的值，尾界不低于真尾（lgamma、mpmath）。

### limited

- 规则只有一处（`series_kept_words`，facts.hpp 有论证）：w = ⌈(bits + log₂ tail(a) + log₂(16·blocks))/64⌉ + 1，tail(a) = Σ_{k≥a} |term_k| 的上界。
- 截断（`series_truncate`）丢掉低位，最高 limb 非零，所以相对误差 < 2^−64(w−1)。合并的两个乘积先对齐到较大者顶部以下 w+2 个字的窗口（`series/chain.cpp` series_chain 的 B.window）。被截的每个量（尾的 N、D，块的两个乘积）在和里的权重不超过 tail(a)，所以每处截断对和的影响 ≤ tail(a)·2^−64(w−1) ≤ 2^−bits/(16·blocks)。
- 每块 4 处，合计 ≤ 2^−bits/(4·blocks)；所有块合计 ≤ 2^−bits/4。合并里 (1+δ) 因子的积 < 2，所以链的误差 < 2^−bits/2。以 bits + 1 调用时 < 2^−(bits+2)，加上尾，得 |N/D − S| < 2^−bits。
- 逐步的论证（2026-11-07 补）。块 i = [c_i, c_{i+1})，m 块，c_m = end；块的精确结点 (T_i, D_i, U_i)；权重 ω_i = Π_{begin≤j<c_i} R(j)/Q(j)
  （binary：一个常数 2^(shift − stride(end−1))，下面的 U_i/D_i 换成 2^(stride·len)/D_i，论证相同），于是 ω_i·U_i/D_i = ω_{i+1}。
  链在块 i 的值 r_i = n_i/d_i 逼近 V_i = Σ_{k∈[c_i,end)} term_k / ω_i；记 E_i = ω_i(r_i − V_i)（和的单位），τ_i = 规则用的
  `series_abs_tail_log2(c_i)` 上界，它 ≥ Σ_{k∈[c_i,end)} |term_k|，w_i = `words(i)`。
  1. 截断点（chain.cpp 逐行对照）：最后一块的 n、d 各截到 w（2 处）；之后每次合并：p0 = T_i·d（binary 乘 2^(stride·len)）先
     `compact` 到 w+3 个 limb、再和 p1 = U_i·n（hyper：n 本身）一起 `window` 到较大者顶位以下 64(w+2) 位；`assign` 把
     D_i·d 截到 w；和 n = p0 + p1 截到 w。`compact` 丢的 limb 都在窗口切点之下（切点 ≥ p0 的顶 − 64(w+2) > 64(len−w−3)），被
     窗口一并丢掉，不另计。所以每块恰好 4 处：N、D 的截断（相对 η_N, η_D ∈ [0, 2^−64(w−1))），两个窗口（绝对误差各
     < 2^cut ≤ 2^(1−64(w+2))·max(|p0|, |p1|)）。hyper 的 `assign(n, s, w+6)` 不丢位（两个窗口后的和至多 w+4 个 limb）。
  2. 一次合并：r_i = [T_i/D_i + (U_i/D_i)·r_{i+1} − (ε0 + ε1)/(D_i d)]·φ_i，φ_i = (1 − η_N)/(1 − η_D)。乘 ω_i，减去精确的
     ω_iV_i = ω_iT_i/D_i + ω_{i+1}V_{i+1}：E_i = (φ_i − 1)·ω_iV_i + φ_i·(E_{i+1} − e_win)。其中 |ω_iV_i| ≤ τ_i；
     |ω_i·p0/(D_i d)| = |ω_iT_i/D_i| ≤ τ_i，|ω_i·p1/(D_i d)| = |ω_{i+1}r_{i+1}| ≤ τ_i + |E_{i+1}|，所以
     |e_win| ≤ 2^(2−64(w+2))·(τ_i + |E_{i+1}|)。合起来
     |E_i| ≤ (1 + θ_i)|E_{i+1}| + (2/(1 − 2^−64) + 2^(2−64(w+2)))·τ_i·2^−64(w−1) ≤ (1 + θ_i)|E_{i+1}| + 4·τ_i·2^−64(w−1)，
     1 + θ_i = φ_i(1 + 2^(2−64(w+2))) ≤ (1 + 2^−63)，因为 w ≥ 2（规则在 need ≤ 0 时取 2，否则 ⌈need/64⌉ + 1 ≥ 2）。最后一块
     |E_{m−1}| ≤ |φ − 1|·τ_{m−1} < 4·τ_{m−1}·2^−64(w−1)。
  3. 规则 w = ⌈need/64⌉ + 1，need ≥ bits + log₂τ_i + log₂(16m)：64(w − 1) ≥ need，所以每块新增 < 4·2^−bits/(16m) = 2^−bits/(4m)。
     展开：|E_0| < Σ_i (1 + 2^−63)^i · 2^−bits/(4m) ≤ (1 + 2^−63)^m · 2^−bits/4，(1 + 2^−63)^m < 2 对 m < 2^62 都成立（不需要
     `series_max_blocks` = 2048 这个上限），所以 |E_0| < 2^−bits/2。
  4. **w 取 min(规则, T 的精确房间 R_t) 时**（`words()`，"truncation past it does nothing"）：R_t = `series_exact_room(t, c_i, end)`
     = ⌊series_bits(t)/64⌋ + 4，series_bits(t) 界的是绝对和 A = Σ_k |P(k)|·Π|R|·Π|Q|（`bits_of`：每项的位长上界加 ⌈log₂ len⌉）。
     对表示值（尾数·2^e2，e2 ≥ 0：结点是整数，截断、窗口、scale 只增加 e2）归纳：截断朝零，|d| ≤ |D|、|n| ≤ A(尾)，于是
     |p0| ≤ A_块·|D_尾|、|p1| ≤ |U_块|·A(尾)，和 ≤ A(c_i, end) < 2^(64R_t)。所以 R_t 生效时 N 一侧的窗口（切点 < 0）和截断（尾数
     ≤ R_t 个 limb）都不丢位。D 一侧只在 D 的房间 R_d ≤ R_t 时同样不丢位。
     D 一侧按它自己的房间封顶：`words_d` = min(规则, R_d)（2026-11-07 补；原来也用 R_t，R_t < 规则 且 R_d > R_t 时 D 少留字，误差界证不出来，探针在 acoth(26)、acoth(2³¹+1)、acoth(2⁴⁰+1)、Chudnovsky、目录级数的 100..4000 位上没遇到这种块）。单块的 `series_small` 同样分 `chain_words`（N）与 `chain_words_d`（D）。截到 R_d 不丢位（D 的尾数 ≤ R_d 个 limb，同上归纳），其余情形 D 留规则的字数，第 3 步的界成立。
  `series_limited_gate` 在整数上精确检查 |N·D′ − T·D|·2^bits ≤ |D·D′|（1..8 块，300..20000 位）；探针里最坏的链误差是 2^−5.3 个界。

## harmonic

`harmonic_execute`（`series/harmonic.hpp`）：n、项数 N，根 [1, N) 的 B = 1 + T/D²、A = E/D³（开 lcm 时 A = E/(M D²)），各在相对 2^−bits 内。

- **精确结点。** (U, D, T, C, E) 的定义、叶子 (n², k, n², 1, n²) 和合并式写在 harmonic.hpp 文件头；gamma.md §2.2 推导了 E 那一行（左右两部分的项分别给出 E_L/D_L³ 和 (U_L/D_L²)[(C_L/D_L)(T_R/D_R²) + E_R/D_R³]，两边乘 D³），"其余同理"；C、E 是整数因为 H(a,k) 的分母整除 D。设计时用 90 棵随机切点的树和直接求和的有理数核对过（`recursion.txt`，不在门禁里）。乘积走 PQ16 时继承它的经验保证。
- **块链**（gamma.md 3.4、4.3，`harmonic_chain.inc`（harmonic.cpp 的部分）`merge_chain`）：项全为正，块的尾作右操作数，只留 D、T、E，各截到它在 B 中的份额所需的 limb（`keep`）；项为正，所以截断误差相对于份额，不会被抵消放大。
- 块链的计数（2026-11-07 补；gamma.md 3.3 的"c·m·ε"）。份额：结点 [a, b) 的 T/D² = Σ_{k∈[a,b)} t_k/t_{a−1}，E/D³ =
  Σ_k (t_k/t_{a−1})·H(a, k)，H(a, k) = Σ_{a≤j≤k} 1/j，C/D = H(a, b−1)；所以乘 ω_a = t_{a−1} 后，T 一侧是 B 在 [a, N) 的份额 β_a，
  E 一侧 ≤ H_N·β_a。`share_log2(n, a)` 是 β_a/B 的上界（a ≤ n + 1 时取 0；之后 t_a/(1 − n²/a²) 除以 B ≥ t_n）。
  1. 每处截断都朝零、所有量为正，所以每处是一个相对误差 ∈ [0, ·)：块的 D、T、C、E、尾的 D、T、E、U 切到 w+2 个 limb
     （< 2^−64(w+1)），乘积保留 w+2 或 w+3 个 limb（< 2^−64(w+1)），窗口（相对和 < 4·2^−64(w+2)），结果切到 w（η = 2^−64(w−1)）。
  2. 跟踪比值而不是 D、T：合并 β = T_b/D_b² + (U_b/D_b²)·T_t/D_t²，计算时 T 里的 D_t² 和 D² 里的 D_t 是同一个截过的 D_t，所以尾的
     误差只以"尾的比值 T_t/D_t²"进入，权重 ≤ 1。每次合并在 β 上新增：T 的 w 截断 η，D 的 w 截断在 D² 里 2η，其余十来处 2^−64(w+1)
     量级：< 3η(1 + 2^−120)。E 一侧（S = D_t²、CD、Y、Z、X、x、U 的乘积、窗口、w 截断，D³ 的 3η）新增 < 4η(1 + 2^−120)，乘
     H_N·β 的份额；β 的误差经过各块的 C_b/D_b·β_t 进入 A，权重 ≤ H_N。
  3. keep(a) = ⌈(bits + share_log2(n, a) + 3 + log₂512)/64⌉ + 2，所以 η·β_a ≤ B·2^(−bits−12−64)：+2 里一个 limb 是 w limb 截断的
     相对误差本来就是 2^−64(w−1)，另一个留下 64 位。于是 B 的相对误差 < Σ_块 3η·β_a/B ≤ 512·3·2^(−bits−76) < 2^(−bits−64)
     （块数 ≤ `harmonic_max_blocks` = 512，"3 + log₂512" 正好是 8 个单位乘 512 块，这一层已经够，再加 64 位）。A 的：
     < 512·7·H_N·B·2^(−bits−76)/A，A = Σ_{k≥1} t_k H_k ≥ B − 1 ≥ B/2（B ≥ 2），H_N ≤ ln N + 1 < 2^5.5（N < 2^62），合计
     < 2^(−bits−57)。c 因此是：B 每块 3，A 每块 7·H_N/(A/B) ≤ 14·H_N。块间的树（gamma.md 14，`harmonic_tree`）做的是同样的
     m − 1 次合并、同样的 keep，计数按合并而不是顺序，界不变。
  `series_gamma_gate` 拿块链和精确树比，检查到这个相对界。

## constant

`constant_execute`（`series/constant.hpp`）：|z − c| < 2^leps。由三部分组成：每个级数由 #chain（或 #harmonic）给到指定的位数，终端把级数值合成常数，常数的公式本身是恒等式。

### terminal

- ratio（`constant.cpp` constant_query/constant_execute）：value = Σ c_i S_i/divisor + offset，L = ⌈log₂ n⌉。分量 i 的级数到 bits_i = −leps + 1 + L + log₂(|c_i|/divisor)，它的除法 fp::div 到 2^(leps−1−L)。于是每个分量 < 2^(leps−L)，n ≤ 2^L 个合计 < 2^leps。乘 c_i、乘 divisor、加 2 的指数都是精确的；求和与 offset 在 leps − 256 上做（所有操作数在格点之上，不丢 limb，精确）。
- root_ratio（π = C√R/S）：y = rsqrt(R)，q = D/N，r = q·y，z = C·R·r，最后的 mul_1 精确。四个误差源按各自对值的一阶权重（v/S、v√R、C√R、C·R）各分 2^(leps−2)；rsqrt 和 q 还要再细，比 r 的格点低 128 位。
- 二阶项（2026-11-07 补）。S_N = N/D = S + e_s（|e_s| ≤ 2^−bits），q = 1/S_N + e_q，y = 1/√R + e_y，r = q·y + e_r，v = C√R/S。
  展开（精确）：z − v = C·R·[−e_s/(S·S_N·√R) + e_y/S_N + e_q/√R + e_q·e_y + e_r]，即
  (v/S)(S/S_N)·e_s + (v√R)(S/S_N)·e_y + C√R·e_q + C·R·e_q·e_y + C·R·e_r。
  1. 一阶的四项按预算各 ≤ 2^(leps−2)，前两项多一个因子 S/S_N ≤ 1/(1 − 2^−bits/S)。π 的 bits = −leps + 2 + 2·log₂v − (lc + lr) ≥
     −leps − 20.05（lc = log₂ 426880 = 18.70，lr = ½log₂ 10005 = 6.64，log2_value = 1.6517 ≥ log₂π），S = C√R/π ≈ 2^23.70，leps ≤ 0：
     2^−bits/S ≤ 2^−3.65，S/S_N ≤ 1.087（leps ≤ −64 时 ≤ 1 + 2^−40）。
  2. 实际上 rsqrt 和 q 的份额几乎没用：op_leps[0] = op_leps[1] = op_leps[2] − 128（min 取到的是它，lc + 2lr = 31.99 → 32），所以
     v√R·e_y ≤ 2^(8.30 + leps − 162) < 2^(leps−150)，C√R·e_q ≤ 2^(25.35 + leps − 162) < 2^(leps−136)。
  3. e_q·e_y：C·R·2^(op0 + op1) = 2^(31.99 + 2(leps − 162)) ≤ 2^(leps−2)·2^(leps − 290) —— 可以忽略。
  合计 < 2^(leps−2)·(1.087 + 1 + 2^−130) < 0.53·2^leps < 2^leps。四舍五入的 log₂ 都有余量：⌈lc + 2lr⌉ = 32 比 31.992 多 0.008，
  log2_value 比 log₂π 多 0.0002。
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
  - A、B 的相对误差 1/16 用的是 #harmonic 的保证。

## digits

- leps = −⌈d·log₂10⌉ − 66。z 在格点 2^(64g) 上，真值在 (Z − E, Z + E)·2^(64g) 内，E = 2^t，t = leps − 64g（`constant.cpp` enclosure_cut）。lo = Z − E，j 是使 [lo, lo + 2E) 落进一个 2^j 对齐格子的最小值；按 ENCLOSED 格式化 X = (lo >> j)·2^(64g+j)，真值 v ∈ [X, X + 2^(64g+j))。
- ENCLOSED 只返回区间内所有 v 共有的位（`docs/design/radix.md` §3.6，`plan/radix_format.hpp`；exact-integer.md#radix），所以返回的每一位都是常数的真值位。2026-11-07 起 ENCLOSED 与 EXACT 一样先认证最右组，算出的就是 X 的精确数字，多组的接缝归纳有了起点（exact-integer.md#radix 的 enclosed）。j = t + 1 时 2^(leps+1)·10^(d+8) ≤ 2^−65·10^8 < 1/4，在 ENCLOSED 的位数上限之内。
- 返回几位（2026-11-07 补）。记 r = 返回的小数位数，Δ = j − (t + 1)（`enclosure_cut`：lo 在 t+1 位处已是 0 时 Δ = 0，否则 Δ = 1 +
  lo 从 t+1 位起连续 1 的个数）。
  1. 格式的上限：ENCLOSED 的 D = min(d, ⌊(fb − 2)·log₁₀2⌋ − 8)（`plan/radix.cpp` parts_of），fb = −(64g + j) =
     ⌈d·log₂10⌉ + 65 − Δ，所以 D = d 当且仅当 ⌊(63 − Δ)·log₁₀2⌋ ≥ 8（⌈d·log₂10⌉·log₁₀2 ≥ d），即 Δ ≤ 36。Δ > 36 要求 lo 在 t+1..t+36
     位全是 1：真值 v 离 2^(leps+37) 的某个倍数不到 2^(leps+1)（一个二进制格点，不是十进制边界；概率约 2^−35）。
  2. D = d 时（`radix_enclosed_digits`）：d 位之后 8 位 γ ∈ [1, 10^8 − 1 − h]（h = 2，或 d 恰是 64 的倍数时 3）就返回 d 位；
     γ = 0 或 γ > 10^8 − 1 − h 时去掉末尾的一串 0（或 9）再去一位。γ 是 X 的数字，X ≤ v < X + 2^(64g+j)，2^(64g+j)·10^(d+8) < 1/4，
     所以这只在 v 离 10^−d 的某个倍数不到 (h + 1)·10^−(d+8) + 10^−(d+8)/4 < 4·10^−(d+8) 时发生（γ = 0 一支在认证以后其实走不到
     前驱，代码仍按保守处理，只会少给）。
  所以保证是：返回的每一位都是常数的位（截断）；位数恰为 digits，除非值离某个 10^−digits 的倍数不到 4·10^−(digits+8)，或离
  2^(leps+37) 的某个倍数不到 2^(leps+1)（leps = −⌈digits·log₂10⌉ − 66），这时少给，可以多要几位再截。头文件（constant.hpp）
  原话"within 2^-66 of a digit boundary"不对：失败带是十进制的 4·10^−8 个末位单位，另有上面的二进制情形。

谁检查实现：`series_facts_gate`（界对精确结点和 lgamma/mpmath）、`series_engine_gate`（精确结点逐位，含分叉、路线、约分）、`series_limited_gate`（链的界，精确整数比较）、`series_constant_gate`（y-cruncher 校验位、独立公式、表）、`series_gamma_gate`（校验位、mpmath 8448 位、块链对精确树、强制 n）、`series_logn_gate`（恒等式、mpmath、主副公式）、`prepared_gate`（常数计划）、`limits_gate`（301–309、321–324），以及下层的 `mul_gate`、`pq16_gate`、`ntt48_gate`、`fp_large_gate`、`fp_div_large_gate`、`fp_rsqrt_large_gate`、`radix_format_gate`。
