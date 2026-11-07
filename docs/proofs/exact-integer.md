# 精确整数内核的正确性

契约 03 要求每个内核要么可证明正确，要么最坏情况经验正确。本文件是"可证明正确"的整数内核引用的证明。

组合入口（div、sqrt、gcd、radix、sieve；2026-11-07 加入）的各节论证它们自己的步骤；它们调用的乘积可以走 PQ16（最坏情况经验
正确），所以除筛法外这些入口在 spec 里是 `worst_case_empirical`（`uses` 指向 mul_pq16、mul_ntt48）。仓库里还没有论证、只有引用或
门禁的步骤标为"未找到论证"，清单在 docs/contracts/checks.md 的 03-5。

这里的算法不做任何近似：每一步都是整数上的精确运算，所以算法本身的正确性就是代数恒等式。实现是否忠实于算法，由门禁检查（和独立参照逐位比较、进位最坏情况、分块等价）。

## linear

add_n、sub_n、mul_1、addmul_1、submul_1、addmul_2 计算的都是 r ± a·b ± c 在 B = 2⁶⁴ 进制下的逐位进位传播。

- 加减：每一位 rᵢ + aᵢ + cᵢ ≤ 2(B−1) + 1 < 2B，所以进位 cᵢ₊₁ ≤ 1。
- mul_1、addmul_1：每一位 aᵢ·b + rᵢ + cᵢ ≤ (B−1)² + 2(B−1) = B² − 1，一个双字装得下，进位小于 B。
- 带进位输入的 addmul_1：r + a·b + c ≤ (Bⁿ − 1) + (Bⁿ − 1)(B − 1) + (B − 1) = Bⁿ⁺¹ − 1，所以返回的高位 limb 不溢出。submul_1 同理：r − a·b − c ≥ −(B − 1)·Bⁿ，借位不超过 B − 1。
- 分块：进位传播是按位从低到高的，[0, k) 的进位输出就是 [k, n) 的进位输入，所以分块调用与整块调用逐位相同。

## schoolbook

mul_basecase 和 sqr_basecase 按 a·b = Σⱼ a·bⱼ·Bʲ 逐行累加（第一行 mul_1，之后 addmul_1 或 addmul_2），或者用固定行数的直线代码计算同一个和。平方的直线代码先算交叉项 Σ_{i<j} aᵢaⱼ Bⁱ⁺ʲ，再加倍并加上对角项 aᵢ² B²ⁱ，这是 a² = 2Σ_{i<j} aᵢaⱼ Bⁱ⁺ʲ + Σ aᵢ² B²ⁱ。每行的部分和都小于 B^(an+j+1)，所以中间结果不溢出 an+bn 个 limb。

## toom

u52 阶梯（mul_u52）先把两个操作数从 2⁶⁴ 进制精确转换成 2⁵² 进制的数字向量，再用基例、Karatsuba、Toom-32/33/42 和条带切分递归相乘，最后转换回来。

- 各算法都是整数多项式乘法：在若干点上求值、逐点相乘、再插值。插值里的除法（除以 2、除以 3）在结果整除时才做，除以 3 用模 2⁵² 的乘法逆元实现，所以是精确的。
- 中间数字允许暂时超出 [0, 2⁵²)，也允许为负（"class 1"），最后由规范化统一处理进位；IFMA 的 52 位乘积和 64 位累加有余量，具体的界写在各头文件的注释里（`src/core/u52/`）。
- scratch 的上界见 `u52-scratch.md`。

## low

短乘（低半积，2026-10-20）：r = a·b mod 2^(64n)。

- **mullo_u52**：和 mul_u52 的基例相同的块对角累加，只在算完低半要用到的最后一个输出向量后停下。第 i 轮把下标和为 i 的块对的乘积累加进输出向量 i；高 52 位部分进位进的是更高的数字，留到后面的轮次。所以第 i 轮收割（harvest）之后，向量 i 不会再变。在 ⌈8n/52⌉ 个向量处停下，前 n 个 limb 精确；更高的进位不影响低位。小于 24 位数字的形状走完整乘积再截断。
- **Mulders**（plan/fold.cpp 的 mullo_by）：a = a₀ + a₁Bᵖ，b = b₀ + b₁Bᵖ（a₀、b₀ 各 p 个 limb，p ≥ n/2）。于是 a·b mod Bⁿ = a₀b₀ + (a₁b₀ + a₀b₁ mod Bⁿ⁻ᵖ)·Bᵖ mod Bⁿ，因为 a₁b₁B²ᵖ 是 Bⁿ 的倍数（2p ≥ n）。交叉项各是一个 n−p 个 limb 的短乘；平方时两个交叉项相等，算一次加两次。加法在 n−p 个 limb 内回绕，正好是模 Bⁿ。
- **完整乘积**：精确整数乘积的低 n 个 limb。

## ntt

NTT48（`src/plan/ntt48/`）在 4 到 10 个素数 pᵢ = aᵢ·2³⁶+1 < 2⁴⁸ 上做数论变换，再用 CRT 拼回整数。

- **每个素数上精确。** 变换、逐点乘积和逆变换都是 ℤ/pᵢ 上的精确运算（IFMA 的 52 位定点乘法加 Shoup/REDC 约简，惰性范围 [0, 4p)，16p < 2⁵² 保证不溢出）。所以每个素数上得到的是循环卷积系数模 pᵢ 的值。
- **长度足够，不发生回绕。** 变换长度 N ≥ 两个操作数的 T 位数字个数之和减一（`geom.hpp` 的 need），线性卷积不回绕。
- **单位根存在。** 长度为 8·C·M2 的变换需要 2^(lgC+lgM2+1) 次单位根；pᵢ − 1 含因子 2³⁶，查询保证 lgC+lgM2+1 ≤ 36（`ntt48_limit_root_order`）。
- **CRT 容量。** 每个系数是至多 m = min(nat, nyt) 个 T 位数字乘积之和，小于 m·(2^T−1)² ；查询保证它小于 ∏pᵢ（`plan_T_ok`，精确的大整数比较）。于是 CRT 的结果就是系数本身，进位传播后得到乘积。
- **环（Flat 环，模 B^L − 1；除法与开方的余数、折回，平方同样）。** `instance.hpp` 的环查询取 L = 2^l·T/8 个 limb，`geom.hpp`
  `plan_flat`（ARM_CYC）要求 an、bn ≤ L、64L 是 T 的倍数，并且变换长度 N = 8M 正好等于 need = 64L/T 个 T 位数字，否则拒绝。
  1. **回绕就是模 B^L − 1。** 操作数按 T 位数字写成 x = Σ xᵢ 2^(Ti)，每个操作数至多 ⌈64L/T⌉ = N 个数字（an、bn ≤ L），
     所以它们是 ℤ[X]/(X^N − 1) 里的多项式，X = 2^T 处取值；循环卷积 c_k = Σ_{i+j ≡ k (mod N)} xᵢyⱼ 满足
     Σ c_k 2^(Tk) ≡ x·y (mod 2^(TN) − 1)，而 2^(TN) = 2^(64L) = B^L，即模 B^L − 1。
  2. **项数不变。** 对固定的 k 和每个 i < nat，j ≡ k − i (mod N) 在 [0, N) 里只有一个，它不小于 nyt 时这一项不存在；
     所以 c_k 至多 nat 项，对称地至多 nyt 项，即至多 min(nat, nyt) 项（nat、nyt ≤ N，没有一个数字对出现两次）。
     每项 < (2^T − 1)²，`plan_flat` 用同样的 nat、nyt 调 `plan_T_ok`（两项的点积按 `mac_terms`），c_k < ∏pᵢ，CRT 精确。
  3. 平方（`square`，bn = an）是 x = y 的情形，上面两条不变。各素数上的变换精确（本节第一条），单位根的条件与线性相同。
  进位传播时高出 B^L 的部分按 B^L ≡ 1 加回低端（`instance.hpp` `fold_cyc`）；结果规范（全 1 当零），由 `ntt48_gate` 逐位检查。
- **省内存的一级（lean，2026-11-07；线性 Bailey 乘积，不含平方）。** 素数分成每组 g 个（1 ≤ g < np），每组依次做 a、b 的行变换
  （行变换只解码这一组的素数，`rows_fn` 的 q_lo .. q_hi）、tile（列变换、逐点乘积、列逆变换，就地写进 b 的平面）和逆行变换；
  所有组做完以后，再对 np 个平面做一次 emit（CRT 和进位）。每个素数上的运算与一次做完所有素数的计划相同，只是先后顺序不同，
  上面四条照样成立，所以乘积相同。`ntt48_gate` 对独立参照检查强制的 lean 计划（单线程和团队上）。
- 实现是否忠实于这些步骤，由 `ntt48_gate` 用独立参照逐位检查。

## div

契约（`src/api/div.hpp`）：a 有 na 个 limb（顶上可以是零），b 有 nb 个（b[nb−1] ≠ 0），na ≥ nb，qn = na − nb + 1。divrem：q = ⌊a/b⌋（qn 个 limb），r = a − qb，0 ≤ r < b；div：只要 q；divexact：调用方保证 b | a，q = a/b（不整除时 q 没有定义）。三个入口都是 `plan::fdiv_residue`（`src/plan/div.cpp`），它先去掉 a 顶上的零（a < B^(nb−1) ≤ b 时 q = 0、r = a），再按 `div_method_for` 选一种方法。分派只影响速度：下面每种方法对它接受的每个形状都给出同一个 q、r（门禁逐个强制）。B = 2⁶⁴。

### blocks

统一的看法（`docs/design/div.md` §1）：a 顶上 nb − 1 个 limb 是初始余数 R < B^(nb−1) ≤ b，其余 qn 个 limb 从高到低分块，每块 s_j 个。窗口 W = R·B^(s_j) + N_j < b·B^(s_j)，所以 q_j = ⌊W/b⌋ < B^(s_j) 装得下 s_j 个 limb，R ← W − q_j b ∈ [0, b) 又满足不变量。展开得 a = (Σ q_j B^(pos_j))·b + R，即 q = ⌊a/b⌋、r = R。single（`run_single`）是一块 s = qn，blocks（`run_blocks`）是多块，school 是 s = 1，word 是 nb ≤ 2。所以只需证明每块给出精确的 ⌊W/b⌋ 和 W − ⌊W/b⌋b。

### guard

每块先得到格点 B⁻¹ 上的估计 Qe（比整数格点低一个保护 limb），|Qe/B − W/b| < E/B：

- **single**：`fp_div_call` 取 leps = `guard_leps` = −62，L2 = ⌊(leps − 2)/64⌋ = −1，契约 |z − a/b| < 2⁻⁶² = 4/B（k = qn + 1 ≤ 512 是 `docs/proofs/fp-div.md` §1.4、§2；之上 `fp-large.md` §4、§4.1）。E = 4。
- **blocks**（`run_blocks`）：Y 是 `fp_inv_call` 在格点 gy = −(nb + s + 1) 上的 1/b（leps = 64gy + 2，L2 = gy，结果正好在这个格点上，
  `grid_limbs` 只补零；`fp-inv.md`、`fp-large.md` §2.5），记 y = B^(nb+s+1)/b，|Y − y| < 4。目标是 W/b = W·y/B^(nb+s+1)，以 B⁻¹ 为
  单位是 W·y/B^(nb+s)。因为 W < b·B^(s_j) ≤ b·B^s，|W(Y − y)|/B^(nb+s) < 4b·B^s/B^(nb+s) < 4（b < B^nb）：倒数的误差 < 4 个单位。两种积：
  1. **高积**（s + 3 ≤ `fp_inline_max`）：S 级 `sbn4_fp_mul` 算 W·Y·B^gy，leps = −62（L2 = −1，结果在格点 B⁻¹ 上），误差 < 4/B
     （`fp-mul.md`）。合计 |Qe/B − W/b| < 8/B，**E = 8**，两侧都可能。
  2. **全积**（否则）：P = Y·⌊W/B^(nb−2)⌋（W 的顶 s_j + 2 个 limb，`mul_by_rule` 或 Y 的存谱 `spectrum_apply`，精确），
     Qe = ⌊P/B^(s+2)⌋（P 共 s + s_j + 5 个 limb，取的 s + 3 个 limb 装得下顶端）。记 w_low = W mod B^(nb−2) < B^(nb−2)：
     Y·⌊W/B^(nb−2)⌋/B^(s+2) = Y(W − w_low)/B^(nb+s)，与目标差 [W(Y − y) − Y·w_low]/B^(nb+s)。第一项 ∈ (−4, 4)；第二项 ≥ 0、
     < Y/B^(s+2) ≤ (B^(s+2) + 4)/B^(s+2) = 1 + 4B^−(s+2)（Y < y + 4，y ≤ B^(nb+s+1)/B^(nb−1)），只往下；取整也只往下、< 1。所以
     Qe − W·B/b ∈ (−6 − 4B^−(s+2), 4)，**E < 6 + 2⁻¹²⁶**。
  这是三种路径的唯一说法：single 4，blocks 高积 8，blocks 全积 < 6 + 2⁻¹²⁶。下面的判定只要 E ≤ G，余数的界按 E ≤ 9 写（含余量）。
  设计文档 §1 按这里改了（2026-11-07）；`div.cpp` 文件头的"1/b 4 and the S kernel's high product 4, or 1/b 4, the cut window 1
  and the floor 1"与此相同；`residue.hpp` 里 `guard_margin` 的注释"at most 6 / B"对 blocks 不对（高积 8、全积略大于 6），该处只是注释，
  余量 G = 16 照样覆盖。
- **判定**（`plan/residue.cpp` `guard_settle`，G = `guard_margin` = 16）：g = Qe[0]，I 是 Qe 的整数部分。G ≤ g ≤ B − 1 − G 时 W/b ∈ (I + (g − E)/B, I + (g + E)/B) ⊂ (I, I + 1)，所以 ⌊W/b⌋ = I，而且 W/b 不是整数（余数 > 0）。否则取最近的整数 q_n（g ≥ 2⁶³ 时 I + 1），|W/b − q_n| < (G + 1 + E)/B，|R_n| = |W − q_n b| < 26·b/B。

### residue

余数只在调用方要（divrem，或多块的非最后一块）或判不了时算：X = (W − q_c b) mod M（`residue_of`），M 是 B^nb（`residue_low`，低积 `mullo`，`exact-integer.md#low`）、B^L − 1（L ≥ max(q_c 的 limb 数, nb)：PQ16 的环，`spectrum_query` 只接受包络 `pq16-envelope.md` §7 准入的折回范围（`spectrum.cpp` `admits`）；NTT48 Flat 环，`geom.hpp` `plan_flat` 要求两个操作数都不超过环、变换长度正好是环（2^(64L) ≡ 1），循环卷积每个系数仍至多 min(nat, nyt) 项，`plan_T_ok` 的 CRT 容量照样成立），或者 B^k(B^c − 1)、c + k = nb + 1（`residue_split`，环 mod B^c − 1 加低 k 个 limb 的 mullo，`fold_bnm1` 是中国剩余定理）。W 先折到 mod M（`fold_ring`，精确）；X 规范（全 1 当零）。

- **判得了**：R ∈ (0, b)，b < B^nb ≤ M（环 L ≥ nb），X = R。
- **判不了**：R_n ∈ (−26b/B, 26b/B)。R_n ≥ 0 时 X = R_n < 26·B^(nb−1) < B^L/2（X 顶位为零）；R_n < 0 时 X = M + R_n > M − 26·B^(nb−1) ≥ B^L/2（顶位为一）。所以 X 的顶位就是符号，R 由 X 唯一确定，与 qn 无关（设计 §1"余数的长度"）。`settle_residue`：顶位为一时 q − 1、R = b + R_n = b + X − M ∈ [0, b)，在 mod B^nb 下算（低积 −M ≡ 0，环 +1，拆开的环 +B^k）。修正至多一次，没有循环。

### exact

- **single、blocks 的最后一块**（divexact 不算余数，`run_single`、`run_blocks` 的 `last`）：b | a 时 b | W（前面各块都精确），W/b 是整数，判定不可能"判得了"（那意味着 b ∤ W），`guard_settle` 取最近的整数；E/B < 1/2，所以它就是 W/b。
- **halves**（`run_halves`，设计 §5"divexact：两头各算一半"）：j = b 末尾的 0 位数，b | a 所以 2^j | a；a′ = a/2^j、b′ = b/2^j（b′ 奇）。q = a′/b′，所以 q mod B^h = a′·b′⁻¹ mod B^h，只用到 a′、b′ 的低 h 个 limb（`bdiv_q`）。顶部：`fp_div_call` 的 leps = −62 + 64h，格点 h − 1，|Qt − q/B^(h−1)| < 4（注释和设计写 5，作余量）；q/B^(h−1) = q_hi·B + q[h−1] + φ（φ ∈ [0, 1)），所以 Qt − q[h−1] 离 q_hi·B 不到 5，按低 limb 的顶位舍入正好得到 q_hi（借位回绕在 mod B^(m+1) 下抵消，q_hi < B^m）。永远判得了，不算余数。
- **hensel**（`run_hensel`）：q < B^qn，q = a′/b′，所以 q = a′·b′⁻¹ mod B^qn。
- **Hensel 除法**：`core::bdiv_q_school`（`core/bdiv.cpp`）每步 q_i = r_i·b0⁻¹ mod B 使 r 的第 i 个 limb 归零，不变量 r ≡ a − (Σ_{t≤i} q_t B^t)·b (mod B^h)，结束时 q·b ≡ a。`binvert_limb`：3b0 ⊕ 2 对 5 位，1 − b x′ = (1 − b x)²，四步到 80 ≥ 64 位。`plan::binvert`（`plan/bdiv.cpp`）：b x = 1 + E·B^k (mod B^n)，n ≤ 2k，x′ = x − x·E·B^k；`bdiv_q`：q0 = a x mod B^h1，a − q0 b ≡ 0 (mod B^h1)，q = q0 + B^h1·((a − q0 b)/B^h1 · x mod B^h2)（h2 ≤ h1），(q0 + B^h1 q1)·b ≡ a (mod B^h)。两处 b·x、q0·b 的上半用有界误差的中间积（`mulmid-error.md`，c ∈ [−1, 1]）从已知 limb（1 或 0、a[h1−1]）起取窗口，`window_limbs` 减去已知 limb 后低 limb 就是 c，按它的顶位补借位，c 被消掉。
- `core::bdiv_q_u52`（IFMA，`core/u52/avx512/bdiv.cpp`）：每个 52 位数字 m = v·(−b⁻¹) mod 2⁵²，加 m·b 后最低位归零，q = −Σ m·2^(52i) mod B^h（`core/bdiv.hpp` 的说明，和 Montgomery 约简同一个恒等式）。记 β = 2⁵²，D = ⌈64h/52⌉ 个数字（52D ≥ 64h），b 的数字 b_j，j < nd，nd ≤ ⌈64·32/52⌉ = 40（bn ≤ `bdiv_u52_bn` = 32），NV = ⌊(nd + 8)/8⌋ ≤ 6 个向量（8NV ≥ nd + 1）。
  1. **恒等式。** 位置 i 的值 v_i（下面的 L + sh + c）取 m_i = v_i·np mod β，np = −b0⁻¹ mod β，于是 v_i + (m_i·b0 mod β) ≡ 0 (mod β)：
     加上本行在位置 i 的低半后正好是 β 的倍数，其商 c = ⌊v_i/β⌋ + [v_i mod β ≠ 0] 进位到 i + 1（代码的 c）。D 个位置之后
     a + (Σ m_i β^i)·b ≡ 0 (mod β^D)，所以 Σ m_i β^i ≡ −a·b⁻¹，q = −Σ m_i β^i mod B^h（β^D ≡ 0 mod B^h）。输出写 β − 1 − m_i、
     D 以上写 0，再加 1：Σ_{i<D}(β − 1 − m_i)β^i + 1 = β^D − Σ m_i β^i ≡ q (mod B^h)（`u52_finish` 的 `add_1`）。
  2. **每行的分配。** 行 t（数字 m_t）在位置 t + j 加 lo(m_t b_j) = m_t b_j mod β、在 t + j + 1 加 hi(m_t b_j) = ⌊m_t b_j/β⌋，都 < β
     （m_t、b_j < β，积 < β²；`madd52lo/hi`）。lo(m b0) 在位置 t（隐含在进位里），lo(m b1) 与 hi(m b0) 在位置 t + 1（标量 sh），
     其余在向量里：B 的 lane 是 b_j、S 的 lane 是 b_(j−1)（高半落到上一个位置），两者 B[0]、S[0] 的 lane 0、1 置零（`0xfc`），
     所以向量不重复标量的那几项。
  3. **lane 不溢出。** 位置 P 的 lane 收到：被除数的数字 a_P < β；行 t 的 lo 项当 P − t ∈ [2, nd − 1]，至多 nd − 2 项；hi 项当
     P − t − 1 ∈ [1, nd − 1]，至多 nd − 1 项。合计至多 2nd − 2 项、每项 < β：lane < (2nd − 2)β ≤ 78·2⁵² < 2⁵⁹ < 2⁶⁴。窗口移动只换
     lane 的位置，不加别的东西；b 的数字 j ≥ nd 读到的是零（`buf` 清零，最多读到 bd[47]）。
  4. **标量不溢出。** v = L + sh + c，L < (2nd − 2)β，sh = lo(m b1) + hi(m b0) < 2β，c ≤ ⌈v_prev/β⌉。若 c_prev ≤ 2nd + 1，则
     v < 2nd·β + 2nd + 1，c ≤ 2nd + 1；c_0 = 0，所以始终 v < (2nd + 1)β ≤ 81·2⁵² < 2⁵⁹，sh 用 u128 求 m·b0 的高半，精确。
  5. **块边界。** 16 个数字 = 832 位 = 13 个 limb，读入和写出都以 13 个 limb 为块（末尾的块经补零的副本，只写 h 以内）。
     第 i 步（i ≥ 1）之后 next = 8NV + i；输入块 c 在 next = 16c 时读（i = 16c − 8NV），输出块 c 在 i = 16c + 15 时写，所以同一块先读后写；
     更后面的输入块在更高的 limb，与已写的块不相交（q 原地）。起步读 ⌊(NV + 2)/2⌋ 个块，覆盖窗口的 8NV 个数字加 I 的 8 个；
     环形缓冲 din 有 64 个数字（4 块），一块的槽位在上一次用它的块（c − 4）全部进了 I 之后才被覆盖。
  6. 多条链（`bdiv_q_u52_many`，至多 3 个被除数）各有自己的状态，只共享只读的 b；b 截到 min(bn, 最长的 h) 个 limb 不改变任何链
     模 B^h 的结果（b 在 D 以上的数字只到达 D 以上的位置）。
  门禁：`div_gate` 在 bn 1..32 的每个向量数、8 种数字上和 `bdiv_q_school` 逐位相同，`bdiv_q_u52_many` 和逐条相同。

### word（字除法步，`core/div_word.hpp`）

学校法、`div_short` 和别处的字除法都用 Möller、Granlund 的"带预计算倒数"的步（N. Möller, T. Granlund, "Improved division by
invariant integers", IEEE Trans. Computers 60(2), 2011, 165–175：2/1 除法、3/2 除法和 3/2 倒数；代码头注释记作论文的算法 4、5、6，
论文的定理编号这里没有核对）。下面是不依赖论文的论证，并逐步对照代码。β = B = 2⁶⁴；d 规范（β/2 ≤ d < β），D = d1β + d0 规范（d1 ≥ β/2）。

1. **2/1 倒数** `reciprocal_2by1`：v = ⌊(β² − 1)/d⌋ − β。代码算 ((β − 1 − d)β + β − 1)/d = (β² − 1 − dβ)/d，dβ 被 d 整除，
   所以向下取整就是 ⌊(β² − 1)/d⌋ − β；β + 1 ≤ (β² − 1)/d < 2β，所以 1 ≤ v < β，u128 除法的商装得进一个 limb。
2. **2/1 除法** `div_2by1`（u = u1β + u0，u1 < d）：记 w = β + v，β² − 1 = wd + k（0 ≤ k < d），Q = wu1 + u0 = q1β + q0。
   候选 q̃ = q1 + 1，r̃ = u − q̃d。展开 dβq1 = d(Q − q0) = (β² − 1 − k)u1 + du0 − dq0 得
   r̃ = [(1 + k)u1 + (β − d)u0]/β + d(q0 − β)/β。记 M = max(β − d, q0)：
   - 上界：(1 + k)u1 + (β − d)u0 ≤ d(d − 1) + (β − d)(β − 1)，代入得 r̃ ≤ [(β − d)² + dq0]/β − 1 ≤ [(β − d)M + dM]/β − 1 = M − 1。
   - 下界：r̃ ≥ d(q0 − β)/β，它 ≥ −d（u = 0 时取到），而且 > q0 − β（(q0 − β)(d/β − 1) > 0）。所以 r̃ ∈ [M − β, M)，由 r̃ mod β 唯一确定。
   代码：p = v·u1 + (u1 + 1)β + u0 在 u128 里取模 β²，hi(p) = q̃ mod β，lo(p) = q0；x = u0 − q̃d mod β = r̃ mod β。
   - r̃ < 0：x = r̃ + β > q0（r̃ > q0 − β），走 `x > lo(p)` 的分支：q̃ − 1，x + d = r̃ + d ∈ [0, d)（r̃ ≥ −d）。
   - r̃ ≥ 0、x > q0：此时 M = β − d > x，加 d 不回绕（r̃ + d < β），随后 `x >= d` 把它改回来（q̃、r̃）。
   - r̃ ≥ 0、x ≤ q0：不改；r̃ < M < β ≤ 2d，至多一次 `x >= d` 的修正。
   结果 0 ≤ r < d，q = ⌊u/d⌋ < β（u1 < d），所以模 β 的商运算没有丢失（中间的回绕被最后的 ±1 抵消）。
3. **3/2 除法** `div_3by2`（u = u2β² + u1β + u0，u2β + u1 < D）：记 w = β + v，v = ⌊(β³ − 1)/D⌋ − β，β³ − 1 = wD + k（0 ≤ k < D），
   Q = wu2 + u1 = q1β + q0（代码 p = v·u2 + (u2β + u1)，模 β²）。候选 q̃ = q1 + 1，r̃ = u − q̃D。同样展开得
   r̃ = [(1 + k)u2 + (β² − D)u1 + βu0]/β + D(q0 − β)/β。记 M = max(β² − D, q0β)：
   - 上界，分两种（u2β + u1 ≤ D − 1，u0 ≤ β − 1；记 X = (1 + k)u2 + (β² − D)u1 + βu0，r̃ = X/β − D + Dq0/β）：
     D ≤ β² − β 时，(1 + k)u2 ≤ Du2 ≤ (D/β)(D − 1 − u1)，u1 的系数 (β² − D)/β − D/β² ≥ 0，取 u1 = β − 1，化简得
     r̃ + 1 ≤ [(β² − D)² + D·q0β]/β² ≤ [(β² − D)M + DM]/β² = M。
     D > β² − β 时，(β³ − 1)/D < β + 1，所以 w = β、1 + k = βe（e = β² − D ∈ [1, β)），X = e(u2β + u1) + βu0 ≤ e(D − 1) + β(β − 1)，
     代入得 r̃ ≤ q0β + g(e) − eq0/β，g(e) = eβ + e + β − 1 − β² − e(e + 1)/β 在 [1, β − 1] 上递增、g(β − 1) = −1，所以 r̃ ≤ q0β − 1 ≤ M − 1
     （q0 = 0 时 r̃ ≤ −1 < e ≤ M）。
   - 下界：r̃ ≥ D(q0β − β²)/β² ≥ −D，而且 > q0β − β²。所以 r̃ ∈ [M − β², M)，由 r̃ mod β² 唯一确定。
   代码：x = ((u1 − q1d1) mod β)·β + u0 − d0q1 − D（模 β²）= r̃ mod β²（u2β² 模 β² 消失）；`++q` 得 q̃；
   `hi(x) >= lo(p)` 即 x ≥ q0β：
   - r̃ < 0：x = r̃ + β² ≥ M ≥ q0β，减一并加 D：r̃ + D ∈ [0, D)。
   - r̃ ≥ 0、x ≥ q0β：只能是 M = β² − D > x，加 D 不回绕，随后 `x >= D` 改回来。
   - r̃ ≥ 0、x < q0β：不改；r̃ < M < β² ≤ 2D（D ≥ β²/2），至多一次 `x >= D` 的修正。
   结果 0 ≤ r < D，q = ⌊u/D⌋ < β（u < (u2β + u1 + 1)β ≤ Dβ）。
4. **3/2 倒数** `reciprocal_3by2`：要 v 使 T(v) = β³ − 1 − (β + v)D ∈ [0, D)。从 v0 = d1 的 2/1 倒数起，k0 = β² − 1 − (β + v0)d1 ∈ [0, d1)；
   v 每减一，k = β² − 1 − (β + v)d1 加 d1、T 加 D。T = β(k − d0 − t1) + (β − 1 − t0)，(t1, t0) = v·d0 的两个 limb（β·d0 那部分已并进 k − d0）。
   - 第一段（代码的第一个 `if`）：p = d1v0 + d0 mod β，d1v0 ≡ β − 1 − k0，所以 p = (β − 1 − (k0 − d0)) mod β；回绕（p < d0）当且仅当
     k0 < d0，此时减一；再要一次当且仅当 k0 + d1 − d0 < 0，即回绕后的 p = d0 − k0 − 1 ≥ d1。两次以后 k − d0 = k0 + 2d1 − d0 ≥ 0
     （2d1 ≥ β > d0），三种情形都有 h = k − d0 ∈ [0, d1) 且 p = β − 1 − h（不再回绕）。此时 T ≤ βh + β − 1 < βd1 ≤ D。
   - 第二段：p + t1 回绕（p < t1）当且仅当 t1 > h，即 h − t1 < 0，即 T < 0：减一，T 加 D。回绕后 p = t1 − h − 1，再要一次当且仅当
     T + D < 0，化简为 β(p − d1) + t0 ≥ d0，即 (p, t0) ≥ (d1, d0)（代码的第二个条件）。T > −β·β ≥ −2D（t1 < β），所以至多两次，
     最后 0 ≤ T < D：v = ⌊(β³ − 1)/D⌋ − β。
5. **数值核对**（2026-11-07，一次性探针，不留文件）：把代码的四个函数按任意 β 写成整数运算，β = 16、32 穷举所有规范除数和所有
   满足前提的被除数（β = 32 时两种步合计 1.26 × 10⁷ 例），β = 64、2³² 各随机 3 × 10⁵ 例（偏向 d1、d0 的端点）：商、余数、3/2 倒数都对，
   上面两个区间（含 r̃ > q0 − β、r̃ > q0β − β²）都成立。

### school

`core::div_school`（`core/div_school.cpp`）：b 左移 c 位规范化（商不变，余数乘 2^c，最后右移回来）；被除数按 256 个 limb 分段，余数在段间精确传递。每个商 limb：窗口 w（nb + 1 个 limb，< B·D）的顶三个 limb 除以 D 的顶两个，`divword::div_3by2`（上面 #word 第 3 条，倒数第 4 条），再 `submul_1` 减去其余 limb，借位时加回一次。下面三条是这一步的论证（2026-11-07 对照 `chunk` 复核）：

- **3/2 步的前提。** 记 U = ⌊w/B^(nb−2)⌋（顶三个 limb）、D₂ = ⌊D/B^(nb−2)⌋（d1d0）。w < B·D 给出顶两个 limb ⌊w/B^(nb−1)⌋ ≤ ⌊(BD − 1)/B^(nb−1)⌋ ≤ D₂；
  不等于 D₂ 时就是 `div_3by2` 要的 u2β + u1 < D₂，等于时走下面的第三条（代码的 `n1 == d1 && w[dn − 1] == d0`）。
- q̂ = ⌊U/D₂⌋ 满足 q ≤ q̂ ≤ q + 1（q = ⌊w/D⌋）：q·D₂ ≤ ⌊qD/B^(nb−2)⌋ ≤ U 给出下界；D < (D₂ + 1)B^(nb−2) 给出 q̂ − w/D < U/(D₂(D₂ + 1))，而 U < B(D₂ + 1)、D₂ ≥ B²/2（规范化），所以 < B/D₂ ≤ 2/B，q̂ < q + 1 + 2/B。代码先得 (r1, r0) = U − q̂D₂，再 `submul_1` 减去 q̂ 乘 D 的低 nb − 2 个 limb，借位从 (r1, r0) 里减；(r1, r0) 再借位说明 w − q̂D < 0，即 q̂ = q + 1，加回 D 一次（u128 里的回绕抵消借位）。
- 顶两个 limb 等于 D 的顶两个时取 B − 1（不检查）：w − (B − 1)D = (w 的低 nb − 1 个 limb) − B·(D 的低 nb − 2 个 limb) + D，由 w < B·D 它 < D，又 B·(D 的低 nb − 2 个 limb) < B^(nb−1) ≤ D，所以 ≥ 0：商正好是 B − 1。代码用 `submul_1` 对低 nb 个 limb 减去 (B − 1)D，返回的借位正好消掉窗口的顶 limb（结果 < D 装得进 nb 个 limb），不再使用。

### short

nb ≤ 2（`run_word`）：`core::div_short`，2/1 或 3/2 的精确步，零尾的并行链 r′_j = r′_(j−1)·(B^S mod D′) mod D′。论证在 `fp-large.md` §8.1；2/1、3/2 步本身见上面的 #word。

### 谁检查实现

- `div_gate`：q b + r = a 和 0 ≤ r < b 精确判定（`oracle::mul` 到 250000 limb 的矩形，之上模两个新取的 61 位素数；oracle 不用库的任何代码）；每种方法强制（word、school、single、几种块长的 blocks、几种切分的 halves、hensel），残差的低积、环、拆开的 NTT48 环都强制，在分派和环门槛的两侧；除数的 8 种数字（全 1、B 的幂、2⁶³B^k、顶 limb 为 1、偶数和末尾整 limb 为零）；被除数随机、在 b 的倍数两侧（保护 limb 判不了的最坏情形）、精确倍数、最大的商和余数；div、divexact 对 divrem 的 q；4 个 rank 的团队；帧恰好等于报价并接 PROT_NONE 页；变异（扰动 q、r 必被抓住）；Hensel：b x ≡ 1、q b ≡ a (mod B^m) 对参照积，Newton 从一个 limb 起强制，以及上面的 IFMA 对学校法。
- `div_short_gate`：q D + r_out = r_in B^(nn+s) + N B^s 逐字成立、r_out < D，两段调用等于一次。
- 依赖的界由各自的门禁检查：`fp_div_gate`、`fp_div_large_gate`、`fp_inv_large_gate`、`fp_gate`（估计）；`pq16_envelope`、`pq16_spectrum_gate`、`ntt48_gate`、`fold_gate`、`mulmid_gate`、`u52_gate`（积、环、中间积）。`alias_gate`（重叠被拦下）、`limits_gate`、`prepared_gate`（div 计划多线程共享）检查契约的其余部分。

## sqrt

入口：`src/api/sqrt.hpp`，全部是 `plan::fsqrt_residue`（`src/plan/sqrt.cpp`）；设计 `docs/design/sqrt.md`；判定和余数引擎和除法共用 `src/plan/residue.{hpp,cpp}`（`docs/design/div.md` §1）。

### 契约

a 有 na ≥ 1 个 limb（允许前导零；`fsqrt_residue` 先去掉，得 n，不足的 s、r 高位补零），m = ⌈n/2⌉。
- **sqrtrem：** s = ⌊√a⌋（m 个 limb），r = a − s²（m + 1 个 limb）。r ≤ (s+1)² − 1 − s² = 2s < 2Bᵐ，所以 r 的最高 limb 是 0 或 1。
- **sqrt：** 只给 s。**sqrtexact：** 调用方保证 a = t²，给 s = t；保证不成立时 s 没有定义。
- 分派（`fsqrt_residue`）：n ≤ 2 `root_word`；n = 3、4 `root_two`；5 … 398（`sqrt_small_max`）`run_small`；其余 `sqrt_query` + `run_single`。

### word

- **root_word**（n ≤ 2）：两个 while 循环直接在 u128 上比较，结束时 s² ≤ x < (s+1)²（s = B − 1 时右边自动成立），r = x − s² 精确。正确性不依赖 double 初值和那一步 Newton；注释里"初值差 1 / 2¹² 以内"只给出至多两次修正。
- **root_two**（n = 3、4，`plan/sqrt.cpp`）：Zimmermann 的 Karatsuba 开方的一层（P. Zimmermann, "Karatsuba Square Root", INRIA RR-3805,
  1999，算法 SqrtRem；这里只用一层，论证自己写）。A = a·4ᶜ，c 取使 A < B⁴ 的最大值（代码 c = ⌊z/2⌋，z 是 4 个 limb 的前导零），所以
  A 的最高 limb a3 ≥ B/4；⌊√a⌋ = ⌊⌊√A⌋/2ᶜ⌋（√A = 2ᶜ√a，向下取整可以分两次）。记 β = B，A = a3β³ + a2β² + a1β + a0：
  1. s′ = ⌊√(a3β + a2)⌋（`root_word`，上一条），r′ = a3β + a2 − s′² ∈ [0, 2s′]；a3β + a2 ≥ β²/4 所以 s′ ≥ β/2。
  2. q = ⌊(r′β + a1)/(2s′)⌋，u = r′β + a1 − 2s′q ∈ [0, 2s′)，S = s′β + q。直接展开 A − S² = uβ + a0 − q²。
  3. **⌊√A⌋ ≤ S：** (S + 1)² − A = 2s′β + 2q + 1 − uβ − a0 + q² ≥ β − a0 + q² + 2q + 1 > 0（u ≤ 2s′ − 1）。
  4. **⌊√A⌋ ≥ S − 1：** q ≤ (2s′β + β − 1)/(2s′) < β + 1，所以 q ≤ β；A − (S − 1)² = uβ + a0 + 2s′β − (q − 1)² ≥ β² − (β − 1)² > 0（2s′ ≥ β）。
  5. **q = β 的情形：** a3β + a2 + 1 ≤ (s′ + 1)²，所以 A < (s′ + 1)²β²，⌊√A⌋ < (s′ + 1)β = S；由第 4 条 ⌊√A⌋ = S − 1 = s′β + β − 1，
     正是代码在 ⌊(r′β + a1)/2⌋ ≥ s′β（即 q ≥ β）时取的值（`q = ~0`）。q < β 时代码的 q 就是第 2 条的 q（⌊⌊x/2⌋/s′⌋ = ⌊x/(2s′)⌋，
     ⌊(r′β + a1)/2⌋ < β² 装得进两个 limb）。
  6. 所以 ⌊√A⌋ ∈ {S − 1, S}，⌊√a⌋ ∈ {t − 1, t}，t = S >> c。代码算 a − t²（四个 limb）：借位当且仅当 t² > a，即 t 大一，此时 t − 1、
     r + 2(t − 1) + 1 = a − (t − 1)²；否则 r = a − t² ≤ 2t（t = ⌊√a⌋）。只修正一次，没有循环。

### guard

single（`run_small`、`run_single`）：fp 开方取 leps = `guard_leps` = −62，即 L2 = −1、k = m + 1：契约 |z − √a| < 2^leps = 4/B，z 在格点 B⁻¹ 上（`docs/proofs/fp-sqrt.md` 记号段；k ≤ 512 的各路线见该文件 §1–§5，之上 `docs/proofs/fp-large.md` §5、§7）。`grid_limbs` / `grid_in_place` 只补零：Qe[0] = g 是保护 limb，I = Qe[1 .. m]，Qe[m+1] = 0 留给进位，Z = I + g/B。设计（div.md §1、sqrt.md §1）按 √a ∈ (Z − 4/B, Z + 5/B) 推（多出的 1/B 留给截断）。
- **判得了**（`guard_settle`：g ∈ [16, B − 17]，`guard_margin` = 16）：I + 12/B < √a < I + 1 − 12/B，所以 ⌊√a⌋ = I，而且 √a 不是整数（a 不是平方数，r > 0）。sqrt 直接给 s = I。
- **判不了**：sc = I + [g ≥ 2⁶³]（`add_1` 进 Qe[m+1]）。g < 16 或 g ≥ B − 16 时 |√a − sc| < 21/B < 1/2，所以 ⌊√a⌋ = sc（a ≥ sc²）或 sc − 1（a < sc²）。√a < Bᵐ 给出 sc ≤ Bᵐ，sc 放在 sn = m + 1 个 limb 里（a 顶上全是 1 时进位成 Bᵐ）。
- **sqrtexact**：a = t² 时 |t − Z| < 5/B，最近的整数就是 t，不算余数。保护 limb 判得了说明 a 不是平方数，承诺不成立，s 没有定义。

### residue

X* = a − sc²。判得了：0 < X* ≤ 2sc。判不了：a ≥ sc² 时 0 ≤ X* ≤ 2sc；a < sc² 时 s = sc − 1 且 a ≥ s²，所以 −(2sc − 1) ≤ X* < 0。总有 |X*| ≤ 2sc ≤ 2Bᵐ。
- **模数够用：** M = B^L（低积，L = sn）或 B^L − 1（环，L ≥ sn）。2Bᵐ < B^L/2 − 1，所以 X = X* mod M ∈ [0, M) 的最高位就是符号：X* ≥ 0 时 X = X* < B^L/2；X* < 0 时 X = M + X* ≥ B^L/2。环上的零必须规范成 0（全 1 会被读成负数）：`residue_of` 最后把全 1 改写成 0。
- **算 X**（`residue_of`）：低积 X = (a − mullo(sc, sc)) mod B^L（`plan::mullo`，exact-integer.md#low）；环上先 `fold_ring` 把 a 按 B^L ≡ 1 折叠，P = sc² mod (B^L − 1)，再带回绕借位相减（P 规范、< B^L − 1，只借一次）。`run_small` 的平方：sn ≤ 5 `core::sqr_fixed`（sqr_basecase 的内核，#schoolbook），≤ 160 `mullo_u52`（#low），以上 `plan::mullo`，再和 a 的低 sn 个 limb 相减。
- **修正**（`settle_root`）：最高位为 0 时 r = X 的低 sn 个 limb（X* < B^sn，更高的 limb 为零）。为 1 时 s = sc − 1，r = a − (sc − 1)² = X* + 2sc − 1 = X − M + 2sc − 1；B^sn 整除 B^L，所以 r ≡ X + 2sc − 1（低积）或 X + 2sc（环）(mod B^sn)，而 0 ≤ r ≤ 2s < B^sn，模 B^sn 的值就是 r。sc − 1 ≤ Bᵐ − 1，s 装得进 m 个 limb。
- 什么时候算：sqrtrem 总算；sqrt 只在判不了时算（只用于定 s，r 为空）；sqrtexact 不算。

### 依赖的保证

- 本节各步都是恒等式或不等式，前提是 fp 根的界和乘积的精确。
- fp 根：`fp_sqrt`、`fp_sqrt_x` 声明 provable，但 `docs/proofs/fp-sqrt.md` §10 自己列了缺口（学校法 k 3..54 的推导是"本稿新写"，待复核；recip_u1024 的证书不覆盖最高 limb = 2⁶³ 的 J；KM 依赖 rsqrt 的界，见 fp-rsqrt.md §8）。
- 平方：低积、`sqr_fixed`、`mullo_u52` 可证明（exact-integer.md）。PQ16 环（m + 1 ≥ `sqrt_ring_min` = 600）是最坏情况经验正确：`plan/spectrum.cpp` 的 `admits`（ring 模式）在 2sn ≤ 环 时按线性包络（`docs/proofs/pq16-envelope.md` §4）准入，超过时按减环的折回范围（§7）准入。平方时 `pq16_spectra` 让两个谱指向同一块（`engine.hpp`），算术和两个相同操作数的乘积一样。`plan::mullo` 和 fp 路由的子乘积按乘法的路由走，也可能落在 PQ16 上。
- NTT48 Flat 环上的平方（`ntt48_query_ring`，约 10 万 limb 起）：回绕对应 2^(T·N) = B^L ≡ 1 (mod B^L − 1)，回绕后每个系数仍至多
  min(nat, nyt) 项、在 CRT 容量（`plan_T_ok`）之内，论证在 exact-integer.md#ntt 的"环"一条（2026-11-07 补）。

### 谁检查实现

`sqrt_gate`（1.8 s）：s² + r = a 和 0 ≤ r ≤ 2s 精确判定。根在 500 limb 以内用独立参照乘法（`tests/support/oracle`，不和库共用代码）；更大时模两个新取的 61 位素数，这是概率性的，漏检率 ≤ (n/2⁵⁴)²。覆盖：每种方法 × 每种余数（规则的、低积、环），环门槛两侧，一个 NTT48 环（115001 limb 的根）；输入有平方数 t²、t² − 1、t² + 2t、t² ± d（d 从判不了的区间到区间外），两 limb 根的 t² − 2 … t² + 2t 4000 组对照 single，B^(2m) − 1；帧和报价、一次调用接口、团队宽度 4；检查器的变异（根加 1、余数加 1）每例都被抓到。设计 §6 记的五处修正变异（低积和环的 −1、判定、q 的截断、退一步）是开发时手工做的，门禁不跑。fp 根的界：`fp_root_gate`、`fp_sqrt_forced_gate`、`fp_sqrt_large_gate`、`fp_rsqrt_large_gate`。乘积：`fold_gate`（`plan::mullo`）、`u52_gate`、`mul_gate`、`pq16_gate`、`pq16_envelope`（重跑记录下的最坏情形和折回范围）、`pq16_team_gate`（环在团队上）。`ntt48_gate` 只测线性乘积，环只有 `sqrt_gate` 那一例和除法、中间积的门禁覆盖到。其余：`prepared_gate`（开方计划四线程并发，结果逐位相同）、`limits_gate`、`alias_gate`。

## gcd

入口 `sbn4::gcd`、`gcdext`、`jacobi`（`src/api/gcd.hpp` → `plan::gcd_one`、`gcdext_one`、`jacobi_one`），设计 `docs/design/gcd.md`。全是
自然数上的精确运算。结果精确取决于：下面的恒等式；所用乘积、点积、除法自己的保证；下面 #hgcd 的截断引理（GMP 和 Möller 用的
那几条，2026-11-07 起在本文写出）。

### 约化

g = gcd(a, b)，a、b 无符号，允许高位零和空值，gcd(0, 0) = 0。

- **约化保持 gcd。** 每步 (a; b) → (α; β) = M⁻¹(a; b)，M 是 (1 q; 0 1)、(1 0; q 1)（q ≥ 1）之积（§2），非负整数元素，行列式 1，
  M⁻¹ 也是整数矩阵，所以两对的公因子相同。头矩阵（`core/gcd/head.hpp` `head_matrix`）、累积（`plan/gcd.cpp` `mul_1`、`update_q`）、
  合成 M M₁（`mul`、`mul_dot`、`mul_mac`）只做这种乘法；每个商在改 M 的同一处交给观察者。
- **其余恒等式。** 公共低位零字和公共 2 的幂先拿掉再补回（`gcd_execute`；`core/gcd/avx512/small.cpp` `shared_zeros`）。不平衡的一对
  先取 a mod b（`first_remainder`：`div_short`、`fdiv_residue` 或 `div_school`）。长数对奇字 d：c = −a B⁻ᵏ mod d，B 是模 d 的单位，
  gcd(a, d) = gcd(c, d)（`core/gcd/odd.hpp` `odd_residue`）；偶 d 另乘 2^min(v₂a, v₂d)（`gcd_word_operand`）。终端 `gcd_1`、`gcd_2` 是
  二进制 GCD。余数步 `subdiv`（GMP `gcd_subdiv_step`）：b = q a + r；"商大一"时写成 (q − 1)a + (r + a)。
- **非负。** 以上只在 α、β ≥ 0 时成立；头矩阵的商、HGCD 矩阵对整对是否有效靠下节的引理。行更新和精确调整在**每种构建**里
  检查最终借位（`SBN4_INVARIANT`：`rows_reduce`/`rows_reduce52` "rows stay nonnegative"，`adjust` "an adjusted a stays nonnegative"），
  这是完全检查，违反时中止；施加（近似 HGCD）的检查见下节。
- **终止。** `reduce` 返回非零就至少提交了一个 q ≥ 1 的商，否则 `subdiv` 至少减一次或找到 g；a + b 严格下降。
- ≤ 1024 limb 或一边 ≤ 2 limb（`gcd_small`）只用字内核和教科书余数（`remainder`：3/2 估商至多大二、加回至多两次，不变量检查），
  不用乘积。

### hgcd

- **精确 HGCD**（`hgcd`、`step`，GMP `mpn_hgcd`、`hgcd_step`，§4）：约化到两者都还在 s = ⌊n/2⌋ + 1 limb 之上（`subdiv` 的 s > 0：
  降到 s 以下就撤销）；高段递归的 M₁ 用 `adjust` 补低段 α_lo = u₁₁a_lo − u₀₁b_lo。点积写法用补 u₀₁' = Bᵐ − 1 − u₀₁：
  u₁₁a_lo + u₀₁'b_lo = (u₁₁a_lo − u₀₁b_lo) + b_lo(Bᵐ − 1)（§4"调整"，`adjust_dot`、`adjust_finish`）。
- **近似 HGCD**（`reduce`、`appr`、`apply`，GMP `mpn_hgcd_reduce`、`mpn_hgcd_appr`、`hgcd_matrix_apply`）：矩阵来自截断的副本，整体
  施加。若 α、β ≥ 0，A = m₀₀α + m₀₁β 给出 α ≤ A/m₀₀（β 同理），约化后的对小于 B^nn，环 B^c − 1 有 c ≥ nn + 1，所以环上的规范值
  就是它本身（`apply_finish`，全 1 规范成 0；不变量检查结果在 nn limb 内——不是完全检查，错得远的值可能在环上混叠）。
- **截断引理（L）。** M 非负、行列式 1、对角元 ≥ 1（初等矩阵之积都如此），(a; b) = M(α; β)，α、β ≥ 0。对 A = 2^p a + x、
  B' = 2^p b + y（0 ≤ x、y < 2^p，即 a、b 是 A、B' 的**精确**截断）：M⁻¹(A; B') = 2^p(α; β) + (m₁₁x − m₀₁y; m₀₀y − m₁₀x)，第一个分量
  ≥ 2^p(α − m₀₁)，第二个 ≥ 2^p(β − m₁₀)（x、y < 2^p）。又 a = m₀₀α + m₀₁β ≥ m₀₁β、b ≥ m₁₀α，所以 m₀₁ ≤ a/β、m₁₀ ≤ b/α。于是：
  αβ > max(a, b) ⇒ 整对约化后两个分量都 > 0；更强地，若 a、b < 2^n、α、β ≥ 2^t、n ≤ 2t − 1，则 α − m₀₁ > 2^t − 2^(n−t) ≥ 2^(t−1)，
  整对约化后两个分量都 > 2^(p+t−1)（截断只多丢一位）。下面三处都是它。
- **（1）头矩阵**（`core/gcd/head.hpp` `head_matrix`，GMP 6.3.0 `mpn_hgcd2` 逐行移植）。头是两数在同一移位下的顶 128 位（精确截断，
  `step` 的移位、`small.cpp` 的 `read52`），单位取头的末位。双字阶段每次提交后两个头都 ≥ 2·2⁶⁴：第一次减法、每个 q = 1、每个
  "余数仍 ≥ 2B"的 q + 1 都直接保证；余数 < 2B 时提交 q（不是 q + 1），约化后的值是余数加上另一个数，仍 ≥ 另一个数 ≥ 2·2⁶⁴；减后
  < 2B 时不提交（M 不变）。切到单字阶段时两个头都 < 2⁹⁶，右移 32 位后都 < 2⁶⁴、较小的 ≥ 2·2³²（它的高字 ≥ 2）；单字阶段的
  提交同理保持 ≥ 2^Stop，未动的一侧 ≥ 2³³，所以单字值都 ≥ 2³³（Stop = 33 或 44 都 ≥ 33）。
  - 只有双字阶段：α、β ≥ 2⁶⁵，αβ ≥ 2¹³⁰ > 2¹²⁸ > 头，(L) 给出整对非负；元素 ≤ 头/2⁶⁵ < 2⁶³。
  - 有单字阶段（M = M_d M_s，M_s 作用在双字结果的右移 32 位上，那是精确截断）：单字值 α_s、β_s ≥ 2³³ 且 < 2⁶⁴，s₀₁ < 2⁶⁴/2³³ = 2³¹，
    所以头单位下 α_h = 2³²α_s + (s₁₁x − s₀₁y) > 2³²(α_s − s₀₁) ≥ 2³²(2³³ − 2³¹) = 1.5·2⁶⁴，β_h 同理。整个 M 的元素：
    a_head = d₀₀α_d + d₀₁β_d ≥ 2³²(d₀₀a″ + d₀₁b″) ≥ 2³²(d₀₀s₀₁ + d₀₁s₁₁)β_s = 2³²m₀₁β_s，所以 m₀₁ < 2¹²⁸/(2³²·2³³) = 2⁶³，
    四个元素都 < 2⁶³。于是 α_h − m₀₁ > 1.5·2⁶⁴ − 2⁶³ = 2⁶⁴ > 0，(L) 给出整对非负。
  - 由此还有：约化后整对 ≥ 2^K·2⁶⁴（K 为头的移位）。`step` 在 n ≥ s + 2 个 limb 时 K + 64 ≥ 64s + 1；n = s + 1 时不移位（K = 64(s − 1)），
    所以两种情况约化后都 > s 个 limb——hgcd 的"约化到 s 之上"对头矩阵成立。元素 < 2⁶³ 正是 `rows_reduce52` 的前提
    （`SBN4_REQUIRE`）；两侧单字值都 ≥ 2⁴⁴ 时元素 < 2^(96−44) = 2⁵²，否则走它的标量路径。Stop = 33 与 GMP 6.3.0 的
    GMP_LIMB_BITS/2 + 1 相同（`head.hpp` 注释说 GMP 是 32，不对，代码与 GMP 一致）。商不一定是 Euclid 的完整商（GMP："M 不是真正
    最大的"），只影响约化多少，不影响非负和 gcd。
- **（2）HGCD 的两次递归**（`hgcd`，GMP `mpn_hgcd`；Möller 2008 §4 的结构）。n limb、s = ⌊n/2⌋ + 1。
  - 第一半：高 n₁ = n − ⌊n/2⌋ 个 limb（精确截断，p = ⌊n/2⌋）的 HGCD 把它们约到都 ≥ B^s₁，s₁ = ⌊n₁/2⌋ + 1；按位 64n₁ ≤ 2·64s₁ − 1，
    (L) 给出整对约化后 > 2^(64(p+s₁)−1)；n ≥ 4 时 p + s₁ ≥ s + 1，所以 ≥ 2^(64s+63) ≥ B^s，整对仍 > s 个 limb。`adjust` 算的就是
    这个精确值（并在每种构建里检查非负）。
  - 第二半：p₂ = 2s − n + 1，高 n₂ = 2n − 2s − 1 个 limb，s₂ = n − s，n₂ = 2s₂ − 1。(L)：整对约化后 > 2^(64(p₂+s₂)−1) = 2^(64s+63) ≥ B^s，
    即 > s 个 limb。这正是 p₂ 取 2s − n + 1 的原因。
  - 其间的 `step`（头矩阵见上；`subdiv` 在降到 s 以下时撤销）也保持 > s。所以整个 hgcd 的 M 对它的输入整对有效，约化后两个都 > s
    个 limb；外层（`reduce`、`gcd_execute`）再按 (L) 套上去。
- **（3）近似 HGCD**（`appr`，GMP `mpn_hgcd_appr`）。叶循环里：(i) 每一层的工作对是上一层**精确**约化之后的精确截断——`step` 在整个
  工作数组上精确约化，丢 limb 只是移动指针（a += p），被丢的 limb 以后不再参与；(ii) 最后的 extra_bits 用 `shift_down`（GMP
  `mpn_rshift`）把工作对整体左移 e 位（低位补的是它自己移出的位，不是被丢的 limb），即 2^e·W，精确，只让按 limb 计的 s 变成按位的
  目标 64s − e；(iii) 目标 t（位）按 GMP 的规则变：丢 p 个 limb 时 t ← t + 1 − 64p（e = 0 时 s 加一、e = 63，否则 e 减一）。
  - 归纳（从最深一层往上）：设第 j + 1 层的合成矩阵把它的工作对 W_{j+1} 约到 ≥ 2^(t_{j+1})（最深一层由 `step` 的 > s 保证，
    ≥ 2^(64s) ≥ 2^t），且 W_{j+1} 的位长 ≤ 2t_{j+1} − 1；则由 (L)，同一矩阵把 W_j 的精确约化 W_j′ 约到 ≥ 2^(64p + t_{j+1} − 1) = 2^(t_j)，
    也就是第 j 层（含本层矩阵）的合成矩阵把 W_j 约到 ≥ 2^(t_j)。
  - 位长条件在每次丢弃时成立：e = 0 时 p = 2s − n，丢后 n′ = 2n − 2s、t′ = 64(n − s) + 1，64n′ = 2t′ − 2 ≤ 2t′ − 1；e ≥ 1 时
    p = ⌊(128s − 64n − 2e)/64⌋，需要的 64(n − p) ≤ 2(64s − e + 1 − 64p) − 1 化成 64p ≤ 128s − 64n − 2e + 1，由 p 的取法成立。
    抬 s 的那一次只在两数在 s + 1 limb 以上都非零时做（目标变成 64s + 1 位，当前值已满足）。最后 n = 2 的头矩阵：此时 s ≤ 1、
    t ≤ 64，头约化后 ≥ 1.5·2⁶⁴ > 2^t。
  - 最上一层：`reduce` 复制的是整对的顶 c 个 limb（精确截断），appr 的目标是 64s₀ 位（s₀ = ⌊c/2⌋ + 1，64c ≤ 2·64s₀ − 1），
    再一次 (L)：整对约化后 ≥ 2^(64(p + s₀) − 1)，非负，`apply` 的 nn 界成立（它的不变量只查 nn limb 内，这里的论证补上完全性）。
    非叶的 appr：第一半同 (2)，第二半在 p = 2s − n + 1 的顶上调 appr（它自己的最上一层目标 64s₂，s₂ = n − s），(L) 给出
    > 2^(64(s+1)−1) > B^s。商是整对 Euclid 过程里的商（观察者按提交顺序看到它们），所以 Jacobi 和 gcdext 用的也是这一串。
- 乘积与点积：`mul_by_rule`；`spectrum_dot`（PQ16：准入为实测最坏误差 ≤ 0.125、和至多两倍 < 0.5，`pq16_dot_admits`；环上按折叠
  扫描，`pq16_dot_ring_admits`）；`ntt48_mac`（CRT 范围按两倍项数）。PQ16 的乘积和点积是最坏情况经验正确，大尺寸 GCD 继承它。

### gcdext

g = x a + y b，规范同 `mpz_gcdext`：|x| ≤ b/(2g)，|y| ≤ a/(2g)；a = b 时 x = 0、y = 1；b = 2g 时 x = 1，a = 2g 时 y = 1；一边为零时
g 是另一边、其系数 1。

- **恒等式。** A = a − q b（a 较长）：若 g = x A + y'b，则 y = y' − q x（`gcdext_execute`：x = σX，y = −σ(Y + qX)）。外层每步的矩阵
  留在帧里（`keep`）；收尾 Lehmer（`gcdext_lehmer`，头矩阵同时作用于值行和余因子行）给 g = u α + v β，v = (g − u α)/β 是精确除法
  （`compute_v`，整除由恒等式保证）。行再逆着矩阵回传（`row_back`、`column_update`）：(x, y) = σ(X, −Y)，X、Y ≥ 0，乘
  M⁻¹ = (u₁₁ −u₀₁; −u₁₀ u₀₀) 得 (X, Y) ← (X u₁₁ + Y u₁₀, X u₀₁ + Y u₀₀)，形式保持、量级相加。a = b 取两行中 |x| 较小的
  （`gcdext_pair` 末尾）；一字 `gcdext_1`（GMP）。
- **界。** 设从输入 (a, b) 到找到 g 时那一对的全部约化合成为 M（各步都是 #hgcd 的有效约化，非负、行列式 1），找到 g 的时刻
  有三种（`subdiv` 及 GMP `gcdext_hook::found`、`gcdext_lehmer` 末尾逐行沿用）：(i) 一对是 (g, qg)，q ≥ 2——除法余数为零（减过一次之后
  再除，总商 ≥ 2），或减一次后两数相等（原来是 (g, 2g)）；报的是值为 g 的那一行；(ii) 一对是 (g, g)（`subdiv` 开头相等，`unit = −1`），
  取两行里 |x| 较小的。记 (a; b) = M(α; β)，g 的那一行是 M⁻¹ 的行：情形 (i) 取 (α, β) = (g, qg)，x = m₁₁、y = −m₀₁；
  由 b = m₁₀g + m₁₁qg ≥ m₁₁qg 得 |x| ≤ b/(qg) ≤ b/(2g)，由 a ≥ m₀₁qg 得 |y| ≤ a/(2g)（另一方向对称）。情形 (ii)：两行是 (m₁₁, −m₀₁) 与
  (−m₁₀, m₀₀)，m₁₀ + m₁₁ = b/g、m₀₀ + m₀₁ = a/g；取 |x| 较小的一行，比如 m₁₁ ≤ m₁₀，则 |x| ≤ b/(2g)，而 m₀₀m₁₁ = 1 + m₀₁m₁₀
  ≥ 1 + m₀₁m₁₁（m₁₁ ≥ 1，否则行列式为 −m₀₁m₁₀ ≤ 0）给出 m₀₀ > m₀₁，|y| = m₀₁ < a/(2g)。M = I 时就是 a = b：x = 0、y = 1。
  `gcdext_pair` 把外层的矩阵逆着施加到收尾 Lehmer 的行上（`row_back`），收尾行自己用 `compute_v` 的精确除法补 v，所以算出的
  (x, y) 就是这个 M⁻¹ 的行（恒等式），界成立；界加恒等式使 (x, y) 唯一（tie 规则见上），`gcdext_gate` 逐例核对。

### jacobi

(a/n)，n 正奇数，a 带符号位，结果 ∈ {−1, 0, 1}，(a/1) = 1。

- **预处理**（`jacobi_one`、`jacobi_execute`）：(−1/n) = −1 ⇔ n ≡ 3 (mod 4)；(2/n) = −1 ⇔ n ≡ 3, 5 (mod 8)；奇 a' 的互反律
  (a'/n) = (n/a')(−1)^[a' ≡ n ≡ 3 (mod 4)]；((a mod n)/n) = (a/n)；(0/n) = [n = 1]。长数对奇字：(a/d) = (−1/d)(c/d)，B = (2³²)² 是平方
  （`odd_residue` 的注释，`reduced_symbol`）。字终端是 GMP `jacobi_2`（`core/gcd/jacobi.hpp`）。
- **簿记**（Möller 的商方向自动机，`jacobi_state::transition`，表 `jacobi_transitions`）：状态 = 符号奇偶、两数 mod 4、上一步方向；
  每个提交的商按序喂入（`subdiv` 在撤销之后才报商；找到 g 时先报最后的商，g ≠ 1 给 0，`jacobi_hook`）。mod 4 由 a − q b 精确更新，
  不读截断前缀的低位（§6）。整对的每个中间对非负：它等于剩余因子之积（非负）乘最终的非负对。
- **转移函数**（`jacobi_state::transition`，Möller arXiv:1907.07795 的自动机；下面直接由互反律推出）。不变式：原符号 =
  (−1)^e (x/y)，y 是"上一步的减数"（d = 1 即 a −= qb 时是 b，d = 0 时是 a）若它是奇数，否则是另一个，x 是另一个
  （`numerator_is_a` 正是这条规则：上一步 d = 1 时 a 是分子 ⇔ b 奇）。gcd > 1 时最后报 0，与 e 无关，所以只需在 gcd = 1（两数不同为偶）
  时成立。初始 d = 1、b = n 奇，符号 (a/n) ✓。看一步 a ← a′ = a − qb（d = 1；d = 0 对称），q ≥ 0、a′ ≥ 0（#hgcd 的有效性），q 不必是
  Euclid 的完整商：
  1. b 奇：新分母 b，(a′/b) = (a/b)（分子模 b 的周期）。若上一步 d = 1，旧符号就是 (a/b)，不变；若上一步 d = 0 且 a 奇，旧符号是
     (b/a) = (a/b)(−1)^((a−1)(b−1)/4)（互反律）——代码在"换向且两数皆奇"时乘这一项；若 a 偶，旧分母已是 b，不变。
  2. b 偶（于是 a 奇，旧、新分母都是 a、a′）：写 b = 2^k b′，b′ 奇。(b/a′)/(b/a) = [(2/a′)(2/a)]^k·(−1)^((b′−1)/2·(a′−a)/2)，
     因为 (b′/a′) = (a′/b′)(−1)^(…) 且 (a′/b′) = (a/b′)（b′ | b）。k ≥ 2 时 a′ ≡ a (mod 8) 或差 4，[(2/a′)(2/a)]^k = 1，且 (a′ − a)/2 =
     −qb/2 为偶：不变（代码在 b ≡ 0 (mod 4) 时不动）。k = 1：(2/a′)(2/a) = (−1)^((a′² − a²)/8)，a′ − a = −2c，c = qb′，指数 = c(a − c)/2；
     q 偶（q = 2u）时合计 ≡ u，q 奇时合计 ≡ (a − q)/2；代码的 q(a − 1)/2 + q(q − 1)/2 在两种情形分别 ≡ u 与 ≡ (a − 1)/2 + (q − 1)/2
     ≡ (a − q)/2（mod 2），相同。这一项只依赖 a mod 4、q mod 4，所以表按 q & 3 索引是精确的；a mod 4 由 a − qb 精确更新。
  3. 找到 g = 1 时一对是 (1, 0)、(0, 1) 或 (1, 1)，按规则分母是奇的那个 1，符号 (0/1) = (1/1) = 1，结果 (−1)^e（`jacobi_hook`）。
  商按提交的顺序喂入（头矩阵的观察者、`subdiv` 撤销后的商、近似 HGCD 的商），它们合成的正是作用在整对上的 M，所以状态与对整对逐步
  做同样的减法相同；初值的 mod 4 来自整对，不来自截断的头。§6 记的"矩阵 mod 4/8 不够"说的是只看合成矩阵会丢掉中间的分母选择。

### 谁检查实现

`gcd_leaf_gate`：头矩阵行列式 1、约化后非负、观察到的商重建 M；行更新对标量参照（0/全 1 进位链）；小 GCD 和 Jacobi 对
`tests/support/oracle` 的二进制参照（不与库共享代码）。`gcd_gate`、`gcdext_gate`、`jacobi_gate`：强制小切换点下的 HGCD、点积、近似
HGCD 对参照；1024 limb 以上已知 g、Fibonacci、长商、乘性 (ab/n) = (a/n)(b/n)；gcdext 核对恒等式与规范界；团队等于单 rank。
`dot_gate`：PQ16、NTT48 点积与环点积对两次乘积相加。乘积、除法各自的门禁。

## radix

入口 `sbn4::format`、`sbn4::parse`（`src/api/radix.hpp`，计划层 `src/plan/radix.{hpp,cpp}`，设计 `docs/design/radix.md`）。X = M·2^e，基数 b = 2^t·o（o 奇），B = 2⁶⁴，P(m) = o^(64m)。乘积、中间积、fp 除法和整数除法的保证是前提（见 #products）。

### contract

- format EXACT：整数区是 ⌊X⌋（64 的倍数位，含前导零）；小数区是 ⌊frac(X)·b^D⌋ 的 D 位（截断）。
- format ENCLOSED（e ≤ 0）：X 是未知实数 v ∈ [X, X + 2^e) 在末位的下取整；返回的 c = `result.fraction_digits` 位对每个 v 都等于 ⌊frac(v)·b^c⌋，c 可以少于请求。整数区对每个 v 成立：X 在 2^e 的格点上，X + 2^e ≤ ⌊X⌋ + 1。
- parse：M = ⌊value·2^bits⌋，精确；有非法字节时报告第一个的位置（M 未定义）。
- 除 ENCLOSED 的位数外都是精确整数，没有误差界。

### exact（不做近似的方法）

- 2 的幂基数（`format_bits`、`parse_bits_range`）：数字就是 M 的 t 位一段，⌊·⌋ 就是丢掉低位。ENCLOSED 时 D ≤ fb/t（`parts_of`）：tD ≤ fb 且 v < X + 2^(−fb)，所以 ⌊v·2^(tD)⌋ = ⌊X·2^(tD)⌋。
- 直接方法（§6，`plan/radix_small.cpp`）：整数反复除以 b^K（`core::divword::div_2by1`，规范化除数的 Möller–Granlund 一步，商和余数精确）；小数反复乘 b^K，溢出的字就是接下来的 K 位，⌊y·b^K/B^n⌋ 和 y·b^K mod B^n 都精确。
- 十进制小内核（`core/radix/decimal.hpp`、`avx512/decimal_{tiny,words}.hpp`）：读小数从右往左 a ← ⌊(h·B^n + a)/10^k⌋，因为 ⌊(m + ⌊x⌋)/c⌋ = ⌊(m + x)/c⌋（m、c 为整数），结果是 ⌊0.d·B^n⌋；整数位长的估计由 static_assert 对 128 个位长区间穷举；逐位提取用 Lemire 的偏置倒数恒等式，只有注释里的引文。
- 串行叶 `serial_fraction_emit`（`avx512/leaf_serial.hpp`）：每轮 D·V_{j−1} = w_j·B^N + V_j 精确成立（D = b^q < 2⁵⁰，V_j 是 2⁵¹ 进制冗余数字，每位 < 2⁵²，0 ≤ V_j < 2B^N）。最后从右往左规范：进入第 j 个字的进位是 c_j = ⌊V_j/B^N⌋ ∈ {0, 1}；c_j = 1 时 w_j·B^N ≤ D·V_{j−1} − B^N < (2D − 1)·B^N，所以总有 w_j + c_j ≤ 2D − 1，减一次 D 就规范。最高位进位为 0（⌊y·D^R⌋ < D^R，`SBN4_INVARIANT` "serial fraction leading carry"）。源码只有两行注释，这一段是本文补的。

### parse（§4，`plan/radix_parse.cpp`）

- 叶 `parse_integer_blocks`（`avx512/leaf.cpp`）：数字 → b^8 进制的字 → 与 b^(8j) 的 52 位分段做 IFMA 点积，循环传播进位直到没有进位，是整数恒等式。**列和不溢出**（基数 3..63 的非 2 的幂；2 的幂走位方法）：
  1. 字：`maddubs` 得对 d₀b + d₁ < b² ≤ 63² < 2¹⁵（不饱和），`madd` 得四位 < b⁴ < 2²⁴（int32），再 (高四位)·b⁴ + (低四位) < b⁸ ≤ 63⁸ < 2⁴⁸。
     非法字节只置 `bad`（M 未定义），字节值 ≤ 255 时对 ≤ 255·64 + 255 < 2¹⁵，也不饱和。
  2. 一块至多 128 位 = 16 个字（`SBN4_REQUIRE` 的 block_digits ≤ 128），值 = Σ_j w_{15−j}·b^(8j)；`assemble_integer` 对 j = 1..groups−1
     做 w·c 的 IFMA（w < 2⁴⁸ < 2⁵²，c 是 b^(8j) 的 52 位段 < 2⁵²），lo52 < 2⁵² 加到本列、hi52 = ⌊wc/2⁵²⌋ < 2⁴⁸ 加到上一列。
  3. 一列（lane）：lo 至多 15 项、< 15·2⁵²，lane 0 另加 w₁₅ < 2⁴⁸；下一列移上来的 hi 至多 15 项、< 15·2⁴⁸。合计 < 15·2⁵² + 16·2⁴⁸ = 2⁵⁶。
     进位 value >> 52 < 2⁴，之后每轮 value < 2⁵² + 2⁴，进位 ≤ 1，循环在进位全零时停（值有限，每轮最高的非零进位上移一列）。
     所以每列 < 2⁵⁶ < 2⁶⁴，与基数无关；顶列移出的进位在 N = 1 时累加到 `overflow`，同样精确。
  4. 短块（length ≤ `word_bases[b].digits`）在一个 u64 里做 Horner，表的定义保证 b^length ≤ 2⁶⁴。
  门禁的全 b−1 输入（列和最大）照旧检查。
- 树 `node`：X = H·b^(64·2^k) + L = (H·P(2^k))·2^(64t·2^k) + L，左移整数个 limb，再做一次带进位的加法。X < b^count，所以高位为零；这一点和进位由两处 `SBN4_INVARIANT` 检查（所有构建都开）。o^64、o^128 是编译期逐次乘 o 的表（`radix_powers.cpp` `make_seeds`），其余幂是平方和乘积，精确。
- 小数部分（`radix_parse_fraction`、`fraction_run`）：⌊(I + F/b^f)·2^bits⌋ = I·2^bits + ⌊F·2^bits/b^f⌋ = I·2^bits + ⌊(F + b^f)·2^(bits−tf)/o^f⌋ − 2^bits。bits < tf 时先右移，用的是 ⌊⌊x/m⌋/n⌋ = ⌊x/(mn)⌋。商来自 `fdiv_residue(…, residue_want::quotient)`，是精确的 ⌊A/o^f⌋（见 #div）。加 b^f 只是为了让被除数的长度只取两个值，报价因此精确；商落在 [2^bits, 2^(bits+1)) 由不变式检查。

### tree（format 的缩放余数树，§3.2–3.4，`plan/radix_format.cpp`）

- 节点取 L(n) = `node_limbs` 个 limb，满足 B^L(n) ≥ b^(64n+8)·2^16（g = 16）。`power_bits` 是 ⌈log₂ b^(64n+8)⌉ 的上界。log₂ b 的表由 `tools/gen_radix_bounds.py` 生成：在 100 位和 200 位精度下各算一次，两者必须一致，且离整数至少 2^(−100)；构建时跑 `--check`。
- 右子（`node`）：一次 `mulmid(a, P(n_l))`。误差来自三处：丢掉的低 limb 在 (−1, 0]；mulmid 的 c ∈ [−1, 1]，按路由见 `mulmid-error.md`；截掉的保护 limb 在 (−1, 0]。合计在 (−2, 1/B) 个 B^(−L_r) 内。左子是父的高 L(n_l) 个 limb，即截断。以节点自己的末位为单位，每层的误差至多增加 2^(1−g)，深度 ≤ 40（§3.3；`max_fragments` = 2^34 时更浅），所以到叶时 |误差| < 41·2^(1−g) < 2^(−9)。
- 叶组（`emit_fraction_block_tree`，`avx512/leaf_tree.hpp`，§3.7）：组内 F ≤ 16 个片段，64F+8 位串 G，相对组的输入 y：
  G ≡ T − c（mod b^(64F+8)），T = ⌊y·b^(64F+8)⌋，c ∈ {0, 1}——**除非**组内接缝的不变量终止进程（见第 4 条）。
  1. **每个节点只往下错。** 根是输入本身；左子取父的高 `precision[left]` 个 52 位数字（截断）；右子（`block_product`）是父 × b^(64·left)
     的 [lo, n) 列，只算 first = lo − 2 以上的列（两列保护）。每列至多 64 项（`power` 的 begin..end），lo52 和 hi52 各 < 2⁵²，所以列和
     < 128·2⁵²，被省掉的低列的值 < 129·2^(52·first) < 2^(52·lo)，只会让窗口少 1（截断再少 < 1）；终端取顶 `precision[1]` 个数字后
     做 9 轮 ×b⁸ 的精确进位链（`block_terminal`），输出 ⌊Y·b⁷²⌋。累加器 < 2⁵⁹，不溢出。所有误差同号（算出的 ≤ 真值）。
  2. **大小。** `precision[f]` = ⌈(⌊(q+1)(64f+8)/2⁵⁶⌋ + 2 + 16 + 51)/52⌉，q 是 log₂b 的下界表，所以 52·precision[f] ≥ (64f+8)log₂b + 17：
     在一个节点自己的末位单位 b^−(64f+8) 下，截断到它的精度差 < 2⁻¹⁷，窗口差 < 2·2⁻¹⁷。父的误差换到右子的单位不变（乘 b^(64·left)
     正好是换单位），换到左子的单位只变小。片段 ≤ 16，每条路径至多 4 次切分，加终端一次截断：每个终端相对它的真值
     ỹᵢ = frac(y·b^(64i)) 的误差 < 4·2⁻¹⁶ + 2⁻¹⁷ < 1 个 b⁻⁷² 单位，所以 Vᵢ ≡ Tᵢ − cᵢ（mod b⁷²），Tᵢ = ⌊ỹᵢb⁷²⌋，cᵢ ∈ {0, 1}
     （ỹᵢ 小于误差时算出的值在模 1 下回绕，Vᵢ = b⁷² − 1，仍是 Tᵢ − 1 mod b⁷²）。
  3. **组内接缝**（从右往左；规则：右片段的首字 next ∈ {o, o+1 mod b⁸}，否则终止；o = b⁸ − 1、next = 0 时左片段加一）。
     归纳：片段 i+1 起的后缀已是 S = Tsuf_{i+1} − c′，c′ ∈ {0, 1}。真重叠字 x = Tᵢ mod b⁸ = Tsuf_{i+1} 的首字；next = x，除非 c′ = 1 且
     x 之后的真数字全为 0（借位穿过整个后缀），那时 next = x − 1。左片段 o = x − cᵢ（mod b⁸），它的 64 位 = 真值减去
     [cᵢ = 1 且 x = 0]。逐一检查：cᵢ = 0、next = x：不动，得 Tsuf_i − c′。cᵢ = 1、next = x：x ≠ 0 时 next = o + 1 不进位，左片段本来就对；
     x = 0 时 o = b⁸ − 1、next = 0，加一把借位还回去。cᵢ = 1、next = x − 1：next = o，不动；x ≠ 0 时得 Tsuf_i − 1，x = 0 时后缀
     （真值全 0）回绕成全 b−1、左片段少 1，拼起来正好是 Tsuf_i − 1。所以只要规则不终止，每步都保持"精确或少 1"，归纳到 i = 0
     就是 G ≡ T − c。
  4. **cᵢ = 0、next = x − 1（2026-11-07 补进规则）：** 左片段精确，后缀带着穿过 x 之后全 0 真数字的借位，next = o − 1（mod b⁸）。拼接后左边 64 位精确、后缀少 1：x ≠ 0 时借位停在重叠字里，左片段不动，得 Tsuf_i − 1；x = 0 时 next = b⁸ − 1、借位越过重叠字，从左片段借 1（左片段全 0 时借位继续穿过，下一道接缝看到的正是借过之后的首字，同样落在这一支），仍得 Tsuf_i − 1。三种关系 next − o ∈ {−1, 0, 1} 分别对应 (cᵢ, 穿透借位) = (0, 1)、(0, 0) 或 (1, 1)、(1, 0)，互不重叠（b⁸ ≥ 3⁸），所以规则只在算出的串不满足"精确或少 1"时终止，而那不会发生。原来的规则缺这一支，这时 `SBN4_INVARIANT` "block tree seam" 终止进程（不给错结果）；radix_leaf_gate 的接缝构造（每条接缝之后到组末的真数字全为 0、值比 b 进点高 2 个以内的末位单位，再加几个）在旧规则上 156 万个、新规则上 52 万个都没走到这一支，它很少见，但不再靠运气。
- 因此每组算出的串满足 V = T + δ，T = ⌊真值·b^(64n+8)⌋，δ ∈ [−2, 1]：两次取整之差 ≤ 1，再减去叶的 0 或 1。
- 双侧接缝（`radix_seam_carry`，§3.4）：o ≡ F + δ (mod b^8)，且 |δ| < b^8/2，所以 δ = ((o − F + b^8/2) mod b^8) − b^8/2。由 V = T + δ 得组内 64n 位 D = D_T + ⌊(F + δ)/b^8⌋ (mod b^(64n))，减掉这一项就是真值。前提是右邻组的首字 F 已经精确：从右往左一遍，归纳成立。δ ∉ [−2, 1] 时 `SBN4_INVARIANT` 终止进程。

### certify（EXACT 与整数，§3.5–3.6）

- EXACT 小数（`tree_digits`、`exact_guard`）：最右组的保护字 g ∈ [2, b^8−3] 时，真保护字 g − δ ∈ [g−1, g+2]，不回绕，数字已经精确。否则用 y 与 P(F) 的低段乘积（`mullo`）算出精确的保护字 ⌊frac(f·b^(64F))·b^8⌋，再用同一条接缝规则修正；f·b^(64F) 为整数时，精确保护字是 0。修正后 64F 位全精确，前 D 位就是 ⌊f·b^D⌋（截断可以复合）。设计 §3.6 已按代码改写（2026-11-07）：直接算精确保护字，不再是 v3 的“J mod 2⁶⁴ 与 S 比较”。
- 整数（`radix_format_int`、`int_root_run`，§3.5）：根 y ≈ (a + 3/4)/b^(64F) 有两种算法：一次 fp 除法，被除数 4(a + b^(64F)) + 3，leps 取到根的末 limb，依据 `fp-div.md` / `fp-large.md` 的 |z − a/b| < 2^leps，丢掉保护 limb 后误差在 (−2, 1) 个 B^(−L) 内；十进制 F ≤ 40 时改用乘法，乘以生成的 R_F = ⌊B^E/5^(64F)⌋（`gen_radix_recip.py`，`--check`），误差在真值下方 2 个单位内。真保护字是 ⌊3b^8/4⌋，离 0 和 b^8 都超过 2，所以最右组不需要裁决，64F 位就是 a。串行路线（`radix_format_int_serial`）：|y − (a + 3/4)/b^(64F)| < 2B^(−L) < b^(−64F)/4，所以 ⌊y·b^(64F)⌋ = a。

### enclosed（§3.6，`radix_enclosed_digits`）

- 查询把 D 限到 2^e·b^(D+8) < 1/4（`parts_of`：`fraction_digit_capacity(fb − 2) − 8`，用的是对数的下界）。于是对每个 v，⌊v·b^(D+8)⌋ − ⌊X·b^(D+8)⌋ ∈ {0, 1}。
- 若算出的 D+8 位 S 满足 ⌊v·b^(D+8)⌋ − S ∈ [−1, h]（h = 2；D = 64F 时 h = 3），则 D 位之后 8 位的 γ ∈ [1, b^8−1−h] 时 D 位不变。γ = 0 时可能是前驱，γ > b^8−1−h 时可能是后继，这时只返回与它的公共前缀，即去掉结尾一串 0 或 b−1 以及它前面的一位。D 位全 0 时没有前驱（v ≥ ⌊v⌋），全 b−1 时没有后继（v < ⌊X⌋ + 1）。
- 两种模式都认证最右组（2026-11-07 起；之前 ENCLOSED 不认证，`tree_digits` 的 settle = false，§3.4 的归纳没有起点，两组及以上
  时既没有论证"接缝不变式不触发"，也没有论证"整串不在顶端回绕"）。认证与 EXACT 相同：最右组的保护字 g ∈ [2, b⁸−3] 时真保护字
  g − δ 不回绕，组内数字已精确；否则用精确保护字（`exact_guard`）按接缝规则修正，修正是模 b^(64n) 的，所以算低了一个而回绕成
  全 b−1 的组也被改回。于是最右组首字精确，§3.4 从右往左归纳，每组精确，整串就是 ⌊frac(X)·b^(64F)⌋，没有顶端回绕的问题。
  返回的保护字是认证后的（裁决过的就是精确保护字，否则与它差 [−1, 2]）。
- 于是 S − T(X) ∈ [−2, 1] 只来自保护字（D = 64F 时）或为 0，上面的 [−1, h] 成立：⌊v·b^(D+8)⌋ − ⌊X·b^(D+8)⌋ ∈ {0, 1}，
  再加 T − S ∈ [−1, 2]，D = 64F 时 h = 3，D < 64F 时截断至多一位，h = 2。`radix_gate` 在一组（到 640 位）和多组（4000、20000
  位，约 1200、6000 位十进制）的数字边界两侧、以及 X 离 0 或 1 只有几个单位（D = 64F）时，对区间两端的精确值核对。

### products

树、幂和根里的乘积、中间积、平方、fp 除法和整数除法，只依赖各自入口声明的结果（mul/sqr：`exact-integer.md#ntt`；mulmid：`mulmid-error.md`；fp div：`fp-div.md`、`fp-large.md`；div：#div）。经过 PQ16 的路由（包括存谱）继承 PQ16 的最坏情况经验保证（`pq16-envelope.md`）。多线程（§8）只改变计算由哪些 rank 承担，结果经认证后逐字节相同。

谁检查实现：
- `radix_leaf_gate`：所有非 2 的幂的基数 3..63，对照本文件内的标量 / u128 参照。块叶的结果精确或少 1，串行叶逐位精确，十进制小内核、位编解码和字基数也都检查。
- `radix_parse_gate`：2000 位以内对照 Horner，更大时模两个随机 61 位素数比较。定点部分在 600 位以内用 u128 循环，更大时检查 N·2^bits − M·b^f ∈ [0, b^f)。
- `radix_format_gate`：30000 位以内对照逐位提取，更大时用回读界检查。用合成输入检查接缝规则 δ ∈ [−2, 1]，输入包括终止小数 ±1 单位。整数在 2000 limb 以内对照反复除法，更大时检查往返。2、3、4 个 rank 的结果与单线程逐字节相同。
- `radix_gate`：对公共入口，11 种基数，EXACT 和 parse 对照 gate 自己的 limb 循环。ENCLOSED 检查区间两端，并用合成输入检查 `radix_enclosed_digits`；边界构造从一组（约 190 位）到多组（约 6000 位），以及 X 离 0、1 几个单位的情形。
- 另有 `prepared_gate`、`alias_gate`、`limits_gate`（201–203），以及上游的 `mulmid_gate`、`mul_gate`、`fp_div_gate`、`fp_div_large_gate`、`div_gate`、`pq16_gate`。

## sieve

两种筛都是字长整数上的精确算法，没有近似、阈值或随机选择；正确性就是下面的恒等式。设计见 `docs/design/sieve.md` 第 2、4、5 节。

### primes

`prime_sieve_count` 返回 [a, b) 中素数的个数，`prime_sieve_generate` 按递增顺序写出其中前 cap 个并返回总数（`src/nt/prime_sieve.hpp`）；b > 2⁶⁴ − 1 − 2³⁴ 时查询报 `prime_sieve_end`。实现 `src/nt/prime_sieve.cpp`。

- **表示。** 段的低端 low 是 30 的倍数，字节 i 的位 b 代表 low + 30i + W[b]，W = 7, 11, 13, 17, 19, 23, 29, 31：恰好是与 30 互素的数。2、3、5 和预筛的 7..163 由 `small_in` 补回（它们会被自己的模式清掉）；计数和输出里不会重复。
- **不变式。** 设 n ≥ 167 与 30 互素。n 是合数 ⇔ 它的最小素因子 q 满足 7 ≤ q ≤ √n。
  - q ≤ 163：预筛模式的位定义为"不被组内任何素数整除"（`tools/nt/gen_sieve_wheel.py` 的 `presieve_tables`），周期 ∏组 个字节；段内从下标 (low/30) mod 周期 读起（`presieve`），所以 n 被清掉。
  - q ≥ 167：q ≤ √n ≤ isqrt(to − 1)，所以 q 在筛素数源里；n = q·m，m ≥ q，m 的素因子都 ≥ q，所以 m 与 210 互素。q 在 q² < high 的第一段加入（`sieve_range` 的循环），起点 start = max(q², low + 7) ≤ n，第一个乘数是 ⌈start/q⌉ 之后第一个与 30（小、中素数）或 210（大素数）互素的数，之后逐个走过同样互素的乘数（`erat::add`、`small_cross`、`wheel210`），所以 n 被清掉。
  - 反过来，被清的只有 p·m（p ≥ 167，m ≥ p）和组内素数的倍数，所以 ≥ 167 的素数保留。清位是按位与，次数和先后无关。
- **轮子表。** p = 30s + r，m = 30t + M_j：(30s + r)(30t + M_j) − 7 = 30(sm + rt) + (r·M_j − 7)，所以字节号 = sm + rt + ⌊(r·M_j − 7)/30⌋，相邻乘数的字节差是 gap·s + 常数。表由生成器按这条算术推出，生成时再用 7..4000 的素数和直接相乘逐项核对（`verify`）；构建前 `--check` 保证 `src/nt/gen/sieve_wheel.hpp` 不陈旧。
- **段与段。** 小、中素数保存 (i, j)，`small_cross` 退出时 i 减去段长；大素数放进下一次命中所在段的桶，段号 = base + (next >> log₂ bytes)（有大素数时段长是 2 的幂，`layout`），在那一段取出（`src/nt/buckets.hpp`）。环的大小：wheel 210 的最大间隔是 10，下一次命中至多 10p 个数之后，ring_slots ≥ (10·sqrt_b/30 + 2 + bytes)/bytes + 2（`layout` 的注释），所以未来的段不会共用一个槽；最后一段之后的命中进 sink，不再取出。
- **边界与 rank。** 每个 rank 从 ⌊(first − 7)/30⌋·30 起筛自己的 [from, to)，`count_bits` 清掉 [from, to) 以外的位（只可能在首、末两个字节），所以各 rank 的计数相加与 rank 数无关。输出按段、字、位的顺序就是数值顺序。
- **筛素数源。** [167, sqrt_to] 的素数由同一种段筛给出，它自己的筛素数（≤ isqrt(sqrt_to)）来自朴素的奇数筛（`source`）：同一不变式递归成立。表的容量用 Rosser–Schoenfeld 的 π(x) < 1.25506 x / ln x（`prime_count_upper`，加 16 的余量）。
- **溢出。** m·p < start + p，与 210（小、中素数：30）互素的下一个乘数至多在 m 之后 9（5）个（互素剩余类的最大间隔是 10、6），所以
  第一个倍数 q < start + 10p（start + 6p），也就在环的覆盖之内（`layout` 按 10p 算）。小、中素数 p ≤ 3·bytes ≤ 3·2²⁰，
  q < stop + 2²⁵ < 2⁶⁴（查询界 stop ≤ 2⁶⁴ − 1 − 2³⁴）。大素数在区间顶端时 10p 可以超过 2³⁴（p > 1.7·10⁹），(m + d)·p 回绕到
  start 以下；这样的倍数在区间之外，`erat::add` 把它和 q ≥ stop 的一样送进 sink（q < start 即回绕，2026-11-07 起显式判断；之前
  的注释写 11p 且说不会回绕，结论不对，但回绕后字节号按模 2⁶⁴ 仍是真值、落进最后一段之后的槽，同样不会再取出）。`primes_gate`
  的扩展层在区间末端（2⁶⁴ − 2³⁴）、其下、2⁶³、2⁶⁰ 的窗口对确定性 Miller–Rabin 核对。

### poly

对 k ∈ [k0, k1) 的每一项、每个形式 fᵢ（次数 1–4，系数互素）：记录里列出 ≤ form_boundᵢ 且整除 fᵢ(k) 的互不相同的素数 ℓ 和准确的指数 v_ℓ(fᵢ(k))，余因子 = fᵢ(k) / ∏ ℓ^v_ℓ；完全分解（bound = 0 或 ≥ isqrt(最大值)）时余因子是 1 或素数，否则只保证它没有 ≤ bound 的素因子（`src/nt/poly_sieve.hpp`）。实现 `src/nt/poly_sieve.cpp`、`src/nt/word.cpp`。

- **值精确。** 查询要求 Σ|cᵢ|(k1 − 1)ⁱ < 2⁶⁴、在区间一端的 Taylor 系数除常数项外同号非负（于是单调，最值在端点）、最小值 ≥ 1（`magnitude_ok`、`monotone`）。所以每个值在 [1, 2⁶⁴)，模 2⁶⁴ 的 Horner 和向前差分（`poly_cursor_next`，模 2⁶⁴ 是环同态）给出的就是值本身。
- **根完整、互不相同。** 系数互素 ⇒ 对每个素数 ℓ，f mod ℓ ≠ 0，至多 deg 个根。`poly_roots_mod` 先去掉被 ℓ 整除的首项（ℓ | 首项系数时次数降低，降到常数就无根），然后：一次用逆元；ℓ < 128 逐点代入；二次（ℓ 奇）用求根公式，判别式的平方根用 Atkin/Tonelli–Shanks 并验平方，判别式 ≡ 0 时重根只列一次；三、四次先取 g = gcd(f, x^ℓ − x)（GF(ℓ) 上 x^ℓ − x = ∏(x − a)，所以 g 是不同一次因子之积，重根和 ℓ | 判别式都不影响），再用 gcd(g, (x + a)^((ℓ−1)/2) − 1)，a = 1, 2, … 依次拆分。全程确定性，无随机。
  - **拆分的终止。** `field::split` 只在 ℓ ≥ 128（奇）、g 是 ≥ 2 个互不相同一次因子之积时循环。取 g 的两根 r₁ ≠ r₂。
    h_a = (x + a)^((ℓ−1)/2) − 1 在 rᵢ 处的值是 χ(a + rᵢ) − 1（χ 为 Legendre 符号，χ(0) = 0），所以 rᵢ 是 gcd(g, h_a) 的根 ⇔ a + rᵢ 是
    非零平方剩余。χ((a + r₁)(a + r₂)) = −1 时恰有一个是剩余：gcd 含 r₁、r₂ 之一，是 g 的真因子（0 < deg < deg g），递归。
    对 x² + (r₁ + r₂)x + r₁r₂（判别式 (r₁ − r₂)² ≠ 0）有 Σ_{a∈F_ℓ} χ((a + r₁)(a + r₂)) = −1；两个 a 使乘积为 0，其余 ℓ − 2 个里
    N₊ + N₋ = ℓ − 2、N₊ − N₋ = −1，所以 N₋ = (ℓ − 1)/2 个 a 把它们分开。循环依次试 a = 1, 2, …（取模 ℓ），前 ℓ 次覆盖整个 F_ℓ，
    所以至多 ℓ 次一定拆开，确定性、无随机。h ≡ 0（mod g）的 `continue` 不会挡住它们（那要求所有根都是 −a）。
- **命中恰好一次。** ℓ | f(k) ⇔ k mod ℓ 是根。每个（ℓ，根）的等差数列从 (r − from) mod ℓ 起、步长 ℓ，跨块接着走（小素数的 `next[]`；大素数进下一次命中所在块的桶，超出区间进 sink）；根互不相同 ⇒ 数列不相交 ⇒ 每个（项，形式，ℓ）恰好命中一次。2 总在小素数里（桶里的命中用奇数的逆元）。
- **质数幂不用 Hensel。** 命中时乘 ℓ 的 2-adic 逆元是精确除法（ℓ | x），再用 `divides`（q·ℓ < 2⁶⁴ ⇔ ℓ | x，`word.hpp` 的注释）一直除到不整除，指数就是 v_ℓ；ℓ = 2 用 ctz。不同素数的除法可交换，ℓ 命中时余数仍被 ℓ 整除，所以最后余因子 = f(k) / ∏_{ℓ ≤ fb} ℓ^v_ℓ。（设计文档第 2 节"质数幂的根（Hensel 提升）"是早先的规划，第 5 节和代码不做提升。）
- **余因子。** 它没有 ≤ fb 的素因子。完全分解时 fb = isqrt(最大值)：余因子若是合数则 ≥ (fb + 1)² > 最大值，矛盾，所以是 1 或素数（头文件的注释）。
- **容量。** 槽数 cap 取"前 m 个素数之积 ≤ 最大值、且第 m 个 ≤ fb"的最大 m（`omega_cap`）。值 v ≤ 最大值若有 t 个互不相同、≤ fb
  的素因子，它们之积 ≤ v，且不小于前 t 个素数之积；前 t 个素数都 ≤ 那 t 个里最大的 ≤ fb。所以 t ≤ m，槽够。表只列前 15 个素数：
  它们之积 614889782588491410 < 2⁶⁴，乘上第 16 个（53）> 2⁶⁴ > 最大值，所以 15 个全过时第 16 个也不需要；u128 的积不溢出。
- **大素数环。** 大素数 ℓ > small_max ≥ chunk（`small_max` = min(prime_bound, max(chunk, 2))），ℓ ≤ prime_bound。初始的命中偏移
  j < ℓ，进第 ⌊j/chunk⌋ ≤ ⌊(prime_bound − 1)/chunk⌋ 段；处理第 base 段时，块内偏移 j < chunk 的下一次命中 j + ℓ ∈ (chunk,
  chunk + prime_bound)，进 base + 1 … base + 1 + ⌊(prime_bound − 1)/chunk⌋ 段，不会回到正在清空的段。所以任一时刻有内容的段都在
  [base, base + 1 + ⌊(prime_bound − 1)/chunk⌋] 里，至多 ⌊prime_bound/chunk⌋ + 2 ≤ ring_slots = 2^⌈log₂(⌊prime_bound/chunk⌋ + 2)⌉
  个，`s & mask` 不会让两段共用一个槽；最后一段之后的进 sink（只写不读）。块池：每个（素数，根）在环里至多一个活的条目（取出后才
  推入下一个），E ≤ table_primes·roots_per_prime 个；每个槽只有最新的块可能不满，清空中的块在读完前多占至多一块，所以至多
  ⌈E/每块条目⌉ + 1 + ring_slots < pool_blocks 个块；`take_block` 的 `SBN4_INVARIANT` 在每种构建里检查池不空。

**谁检查实现：**
- `primes_gate`：[0, 2²²) 中随机区间的计数和输出对朴素筛；π(10ᵏ)（k ≤ 10）、π(2³²)；4 个 rank 的 π(10¹⁰)；2⁴⁰、2⁵⁰ 附近的窗口对确定性 Miller–Rabin；帧等于报价，计数和输出不分配。
- `polysieve_gate`：每条记录单独核对（列出的是不同的素数、≤ 界、指数准确、乘回等于值、余因子是 1 或 > 界；完全分解时余因子逐个做以 2 为底的强概率素数测试、每 64 个做一次确定性 Miller–Rabin，部分界用试除）；`poly_roots_mod` 对 1–4 次、ℓ < 2¹⁶ 的随机多项式（ℓ < 5000 时与逐点代入全等，更大时只验报出的都是根且递增）；子区间游标对整区间、team 对单 rank；查询的限制。形式覆盖一次、三个二次、一个三次（部分界）；四次形式只在求根的随机测试里。
- 生成器 `gen_sieve_wheel.py` 的 `verify` 和构建前的 `--check`。
