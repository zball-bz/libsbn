# 特殊函数第一轮：实 Γ 族与 Bernoulli 数（2026-11-09，草稿）

主人 2026-11-09："开始吧；你认为先做什么？"（路线图阶段 3，`../roadmap.md` §3）。

**建议先做实 Γ 族：** Γ、1/Γ、log|Γ|、ψ，加上它们共用的 Bernoulli 数。理由：
- Bernoulli 数是 Γ（Stirling）和 ζ（Euler–Maclaurin、ζ(2n)）共用的底层，先做它，下一步的 ζ 只剩自己的部分；
- 实 Γ 只用到现成的 fp/ball 层（exp、log、sin、乘积、binary splitting 引擎、π、γ、调和数），做完就能在 bh 上对 arb 和 MPFR；
- 复 ball 的形状已经定了（圆盘，契约 04 第 6 条），到复 Γ/ζ 时再做；这里的接口和内核从一开始就按"值类型可换成复数"写（§4.8）。

依据：
- FLINT 3.7 的 arb（`arb_hypgeom/gamma*.c`、`lgamma.c`、`arb/digamma.c`、`bernoulli/`），MPFR 4.2.2（`gamma.c`、`lngamma.c`、`digamma.c`、`bernoulli.c`），只读调研，下文的行号都相对它们的 `src/`；
- 本机的估算（§2.4、§4.3 的表）。

§8 列出要主人定的事。

## 1. 目标

- **函数：** 实数 x 的 Γ(x)、1/Γ(x)、log|Γ(x)|（带符号输出）、ψ(x)；Bernoulli 数 B_n 的表。
- **两层接口：**
  - fp 层：输入 fx，契约 |z − f| < 2^leps，同现有的 exp、log（`core/fp/format.hpp`）；
  - ball 层：输入 ball，输出的半径是证明过的界，同 `ball/elem.hpp` 的 17 个初等函数。
- **精度范围：** 64 bit 到 10⁶ bit 以上；大精度在 team 上。
- **速度目标：** 每段都不慢于 arb 和 MPFR；W16 在大精度上明显快于它们（它们的 Stirling 和升阶乘都是串行的）。
- **约束（契约 01–05）：** 没有进程状态。arb 的每线程 Bernoulli 缓存、常数缓存在我们这里都由调用者持有（同 exp 的基）；报价准确；结果与线程数无关。

## 2. 参照实现

### 2.1 arb：分派

| 函数 | 顺序 | 位置 |
|---|---|---|
| Γ、1/Γ | 精确点 → Taylor 表 → Stirling | `arb_hypgeom/gamma.c:409-431` |
| log Γ | 只接受 x > 0；精确点或 Taylor 表之后取 log，否则 Stirling（不反射） | `arb_hypgeom/lgamma.c:31, 50-72` |
| ψ | 整数 n < 30 + prec/2 用 H_{n−1} − γ；其余一律 Stirling，**没有表** | `arb/digamma.c:25-92` |

### 2.2 arb：小精度的 Taylor 表

- 存 1/Γ(1+u) = Σ c_i u^i 的 536 个系数，到 3456 bit（`arb_hypgeom.h:41-42`）。
  - 每个系数的 limb 数从 54 降到 1，合计 16099 limb，约 126 KiB；前 128 个另存 double（`gamma_tab.c`、`gamma_taylor.c:20-149`）。
- |x| < 160 时取 r = round(x)，u = x − r，再用升阶乘 (u+1)…(u+r−1) 或它的倒数拼回去。
  - 64 bit 时 r 的范围是 −46..73（`gamma_taylor.c:346-354`）。
  - 负 x 不用 sin，用升阶乘（:356-440）。
- Horner。wp ≤ 512 且项数 ≤ 128 时，需要 ≤ 53 bit 的项用 double（:555-568）。
- 误差：不跑误差，事先定 2 ulp（:626、:643、:661），靠 6 + bitcount(r) 个保护位和尾项的 +5。

### 2.3 arb：Stirling

- **移位：** x < −5 时反射；否则移到 |z| ≥ β·prec，β = 0.17（≤ 32768 bit）、0.20（≤ 131072）、0.24（`gamma.c:63-108`）。所以 r ≈ β·prec − x。
- **项数 N：** 用 B_2n 的界取最小的 N（`gamma.c:25-61`）。
- **求和：** 小精度用 Horner，否则用"改进的"和（`gamma.c:237`）：
  - n ≥ M 的项把 B_2n 换成 ζ(2n) 的截断 Σ_{k<K} k^−2n，成为 u = −1/(2πz)² 的整系数多项式，矩形分裂求值；K 到 100（`gamma_stirling_sum_improved.c:43-54, 94-257`）；
  - n < M 的项用精确的有理数，2–4 项合成一次点积（:263-394）。
  - 精确的 B 只要到 B_{2M−2}，约为 Horner 的三分之一。
- **升阶乘** x(x+1)…(x+r−1)（`rising_ui_rec.c:15-46`）：
  - 短的逐个乘；
  - x 的位数少于 prec/8 时 binary splitting；
  - 其余用矩形分裂：每 m 个因子展开成整系数多项式，与 x 的幂做点积，m ≤ 60（`rising_ui_rs.c:105-203`）。
- **组装：** Γ = exp(S)/rf；log Γ = S − log rf（不做 exp）；反射多一个 sin 或 csc（`gamma.c:353-402`）。
- **余项界：** 2|B_2n|·Γ(2n+k−1)/(Γ(k+1)Γ(2n+1))·|z|·(1/(cos(arg z/2)|z|))^(2n+k)（`arb/gamma.c:90-150`）。实数是复数的包装。
- **ψ：** S_ψ 只用 Horner，rf′/rf 由升阶乘的 jet 给出（`arb/digamma.c:62-92`、`rising_ui_jet.c`）。

### 2.4 arb：有理点、整数、常数

- 整数 p < 1200 或者 (p−1)! 的位数 < 15·prec：精确阶乘再舍入（`gamma_fmpq.c:599-607`）。
- q ∈ {2, 3, 4, 6}：用 √π、Γ(1/3)、Γ(1/4) 的闭式（`gamma_fmpq.c:94-175`），再乘或除一个有理数的升阶乘（binary splitting，`arb/rising_fmpq_ui.c`）。
  - Γ(1/3) 用 Guillera 2023 的级数，Γ(1/4) 用 Ebisu 的级数，65536 limb 以上换 AGM；与 π 并行算，结果按线程缓存（`mp_real/const_gamma.c`）。
- 一般的 q，精度 > 7000 + 300·bits(q) 时：Γ(z) = N^z e^−N(₁F₁(1, 1+z, N)/z + ₂F₀/N)，两个级数都用 binary splitting（`gamma_fmpq.c:326-425`）。

### 2.5 Bernoulli 数

- **arb/FLINT：**
  - 缓存精确的有理数，按线程（TLS）各存一份，只增不减（`bernoulli.h:23-27, 94-99`）。
  - 生成用 ζ 级数倒着走：奇数的 j^−n 存成定点整数，每一步求和、乘上前因子、取出唯一的整数分子；每步乘 j²，没有除法；每 64 步降精度（`bernoulli/rev_*.c`）。
  - ≥ 200 个数且多线程时分块并行（`fmpq_vec.c:68-101`）。
  - 单个大 B_n 用 Harvey 的模 p 算法加 CRT（`fmpq_ui_multi_mod.c`）。
- **MPFR：**
  - 每个数从头算 ζ(n)，逐个重试；按线程缓存 mpz（`bernoulli.c:93-236`）。
  - Γ 和 log Γ 共用一份 Stirling（`lngamma.c` 编两次），Ziv 循环，重试时全部重算。
- **精确表的大小**（偶数项分子合计，按 `arith/bernoulli_number_size.c` 的公式估）：

| 到 | 大小 | 对应（arb 改进的和） |
|---|---|---|
| B₁₂₅₂ | 0.26 MiB | 10⁴ bit |
| B₉₇₉₄ | 24 MiB | 10⁵ bit |
| B₈₁₃₀₄ | 2.2 GiB | 10⁶ bit |

- **ζ 的需求：** Euler–Maclaurin 要 B₂ … B_{2M}，M ≈ 0.16p，每个按满精度读（`acb_poly/zeta_em_tail_*.c`）。与 Γ 的 Horner 用到同样的下标范围。

### 2.6 它们没做的

- Stirling 的和与升阶乘都是串行的；并行只在 Bernoulli 数的生成和常数上。
- ψ 没有表的路线：每次都移 ≈ 0.17p 步。
- log Γ 不接受负数（arb）；MPFR 的 `mpfr_lgamma` 返回符号。

## 3. 我们库里现成的

| 部件 | 在哪 | 用在哪 |
|---|---|---|
| fp exp、log、sin/cos、除法、开方，S 层到 10 limb，大精度在 team 上 | `api/fp.hpp`、`plan/fexp*`、`plan/flog*`、`plan/ftrig*` | 组装、反射 |
| 精确整数乘积、binary splitting 引擎、常数（π、γ） | `api/mul.hpp`、`series/` | 升阶乘、有理点、Γ(1/3)、Γ(1/4) |
| 调和数的 binary splitting | `series/harmonic.hpp` | ψ 在整数点 |
| 素数筛 | `sieve/` | 阶乘（prime swing）、von Staudt–Clausen 的分母 |
| ball 层与半径界 | `ball/` | ball 接口 |
| p(n) 的 double 内核与证明方法 | `partitions/pn_double.hpp`、`docs/proofs/partitions.md` §4d | 小精度的内核写法 |
| 调用者持有的预计算（exp 的基） | `series/exp_basis.hpp` | Bernoulli 表的接口 |

没有任何 Γ、ψ、Bernoulli 的代码。

## 4. 设计

### 4.1 Bernoulli 数：调用者持有的表，加流式生成

- **生成：** 同 arb 的思路，ζ 级数倒着走，定点整数，每步乘 j²。
  - 分块在 team 上并行（各块独立倒着走），结果与宽度无关。
  - 门：小下标对精确递推，大下标对 von Staudt–Clausen 的分母和已知值。
- **两种形式：**
  - 精确分子（加分母）：Γ 的低段需要；
  - B_2n/(2n)! 的定点近似，按每项需要的精度截：ζ 的 Euler–Maclaurin 和 Γ 的高段用。
- **接口：** `bernoulli_query(nmax, form, …)` 报价，`bernoulli_execute` 填进调用者的内存；Γ、ψ、ζ 的计划声明它们要的下标和形式。
- **流式（候选，探针定）：** Horner 正好从最高项往下用 B_2n，与倒着走的生成次序相同。所以不给表时，Stirling 可以边生成边求和，内存只有 j^−n 的那一列。
  - 代价是每次调用都要生成；给了表就省掉。
  - 探针：在 10⁴、10⁵、10⁶ bit 量"生成 / 求值"的比例，决定没有表时的默认做法，以及要不要给表。

### 4.2 小精度：1/Γ(1+u) 的 Taylor 表

- 表的大小随上限精度平方增长（本机按 log Γ 的级数算的，与 arb 的 16099 limb 吻合）：

| 上限 | 项数 | 大小 |
|---|---|---|
| 128 bit | 38 | 0.5 KiB |
| 256 bit | 65 | 1.4 KiB |
| 512 bit | 112 | 4.4 KiB |
| 1024 bit | 196 | 14.4 KiB |
| 2048 bit | 346 | 49 KiB |
| 3456 bit | 536 | 126 KiB |

- 用 S 层的内核：系数原地读取，Horner；小项用 double（同 p(n) §4d 的写法和证明）；误差界事先证明。
- 拼回：r = round(x)，升阶乘 (u+1)…(u+r−1) 用整数的点积（同 arb 的矩形分裂）；负 x 也用升阶乘，不用 sin。
- **ψ 也走这张表：** 记 R(u) = 1/Γ(1+u)，则 ψ(1+u) = −R′(u)/R(u)。一次 Horner 同时出 R 和 R′，再一次除法。arb 没有这条路，它的 ψ 每次都移 ≈ 0.17p 步。
- log|Γ| = −log|R| 加升阶乘的 log。
- **表的上限按实测定：** 在每个精度比较表与 Stirling 的时间，只在表快的范围里用表，上限还要服从代码大小的预算（§8 第 2 问）。

### 4.3 中大精度：Stirling

- 与 arb 同一个框架：移到 |z| ≥ β·prec，S(z) 的余项界选 N，组装 exp(S)/rf。
- **候选（都做成开关，探针定）：**
  1. Horner 与"改进的和"（ζ 重展开）的分界，K 的取法；
  2. β 的取法。它在 Stirling 的项数与升阶乘的长度之间换，而我们的升阶乘在 team 上，最优的 β 会不同；
  3. 升阶乘：矩形分裂、binary splitting（x 的位数少时）、team 上分段的乘积树；
  4. log Γ 不做 exp；Γ 和 1/Γ 共用 S，只差最后一步。
- **并行：** 升阶乘的乘积树、S 的分段求和、exp 和 log 都可以在 team 上。arb 和 MPFR 这些都是串行的，这是我们在大精度上的主要机会。
- **误差：** 余项用 arb 的界；每一步的舍入写进 `docs/proofs/gamma-fn.md`，同 p(n) 的写法。

### 4.4 精确点与有理点

- **整数：** n! 用素数筛加 prime swing 的乘积树，在 team 上（候选：直接的乘积树，探针定）。
- **半整数：** √π 乘以有理数的升阶乘。
- **q = 3、4、6：** Γ(1/3)、Γ(1/4) 作为常数引擎的新常数，与 π 共用 binary splitting；结果由调用者持有（同其他常数）。
- **一般的有理数：** arb 的 ₁F₁ + ₂F₀ 拆分，用 binary splitting 引擎；门槛按实测定。
- **ψ 的整数点：** H_{n−1} − γ，用现成的调和数 binary splitting 和 γ。

### 4.5 负 x 与反射

- Γ、1/Γ：小精度用升阶乘（不用 sin）；Stirling 段 x < −5 时用反射 Γ(x) = π/(sin(πx)·Γ(1−x))，sin(πx) 用 sin_pi（x 的小数部分精确，没有 π 的放大误差）。
- log|Γ|：反射后取 log|·|，另给符号。
- ψ：ψ(x) = ψ(1−x) − π·cot(πx)。
- 极点（非正整数）：fp 层返回定义域错误；ball 层包含极点时返回不确定。

### 4.6 fp 层与 ball 层

- fp 层的契约是绝对误差 2^leps。Γ 的量级变化大，调用者按 `gamma_need`（同 `exp_need`）问输出的长度和指数。
- ball 层：中点用 fp 层算；输入半径传到输出用 |ψ| 的上界（Γ）、|ψ′| 的上界（ψ），同 arb 的做法，界写进证明。

### 4.7 计划、报价、team

- 同 fp 函数：query 给出方法（精确点 / 表 / Stirling / 有理点）和帧，execute 照做；大精度的计划声明 team 宽度。
- Bernoulli 表、Γ(1/3)、Γ(1/4) 这些预计算都由调用者传入；没给时计划把生成算进报价。

### 4.8 为复数留的位置

- Stirling 的和、余项界、升阶乘都按值类型写成模板（实数、以后的复数）；Bernoulli 表两边共用。
- arb 的复 Γ 也用同一张 Taylor 表（`acb_hypgeom/gamma_taylor.c:8-55`），我们的表同样按复数可用来存。

## 5. 验证

- **门（≤ 5 s）：**
  - Bernoulli：小下标对精确递推；大下标对分母（von Staudt–Clausen）和独立的 ζ 公式；
  - Γ、1/Γ、log|Γ|、ψ 对独立的参照：tests/support 里用现成 fp 函数写的高精度参照（Stirling 用更多项、更高精度，加上递推与反射的恒等式）；
  - 恒等式：Γ(x+1) = xΓ(x)、反射公式、倍元公式、ψ(x+1) = ψ(x) + 1/x；
  - 每条路线的分界两侧、极点附近、大 |x|、负 x；
  - 报价：每次运行的高水位不超过报价。
- **扩展层（≤ 60 s）：** 1/16 倍频程网格上每个精度点，对 MPFR 的正确舍入值（一次性生成摘要）。

## 6. bh

- 方法：`gamma`、`rgamma`、`lgamma`、`digamma`、`bernoulli`。
- x 轴是精度（bit），1/16 倍频程，64 bit 到 10⁶ bit；输入取几类：x ∈ (0, 1)、大约 10、大约 10⁶、负数、半整数。
- 对手：arb（FLINT 3.7 的 `arb_hypgeom_gamma` 等）和 MPFR 4.2（`mpfr_gamma` 等，正确舍入，按同样精度比较）。
- 单位：时间；Bernoulli 和大精度另记内存。W1 和 W16。

## 7. 步骤（建议）

1. Bernoulli 数：生成（team 上分块）、两种形式、表的接口、门；探针：流式与表。
2. Stirling 路线：Γ、1/Γ、log|Γ|，各种精度都能算，升阶乘，误差证明，门。
3. 小精度的 Taylor 表（含 ψ 的 R′/R），表与 Stirling 的分界实测。
4. ψ 的 Stirling 段和整数点。
5. 精确点与有理点：阶乘、半整数、Γ(1/3)、Γ(1/4)、一般有理数。
6. ball 层，bh 对 arb 和 MPFR（W1、W16）。
7. 之后：实 ζ（共用 Bernoulli 数），再到复 ball、复 Γ/ζ。

每一步：先探针、再实现、门、bh 的对比，结果写回本文。

## 8. 要主人定

1. 第一轮的范围：只做实 Γ 族加 Bernoulli 数，还是同时做实 ζ。
2. 小精度 Taylor 表的代码大小预算（§4.2 的表：1024 bit 14 KiB，2048 bit 49 KiB，arb 的 3456 bit 126 KiB）。
3. Bernoulli 数：调用者持有的表加流式后备（§4.1），还是只用流式。
4. log|Γ| 在负数上：返回 log|Γ| 加符号（同 MPFR 的 `lgamma`），还是只接受 x > 0（同 arb）。
