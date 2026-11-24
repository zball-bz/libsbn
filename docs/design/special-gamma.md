# 特殊函数第一轮：实 Γ 族、实 ζ 与 Bernoulli 数（2026-11-09，草稿）

主人 2026-11-09："开始吧；你认为先做什么？"（路线图阶段 3，`../roadmap.md` §3）。

**建议先做实 Γ 族：** Γ、1/Γ、log|Γ|、ψ，加上它们共用的 Bernoulli 数。理由：
- Bernoulli 数是 Γ（Stirling）和 ζ（Euler–Maclaurin、ζ(2n)）共用的底层，先做它，下一步的 ζ 只剩自己的部分；
- 实 Γ 只用到现成的 fp/ball 层（exp、log、sin、乘积、binary splitting 引擎、π、γ、调和数），做完就能在 bh 上对 arb 和 MPFR；
- 复 ball 的形状已经定了（圆盘，契约 04 第 6 条），到复 Γ/ζ 时再做；这里的接口和内核从一开始就按"值类型可换成复数"写（§4.8）。

依据：
- FLINT 3.7 的 arb（`arb_hypgeom/gamma*.c`、`lgamma.c`、`arb/digamma.c`、`bernoulli/`），MPFR 4.2.2（`gamma.c`、`lngamma.c`、`digamma.c`、`bernoulli.c`），只读调研，下文的行号都相对它们的 `src/`；
- 本机的估算（§2.4、§4.3 的表）。

§8 是主人定下的事。

## 1. 目标

- **函数：** 实数 x 的 Γ(x)、1/Γ(x)、log|Γ(x)|（带符号输出）、ψ(x)；实数 s 的 ζ(s)（§9）；Bernoulli 数 B_n 的表。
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

- 方法：`gamma`、`rgamma`、`lgamma`、`digamma`、`zeta`、`bernoulli`。
- x 轴是精度（bit），1/16 倍频程，64 bit 到 10⁶ bit；输入取几类：x ∈ (0, 1)、大约 10、大约 10⁶、负数、半整数。
- 对手：arb（FLINT 3.7 的 `arb_hypgeom_gamma`、`arb_zeta`、`bernoulli_fmpq_vec` 等）和 MPFR 4.2（`mpfr_gamma`、`mpfr_zeta` 等，正确舍入，按同样精度比较）。
- 单位：时间；Bernoulli 和大精度另记内存。W1 和 W16。

## 7. 步骤（建议）

1. Bernoulli 数：生成（team 上分块）、精确与定点两种形式、表的接口、门；探针：生成算法（倒着走的 ζ 级数对幂级数求逆）、流式与表。
2. Stirling 路线：Γ、1/Γ、log|Γ|，各种精度都能算，升阶乘，误差证明，门。
3. 小精度的 Taylor 表（含 ψ 的 R′/R），表与 Stirling 的分界实测。
4. ψ 的 Stirling 段和整数点。
5. 精确点与有理点：阶乘、半整数、Γ(1/3)、Γ(1/4)、一般有理数。
6. ζ（§9）：整数点、Euler–Maclaurin（含 s 近 1 的拆分）、函数方程。
7. ball 层，bh 对 arb 和 MPFR（W1、W16）。
8. 之后：复 ball、复 Γ/ζ。

每一步：先探针、再实现、门、bh 的对比，结果写回本文。

## 7b. 进展

- **步骤 1（2026-11-09）：** Bernoulli 数的精确表进库（`special/bernoulli.cpp`，证明 `docs/proofs/bernoulli.md`，`bench/runs/2026-11-09_bernoulli`）。
  - 对 FLINT 3.7 的 `bernoulli_fmpq_vec`：W1 0.46–0.73，W16 对它 16 线程 0.36–0.55（到 B₄₀₀₀₀）。
  - 定点形式（B_2k/(2k)!，按项的精度）和流式生成随步骤 2 的 Stirling 一起做。
- **步骤 2（2026-11-09）：** Γ、1/Γ、log|Γ| 的 Stirling 路线与调用者持有的上下文（`special/gamma.cpp`，2026-11-11 起在它的 `gamma_stirling.inc`；证明 `docs/proofs/gamma-fn.md` §1–§8），x < 0 的反射（§9），对 MPFR 的门。
  - 有上下文时调用是 arb 缓存后的 0.38–0.55（4096–65536 bit）。
- **步骤 3（2026-11-09）：** 小精度的表路线（§10、§11）。
  - 表：1/Γ(1 + u) 的 379 个系数到 2272 bit，64992 字节（主人定的上限 64 KiB），生成器纯 Python 整数、误差全计（`tools/special/gen_rgamma_taylor.py`）。
  - Horner 在 limb 上（每步自己的网格，core::mulhigh），4 个 limb 以内用定点；升阶乘 8 个 limb 以内内联定点、20 以内用 core 的乘法，再大用矩形分裂。
  - 路线按实测分派：|r| ≤ 66·(pw/64)^0.45（有上下文）或 2500（没有）。x < 0 在范围内也直接走表。
  - 结果：Γ 64 bit 0.70、128–2048 bit 0.32–0.42 of arb；1/Γ 0.23–0.64；log|Γ| 0.35–0.91。
  - **输的一段：** 2304–3328 bit 表不覆盖，Stirling 是 arb 的 1.14–1.61 倍（arb 的表到 3456 bit，约 126 KiB）。要补得放宽 64 KiB 的上限。
  - 全套门禁补上了步骤 1、2 漏的两项：
    - `limits_gate` 的边界：bernoulli_n、gamma_x、gamma_p，新加的 gamma_xv（Γ、1/Γ 在 |x| ≥ 2^54 时值的指数出格式；原先返回"内存不足"）。gamma_p 从 2^24 降到 2^20：上下文的存储按 p²/log p 增长，2^20 时 7.6 GB，2^24 时 1.9 TB，查询要 3.7 s。
    - `stack_gate` 的 runner：实测 bernoulli 265 872 B，gamma 449 616 B（π 的 constant_query 本身约 255–265 KB，嵌在它们的报价里），声明改成 288 KiB 和 480 KiB。可改进：报价里不嵌套 π 的规划。
    - 边界测试还找出 Stirling 路线按 Γ 的指数（而不是 S 的整数位数）定工作值的长度：Γ(2^30) 要 335 GB 的帧。已修。
  - 移位 β 按实测重定（`bench/runs/2026-11-09_lowmem` gb.cpp）：持有的上下文 0.16（≤ 16384 bit）/ 0.2，调用自建的上下文 0.35（≤ 65536）/ 0.6；不带上下文的调用快 8–33 %。
  - 低内存路线进库（证明 §12，`bench/runs/2026-11-09_lowmem`）：不用 Bernoulli 数，O(m·p) bit，余地放不下最快路线时自动改走（`gamma_frame_least`），2^18 bit 帧 4.1 MB（最快路线 402 MB），时间约为不带上下文的 1.6–3.5 倍。报价的子运算帧改成"放不下就在报价形状上补零重跑"（证明 §13）。
  - 随机核对（`bench/runs/2026-11-09_gamma/gq.cpp`）找出并修了原有的三个错：反射里 x 的 limb 多于工作精度时写出缓冲区；f 接近 1 时 log₂f′ 误用 f 的最高 limb；log|Γ| 的 lres 在零点附近不是上界。另外结果的最后一次运算改到 leps − 2（原先合计可超过 2^leps）。

- **步骤 4（2026-11-10）：** ψ（digamma，`gamma_fn::digamma`；证明 §14）。
  - 表路线：ψ(1 + u) = −R′/R，R′ 的 Horner 用同一张表（尾界改成带权的，表不变大）；升阶乘带导数（rf_jet）。arb 的 ψ 没有表路线，每次都移位。
  - Stirling：同一个上下文，系数乘 2k − 1；移位的升阶乘带导数（rf_rect_jet）；x < 0 用 ψ(x) = ψ(1 − x) − π·cot(πx)。
  - 对 arb_digamma：64–2048 bit 0.16–0.29（热调用）；4096 / 16384 / 65536 bit 首次 0.29 / 0.13 / 0.12、再次 0.51 / 0.38 / 0.29。MPFR 慢得多。
  - 整数点的调和数见步骤 5a。
  - 低内存路线暂不含 ψ。
- **步骤 5a（2026-11-10）：** 整数点（证明 §15，`bench/runs/2026-11-10_exact`）。
  - Γ(n) = (n − 1)! 的乘积树（叶上按字乘、去掉 2 的幂；节点截到精度要的 K 个 limb；每层乘积按 `plan/slot.hpp` 的槽报帧），1/Γ、log Γ 由它算；ψ(n) = H_(n−1) − γ，H = P/Q 用同一棵树。
  - 上下文现在也存 γ（只有调用者持有的上下文有）；不带上下文时 8192 bit 以内直接读常数目录的表（不经过 62.6 KB 的 constant_plan）。
  - 何时走：实测的 n 上限（五行：Γ 带/不带上下文，log Γ 带上下文，ψ 带/不带），如 4096 bit 带上下文 Γ 14 079、ψ 6 741，不带 173 701、76 266。
  - 对 arb：Γ n ≥ 10⁴ 0.24–0.63，n = 1000 1.0–1.2，n ≤ 100 慢 3.2–3.8 倍（arb 走 GMP 的 mpz_fac_ui：查表与 prime swing）；ψ 带上下文多数 0.03–0.94，65536 bit 的 ψ(100) 2.17。
  - 修了两个旧错：factorial 的帧只有乘积要的 1/4–1/17 并丢掉乘法的状态（第 2 步起）；表路线 ũ 极小时 v = 1 − ũ 写出缓冲区（第 3 步起，随机核对发现，门里加了精确核对）。
  - 可改进：短除数的 fp 除法（ψ(100) 在高精度）。
- **阶乘的 prime swing（2026-11-10，主人"先把factorial的优化做了吧"；证明 §15.2）：** odd(m!) = odd(⌊m/2⌋!)²·swing(m)，swing 只乘素数幂（2^16 以下来自 4 KiB 表，以上来自素数筛的位图）；因子进字、字进叶、叶进二进制计数器，乘积形状固定、报价精确；n ≤ 380 直接乘奇部。
  - 精确路线本身快 2–7 倍（64 bit n = 10⁶：3.08 → 0.46 ms；65536 bit 8.5 → 1.29 ms）；交叉点升到原来的 1.2–7 倍（4096 bit 带上下文 14 079 → 64 132，不带 173 701 → 1 071 537）。
  - 对 arb：n ≥ 10⁴ 0.04–0.68，n = 1000 0.39–1.06，n = 10、100 慢 1.5–1.7 倍（原先 3.4、2.5–3.4 倍）。
  - 整数路线的帧放不下时改走其他路线；`gamma_frame_least` 取各路线中最小的。

## 8. 主人已定（2026-11-09）

1. **范围：** Γ 族和实 ζ 一起做（"Γ 族和实 ζ 一起"）。ζ 的设计见 §9。
2. **小精度表：** 按实测定，上限 64 KiB（约 2300 bit）。只在表比 Stirling 快的精度用表；ψ 和 log|Γ| 共用这张表。
3. **Bernoulli 数：** 调用者持有的表，加流式后备（§4.1）。探针量生成与求值的比例，决定默认做法和报价。
4. **负数上的 log|Γ|：** 返回 log|Γ| 加符号，同 MPFR 的 `lgamma`；极点返回定义域错误。

## 9. 实 ζ(s)（2026-11-09 加入本轮）

### 9.1 参照实现（第二次只读调研）

- **arb：** `arb_zeta` 把 s 当复数交给 `acb_dirichlet_zeta`（`arb/zeta.c:15-24`），实数也走复数运算，只在最后把半径加到实部。
- **arb 的分派**（`acb_dirichlet/zeta.c:55-120`）：

| 条件 | 做法 |
|---|---|
| 整数 s ≥ 0 | `arb_zeta_ui`（下表） |
| 整数 s < 0 | −B_{1−s}/(1−s)；负偶数得 0 |
| 包含 1 | 不确定；**不做 1/(s−1) 的拆分**，N^{1−s}/(s−1) 直接算（`zeta_em_sum.c:66-84`） |
| Re s < 0 | 函数方程，wp = p + 6：(2π)^{s−1}、sin_pi(s/2)、Γ(1−s)、ζ(1−s) |
| 其余 | Euler–Maclaurin |

- **arb 的整数点**（`arb/zeta_ui.c:26-87`）：

| 情形 | 做法 |
|---|---|
| n > 0.7p | 1 + 2^−n 加误差 |
| 偶数，n 小（p < 10⁴ 时 n < 40 + 0.11p；否则 0.9·size(B_n) < p） | 精确 B_n，再乘 (2π)^n/(2·n!) |
| 其他偶数 | Euler 乘积 |
| n = 3、5 | 专门的超几何级数（Zuniga、Sun），按线程缓存 |
| 奇数，n < 0.0006p | Borwein 的 binary splitting |
| 奇数，n 大 | Euler 乘积；按素数降精度；p、s > 5000 时多线程 |
| 其余奇数 | Borwein 的定点向量 |

- **arb 的 Euler–Maclaurin：**
  - N 用严格的界倍增再二分；**M = N**，所以 N ≈ M ≈ 0.16p（`zeta_em_choose_param.c`）。
  - 幂和：奇素数直接 exp(−s·log k)，log k 由前一个素数的 log 加 2·atanh 的 binary splitting 得到；合数用最小素因子筛，一次乘法；偶数用 2^−s 的 Horner（`powsum_sieved.c`、`powsum_term.c`）。不按项降精度。实数 s 仍为每个素数算 sin_cos(0)。
  - 尾项读精确的 B₂ … B_{2M}，每项舍入到满精度 p（`zeta_em_tail_naive.c`）。
  - 没有多线程。
- **精确 Bernoulli 缓存的大小**（调研的估算，M = N 时要到 B_{0.32p}）：

| p | N = M | 最高的 B | 缓存 |
|---|---|---|---|
| 10⁴ | 1616 | B₃₂₃₂ | 约 2 MiB |
| 10⁵ | 16160 | B₃₂₃₂₀ | 约 316 MiB |
| 10⁶ | 161592 | B₃₂₃₁₈₄ | 约 42 GiB，做不了 |

- **MPFR：** `mpfr_zeta_pos` 用 Euler–Maclaurin，约 0.35d 个修正项、n ≈ 0.11d 个求和项；系数用 O(d²) 次 `div_ui` 的递推，每轮 Ziv 都重算，不用它的 Bernoulli 缓存（`zeta.c:101-126, 234-251`）。s < ½ 用反射，内部精度约 2p（`zeta.c:312-351`）。整数用 Borwein（`zeta_ui.c`），但 `mpfr_zeta` 不分派到它。

### 9.2 我们的做法

- **只用实数运算：** 实数 s 不走复数，没有 sin_cos(0) 这类开销。
- **整数点：**
  - 偶数：Bernoulli 路线，与 Bernoulli 表共用；门槛按实测定。
  - ζ(3) 已在常数引擎里；ζ(5) 等加进目录（与 π 并行算）。奇数 n 小、精度高时用 Borwein 的 binary splitting（我们的引擎）。
  - n 大时用 Euler 乘积，按素数降精度，素数用我们的筛；在 team 上。
  - n > 0.7p：1 + 2^−n 的渐近式。
  - 负整数：−B_{1−s}/(1−s)，精确。
- **s 近 1：** 写成 ζ(s) = 1/(s−1) + F(s)。EM 里的 N^{1−s}/(s−1) 拆成 1/(s−1) 加 (N^{1−s} − 1)/(s−1)，后者用 expm1 算，没有相消；s = 1 时 F(1) = γ。arb 没有这样做，s 很近 1 时它要多付精度。
- **Euler–Maclaurin：**
  - **N 与 M 分开选：** 按实测的代价（幂和对尾项和 Bernoulli 的供给）一起选。N 取到约 2M 时误差像 (2πe)^{−2M}，M ≈ 0.12p，所需 Bernoulli 数比 arb 少约四分之一（候选，探针定）。
  - **尾项按项降精度：** 尾项的系数 B_2k/(2k)! 按每项要的精度取，可以从表来，也可以倒着流式生成（与 Γ 的 Stirling 共用 §4.1 的生成器）。这样 10⁶ bit 也不需要 42 GiB 的精确表。
  - **幂和：** 素数用 exp(−s·log p)，log p 用 atanh 链或我们的 log(n) 生成器（探针定）；合数用筛，一次乘法；s 大时按项降精度。各段在 team 上并行，结果与宽度无关（整数和定点值的精确累加）。
- **s < 0（非整数）：** 函数方程，Γ(1−s) 用本轮的 Γ，精度按误差分析加保护位，不像 MPFR 那样翻倍。
- **0 ≤ s < 1：** 同 Euler–Maclaurin，s = 0 时 −1/2。
- **误差：** EM 余项用严格的界；每一步的舍入写进证明（`docs/proofs/zeta-fn.md`）。

### 9.3 验证

- 门：偶数点对 Bernoulli 的精确式；ζ(3) 对常数引擎；负整数对精确的 Bernoulli；函数方程；s → 1 时 ζ(s) − 1/(s−1) → γ；各路线分界两侧。
- 扩展层：对 MPFR 的正确舍入值（一次性生成的摘要），s 取几类（(0,1)、(1,2)、中等、大、负数）。
