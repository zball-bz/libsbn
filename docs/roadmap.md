# libsbn v4 路线图（草案，2026-11-06）

主人："请调研一下FLINT的architecture；然后给我们的工作定一个roadmap"。依据：`working-notes.md` 的已定项、`contracts/README.md` 的状态、`design/functions.md`、FLINT 调研 `design/flint-architecture.md`。阶段的顺序和范围由主人定（§5）。

## 1. 现状（更新至 `v4.0-milestone-binarysplitting`，2026-11-24）

| 块 | 状态 |
|---|---|
| 整数乘法 | S/M/L（标量与 u52、PQ16 `O(1)` LUT、NTT48 含直接 4 行转置 / 融合 Bailey `mulmid` / 双 rank Flat / 非 2 次幂并行与双 CCD fill-first 路由）、team、不平衡乘积、mulmid、频谱值、实测阈值表；在 main |
| 整数除法、开方、gcd 族、进制转换 | 在 main，均上 team；新增共享逆元成对精确除法 `div_pair_query`/`divexact_pair_execute`；进制转换支持 6 级内存预算阶梯与 NTT48 频谱存储，`1e9` W16 热身 `0.781 s`（比 y-cruncher `0.988 s` 快 20.9%，默认 `3.80 GiB` / 下限 `2.50 GiB`） |
| binary splitting 与常数 | 引擎、π/e/log 2/ζ(3)/Catalan、log(n)、γ 与小常数在 main；2026-11-24 里程碑新增上层树素因子约分（`SieveDivExact`）、P1–P3 内存削减（`resident::bind` 零拷贝、顶层延迟分叉、`ntt_lean` 与 7 级预算阶梯）；`1e9` 位 π W16 默认冷启动 `10.31 s`（预缺页 `9.41 s`、较 y-cruncher 快 ~30%），`--mem 5000` 档 Peak RSS `4.66 GiB`（低于 y-cruncher `4.74 GiB`）且冷启动 `11.29 s`（`-23%`），`--mem 4500` 档 `4.40 GiB` / `4.22 GiB` RSS |
| 筛法、字的分解 | 在 main |
| fp 基本运算 | add、sub、mul、div、sqrt、inv、rsqrt、cbrt 在 main（`plan/fp` 拆分为 7 TU，5 路 Hensel `div1`） |
| fp 超越函数 | exp、log、三角、反三角、双曲，S 层到 2²² limb（exp 到 2³⁰），调用者持有的基，团队并行（exp 的 team 规划器：块树、任务、按时间换内存，`design/fp-team-tree.md`）；在 main |
| 公开层与边界（阶段 1） | 实 `Ball` 与 C++ `Integer`/`Ball` 值类型（契约 08 草稿 v5）、零分配 `sbn4::algo`、严格头文件白名单与无堆检查、边界门禁均已落地并合入 main |
| 契约 | 01–05 定稿（2026-11-07，阶段 1.6）；06（乘法阶段与频谱值）、07（配方、执行器、作业 API）未开始；08（公开接口）草稿 v5 已实现 C++ `Integer`/`Ball` 试点 |
| p(n)（阶段 2） | 在 main（2026-11-09）：p(10²⁰) W16 4763 s 已核对；10¹⁴–10¹⁷ W16 是 FLINT 3.7 的 3.1–4.4 倍速度；尾项的平方根表与 double 段（`proofs/partitions.md` §2、§4d）；契约 07 未做 |
| 未开始 | 复数（CBall）、特殊函数（Γ/ζ 等）、外存、可移植性（AVX2 / 运行时分派） |

## 2. 贯穿各阶段的原则

1. **无进程状态。** 表、基、缓存都由调用者持有（已有 exp、trig 的基）。Bernoulli 数、常数缓存、积分节点以后走同一种"调用者持有的预计算"接口。FLINT 用每线程 TLS 缓存，首次调用慢 5–10 倍，每个线程各算一份。
2. **先实后复，一份骨架两个实例。** 算法写成按标量类型（实 ball、复 ball）实例化的模板；实输入走实数实例；实轴特例（整数点、有理点、反射）单独分支。FLINT 是两份 C 代码，且约 30 个实函数绕道复数。
3. **重运算都上 team。** FLINT 中段乘法单线程、FFT 最多 8 线程、特殊函数本身不并行。
4. **同一宽度确定。** 结果可随 team 宽度变（ball 语义允许），同一宽度逐位确定。
5. **阈值是实测生成的数据**（契约 05），不手写。
6. **一种数学结构一份实现。** 先做 burst 引擎的去重（§3 阶段 0），再加新函数。
7. **三值结果。** ball 不失败，"不知道"用 +∞ 半径；谓词三值。

## 3. 阶段

### 阶段 0：收尾 functions 分支

1. **bh 补测**：逆三角（2026-11-06_trig_inverse）、双曲、MT 模式（fpbench 加 team 模式）。等 CPU 3 安静时做。
2. **burst 引擎去重**（2026-11-06 的方案）：
   1. 实数引擎移到单独的编译单元（纯搬移，去掉一份 25.8 KB 的重复机器码）；
   2. binary splitting、团队层、报价按环做模板（元素类型作参数：乘子、分子、分母各取实或复），报价改为记账式（运行的 take 序列空跑），成本模型改用 tuning 的实测乘积成本；
   3. 一个 `chunk_plan`（切顶 limb、整数部分折叠、深度倍增）；
   4. 反函数的读数驱动（串行和团队，log、atan 各给一个读数函数）；
   5. 小工具合并。

   每步逐位相同、门通过、W1/W8/W16 的 ABBA 中性。
3. **pow、一般 n 次根**（`design/functions.md` §7 第 6、7 项）。
4. 主人合并 functions 到 main。

### 阶段 1：公开层：实 Ball 与 C++ 接口

1. 主人定契约 08（`design/cpp-wrappers.md` §9、§10）。
2. 半径类型（契约 04：30 位尾数放在 u64 里、int64 指数、16 B）；试点测量 k ≤ 8 时半径运算的占比，并和用 double 算半径的方案比较。
3. 实 ball：加减乘除、开方、常数；初等函数 = fp 内核 + 按导数传播输入半径；中点修剪；三值比较。
4. C++ 的 Integer、Ball 值类型（契约 08）。
5. 门：对所有数类型复用的公理测试（FLINT `gr/test_ring.c` 的思路）。bh：ball 层对比 arb。
6. 试点的 W16 验收，契约 01–05 定稿（2026-11-07 完成：`pilot.md` 的"验收"，`contracts/checks.md`）。

### 阶段 2：验收目标 p(n)

设计：`design/partitions.md`（2026-11-07 起，主人："先做p(n)吧"）。

需求（`working-notes.md`、记忆中的 p(n) 记录）：
- HRR 求和：主项 exp(C) 和 sinh 在 V 量级（p(10²⁰) 一个值 4.63 GB，约 2²⁹ limb；p(10²¹) 14.6 GB）。现在 exp 的上限是 2²² limb。
- 约 1.8·10⁹ 个尾项用 double；A_k(n) 的余弦和。
- ball 求和、取整、最后检查半径 < 1/2（契约 04 的整数结果承诺）。
- 内存：p(10²¹) 要求峰值不超过约 8.4 V（v3 的 π 是 11.5 V），主机 123 GiB。

步骤：
1. 契约 07（配方、执行器、作业 API）：p(n) 是第一个作业。
2. 大尺寸 exp、sinh 扩到 2³⁰ limb：内存寿命、team、NTT48 的长度。
3. p(n) 作业：小 n 对照已知值；p(10¹⁹)、p(10²⁰) 对比 Johansson 2014 的记录（FLINT + Arb，p(10²⁰) 用 110 小时）；bh 加 FLINT `partitions` 的对比行。

进展（2026-11-09，合入 main）：第 2、3 步完成（`design/partitions.md` §9、§10），p(10²⁰) 在 16 个 rank 上 4763 s，首尾数字与余数对上已发表的值；bh 有 p(n) 的方法和 FLINT 的对比行（W1/W16，时间与内存）。第 1 步（契约 07）没有做：pn 的计划还没有声明 worker 的栈。

### 阶段 3：复数与特殊函数

1. 复 ball（契约 04 第 6 条）：复中点、一个半径、两个"恰好精确"标志；加减乘除、开方；exp、log、三角由实函数组合。
2. Bernoulli 数：调用者持有，多线程生成。
3. 实 Γ、lnΓ、ψ：Stirling 加矩形分裂；整数、半整数、有理点用 binary splitting；负轴反射。
4. 实 ζ：Euler–Maclaurin；整数点（ζ(2n) 用 Bernoulli 数，奇数点走常数引擎）；中等精度的 Borwein。
5. 复实例：Γ、ζ（大 |t| 用 Riemann–Siegel；幂和按积性只对素数求幂，素数对数与 exp 的基共用）。
6. bh 对比 `acb_hypgeom`、`acb_dirichlet`。
7. 之后按需求：erf、Bessel、超几何族、多重对数。

### 阶段 4：外存（后期，主人已定）

契约 06（乘法阶段与频谱值）、plane provider 重构、binary splitting 作业的外存、多盘（`design/ooc-backend.md`）。

### 横向

- **可移植性**：现在是 znver5 单目标构建加 CPU 检查（契约 03）。FLINT 没有运行时分派，通用构建丢掉 fft_small 和汇编，这是它的弱点，也是我们以后要面对的。AVX2 回退、运行时分派、Windows 的时间点由主人定。
- **bh**：每阶段的对比行（arb、acb、FLINT partitions、y-cruncher）。

## 4. 建议不做

- 多元多项式、有限域、p-adic、数域、精确代数（FLINT 代码量的大头：多元多项式 186k 行、数域与精确 46k、有限域 21k、p-adic 16k）。内部需要的多项式乘法、级数运算直接用我们的整数和 fp 层。
- 通用环的运行时方法表（gr）。C++ 用模板和 traits，类型擦除只在 C ABI 边界。

## 5. 要主人定

1. **阶段顺序。** 建议 0 → 1 → 2 → 3 → 4：Ball 是公开的实数接口，p(n) 的结果承诺也建立在 ball 上。替代：Γ/ζ（阶段 3）提前到 p(n) 之前。
2. **阶段 0 里去重和 pow/n 次根的先后。** 建议先去重，新函数直接建在统一的引擎上。
3. **范围。** §4 的几类是否确定不做。
4. **可移植性**什么时候排进来。
