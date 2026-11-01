# 二进制分裂库（常数）：v3 的调研与 v4 的设计（2026-11-01）

主人 2026-11-01：
- 先做常数（二进制分裂库），后做特殊函数，γ 放到后面；
- "我们之前(v3)有做过比较通用的binary splitting实现……调研一下我们之前的实现，然后思考一下它做了哪些优化，在此基础上怎么让它的代码更加清晰、优秀，如何使用合适的抽象进行实现"；
- "接着读"，以及筛法参考 primesieve、msieve/YAFU。

相关：
- `docs/design/bsplit-gcd.md`：公因子约去（GCD factorization），这个库的第一个优化试验；
- memory 里的 p(n) 目标：常数引擎是它的底座。

资料：
- **v3 代码：** `src/series/*`（7.8K 行）、`src/external/series*`、`spilled_product*`（外存）、`src/float/constants*`、`exp_series*`、`bit_burst*`、`include/sbn3/series.h`、`constants.h`；
- **v3 实验文档：** `experiments/docs/` 下的 binary-splitting-*、constant-*、arccoth-*、formula-service-*、precision-planner-*、log-*、e-*、ram-smt-*，以及 `docs/ooc-series.md`、`docs/float-algorithms.md` 第 3 节。

下面"v3 文档"指这些文件；数字都是 v3 自己测的，条件见原文。

## 1. v3 做了什么

### 1.1 结构

**级数和三种合并（配方，recipe）。** 级数是 Σ_k P(k)/Q(k) Π_{j<k} R(j)/Q(j)，y-cruncher 的 CommonP2B3 记号。叶子是 T = P(k)、D = Q(k)、U = R(k)，结点存 (T, D, U)：

| 配方 | 合并 | 用于 |
|---|---|---|
| Hyperdescent | T = T_L D_R + T_R，D = D_L D_R（U ≡ 1） | e、exp(1/m)、sin 1 |
| CommonP2B3 | T = T_L D_R + U_L T_R，D = D_L D_R，U = U_L U_R | Chudnovsky、ArcCoth、ζ(3)、用户公式 |
| BinaryBBP | T = T_L D_R + D_L T_R，2 的幂记成精确指数 | log 2 等 BBP 型 |

需要哪些量用 need 掩码往下传，右脊不算 U。

**公式两条路。**
- 类型化的内建公式 `Formula`（e、Chudnovsky、BinaryLog）是 e 和 π 的生产路径。
- 数据公式 `FormulaDef → DataFormula → FiniteFormula`：P/Q/R = c·(−1)^{αk}·Π(a_i k + b_i)^{e_i}，最多 6 个因子，c < 2^128，可选不超过 4 次的分子多项式，以及显式首项。
- 两条路从没合并。

**事实分三类**（v3 做得好的地方）：
- 容量界：覆盖每个子区间，用于分配；
- 衰减/贡献证书：决定项数和结点精度；
- 性能模型。

**有限树。**
- C 接口 `sbn3_series_query/plan_init/execute`：调用方给一个"预言机"（bounds/work/resources 回调）和一个"执行器"（leaf/merge 回调），调度器建树。
- 少数几个粗的分叉点按子 team 宽度切分；串行子树按项数中点切开，每一深度共用一种阶段形状。
- 执行时不分配。

**精度受限的上层（PSR）。** 项按精度需求切成块，块内是精确子树。块从尾到头合并：

    N = T_块 D_尾 + U_块 N_尾，D = D_块 D_尾

尾值只保留 precision(a) 个字，加 4 个保护字，低位直接丢掉。最后做一次除法。

**终端。**
- RatioTerminal：一次 Newton 除法加保护分离（证明 floor 正确）。
- π：4270934400·D/T·rsqrt(10005)，用融合的 mul_rsqrt。
- 进制转换：缩放余数树。

**外存。**
- 结点分两种：native（常驻整棵子树）和 stored（两个孩子加一个最多 5 阶段的 StoredMergePlan）；
- io_uring；
- 最后一个 native 孩子把值交给父结点。

**浮点常数。**
- π 用 Gauss–Legendre，log 2 用 AGM，exp 有自己的泰勒和牛顿实现。
- 都不用级数代码。bit-burst 用了级数核，但没有任何公开操作调用它。

### 1.2 留下了的优化（v3 文档的数字）

| 优化 | 效果 |
|---|---|
| Common 合并共用谱（D_R 给两个积，U_L 给两个积，8F+4I → 6F+4I） | 5B π 100.7 → 91.7 s |
| 少用次数的乘积按"执行 + 自己的根表"定价（Bailey 胜过 Flat） | π 0.26–4M limb 快 21–39 %，e 3–13 % |
| Flat 根表存 1/5、IFMA 构建 | bind 8.8 → 0.17 ms，π 再 −18 % |
| 帧租约去掉 futex 争用（占 56 % 周期） | e −62–79 % |
| PSR 每 worker 至少 16384 limb 的块 | 5B 51 → 27 块，π 快 9–73 % |
| 精确后缀（剩下的区间整块精确） | Hyperdescent 执行 −7–8 %，存储 −11 % |
| 根锚定的衰减证书 | 证书损失 2–10 % → < 0.12 % |
| 叶子：64 项以内的 mul_1 批 | ArcCoth(26) 475 → 430 ms |
| Zuniga 加速 ArcCoth（m ≤ 31817 自动） | 0.51–0.91 × 泰勒/BBP |
| 按 series_work 选 log 关系式；有理 atanh 目录 | log2 选到和 y-cruncher 同一个式子；log10 −27 %，log3 −21 % |
| 计划 memo、决策日志、constexpr 模表 | query 68 → 18 ms，bind 52 → 1.7 ms |
| e 的终端：就地除、结果给视图 | 1B 钉住预算 10.9 → 5.57 GB |
| 外存：native 乘积提升、缓存谱的商 | 5B 283.8 → 261.4 s；2B 商阶段 6.09 → 4.78 s |

**对比：**
- y-cruncher（W32）：π 5B 71.7 vs 72.2 s，e 1B 2.74 vs 2.63 s。时间 ≤ 1.03 倍且 RSS ≤ 1.10 倍的联合目标一直没稳定达到。
- Arb（1 线程、1M 位）：π 7.3 vs 15.7 ms。

**否决的**（避免重复）：
- (H, C) 几何两态 ArcCoth；
- 跨分量公分母；
- 一棵有界树（时间 −3–6 % 但 RAM +25–140 %）；
- PSR 块之间缓存根表（+145 MB 只换 0.3 %）；
- 静态 CCD 权重；
- 按估计定容量；
- 固定公因子（第 3.3 节在 `bsplit-gcd.md`）。

### 1.3 问题

读代码和文档看到的，按对 v4 的影响排：

1. **配方是散在大约十处的枚举 switch，合并递推写了四遍：**
   - 有限树的 `arithmetic.cpp:476-509`；
   - 块尾合并的 `precision_merge.cpp:51-57`；
   - 外存阶段表的 `series_merge.cpp:265-275`；
   - need 规则、U 的形状和 `formula_def.cpp` 里的五个 switch。
   - 代码里用 `l.value[recipe == SBN3_SERIES_COMMON_P2B3 ? 2 : 1]` 这种下标表达式区分配方，读不出它在算什么。
2. **精度截断写了三遍**（limited.hpp、precision_merge、外存的 integer.cpp）。保护字、"P 还是 P+1"的规则散在各处。
3. **`FiniteFormula` 是一包可选回调**：bounds、normalized_bounds、serial_envelope、normalized_serial_envelope、exact_span、limit_words、split_point、batch……共 20 多项。
   - 每加一种用法就多一个回调；
   - `Formula::work` 同时决定块切分、粗分叉和并行准入；
   - work 不是纳秒，和外存的价格没法比。
4. **公式的事实散在调用方。**
   - π 的衰减 47(a−1) 和项数写在 `pi.cpp`；
   - 外存版另写在 `examples/ooc_constant.cpp`，余量还不一样；
   - 终端常数 4270934400/10005 也在例子里。
5. **硬上限：**
   - 常驻 2^28 limb（约 5.17e9 位），连外存也被它卡住；
   - PSR 块数组 128（5B 的 log 2 要 279 块，被拒）；
   - 下标 2^48，常数 < 2^128，因子 ≤ 6；
   - workers ≤ 32，plan 是定长 blob（`uint64[512]`/`[1024]`）。
6. **π 有三条管线**（级数 Chudnovsky、浮点 AGM、外存作业），**误差有两套记法**（整数侧的 error_units 和浮点侧的 ErrorMagnitude），互不相通。浮点常数用不上整数侧的 Chudnovsky。
7. **审查发现过真问题：** 静默错误的 T，以及发散级数被当成收敛（formula-service-review F1–F6）。
8. **没做完的：** 有符号的 MAC 合并（6F+3I，"正数的 MAC2 处理不了 Chudnovsky 的符号"），以及 p48 的逐素数流水线（−40 % 内存）。

## 2. v4 的原则

- **只用 v4 的公共件：** mul/sqr（规则、存谱、点积、team）、div/fdiv、fp 的 rsqrt/fsqrt、radix、bdiv。级数库自己不实现乘积、不选乘积。
- **查询纯，执行不分配：** 查询给出带精确报价的计划值，执行可以在 team 上（同 v4 其他操作）。
- **合并的代数只写一次。** 所有执行方式都读同一个描述：精确树、精度受限结点、块尾合并、以后的外存。
- **公式的事实只在公式里。** 调用方只说要哪个常数、多少位。
- **一个生产者：** 整数位（radix 输出）和 fp 常数（二进制定点加误差界）从同一次计算出来，误差用同一种单位。
- **不设与内存无关的上限：** 上限只来自内存报价和数学（下标、精度的位宽）。

## 3. 抽象

自下而上七层，每层只依赖下面的层。

### 3.1 项（`series_term`）

    P(k) = a(k)·sign_P(k)·c_P·Π_i (α_i k + β_i)^{e_i}
    Q(k)、R(k) 同形（没有 a(k)）

- **a(k)：** 不分解的多项式（如 Chudnovsky 的 A + Bk），系数是有界整数。
- **c：** 写成质数幂的积，加一个可选的大余因子。例如 640320³/24 = 2^15·3^2·5^3·23^3·29^3。这样常数没有 2^128 的限制，2 的指数直接单列，也直接给 GCD factorization 的因子表用。
- **符号：** 写成 (−1)^{s₀+s₁k}。
- **可选显式首项：** 如 Chudnovsky 的 k = 0。

配方不再由公式声明，由结构推出：
- R ≡ 1 且 Q > 0：Hyperdescent；
- R 是 Q 的一部分、分母是 2 的幂（BBP）：Binary；
- 其他：Common。

叶子的计算也由结构生成（字运算的批：线性因子逐项乘），不需要每个公式写叶子。

### 3.2 分析（`series_facts`，纯，计划时）

从项推出三类事实，沿用 v3 的分法：
- **容量：** 任一子区间 T、D、U 位数的上界。用整数位长和，每个线性因子一张"位长分段表"（v3 的 FactorBitTable）。
- **贡献：** 根锚定的衰减下界 attenuation(a)，|U(0,a)/D(0,a)| ≤ 2^{−attenuation(a)}。由它得到：
  - 给定精度的项数；
  - 每个结点要保留的字数；
  - 尾部误差。
  用区间算术的 log-Gamma 差（v3 的 LogProductEstimator），上下界分开用。
- **成本：** 区间的工作量，单位是纳秒。由 v4 乘积的实测成本（mul 规则的报价和计时）加上位数得到。只用于切分和并行，不影响界。

收敛判定和尾部证书放在这一层，并且有门。v3 审查里"发散级数被当成收敛"的那类问题，在这里用结构判定拒绝。

### 3.3 合并程序（`merge_program`）

一种配方是一张小表：
- 每个输出（T、D、U）是哪几个积的和；
- 每个积的两个操作数；
- 哪些操作数被几个积共用；
- 每个输入在哪一步之后死去（给寿命和就地复用用）。

例子：

    Common:  T = T_L·D_R + U_L·T_R    D = D_L·D_R    U = U_L·U_R
             共用 D_R（T, D）、U_L（T, U）；need 掩码决定省掉哪些
    Hyper:   T = T_L·D_R + T_R        D = D_L·D_R
    Binary:  T = T_L·D_R + D_L·T_R    D = D_L·D_R    （2 的指数另加）
    Tail:    N = T_b·D_t + U_b·N_t    D = D_b·D_t     （块尾合并，Hyper 时 U_b = 1）

执行器把一张表映射到 v4 的乘积，三种情况：
- 只有一个积：普通乘积；
- 共用操作数：存谱，一次正变换用两次；
- 两个积相加：v4 的两项点积（PQ16 的 spectrum_dot、NTT48 的 ntt48_mac，GCD 时为此做的），每个素数一次逆变换。

于是 Common 的 T 是一次点积，D_R、T_R 的谱存着，D、U 用存谱乘，总共 6 次正变换、3 次逆变换。这正是 v3 没做成的耦合合并。

v3 没做成是因为符号：MAC2 只做非负。v4 的 GCD 调整已经用"补码"把减法化成加法：u01' = B^m − 1 − u01，结果再线性修正。同一招可以给异号的两项用：
- 先按 T 两项的符号判断是加还是减；
- 是减的话，对短的一侧取补码，点积之后线性修正；
- 结果可能为负，修正时取补得到绝对值和符号。

这一点要在第 5 步验证正确性和速度。

### 3.4 结点的值（`series_value`）

    整数部分：limb*，长度，符号，2 的指数
    精确结点：完整的整数；可选 factor_set（GCD factorization，bsplit-gcd.md）
    受限结点：尾数保留 w 个字（低位丢掉，指数加上丢掉的位数），w 来自计划

- 截断只有一个函数，"保留几个字"只有一处规则，由计划给出，不是回调。
- 2 的指数统一处理：BBP 的精确指数、Chudnovsky 每项的 2^15、e 的 D 里的 2 都是同一件事。v3 的 extract_twos 单独试过、没计时收益，在 v4 里它不再是特例。

### 3.5 计划（`series_plan`，纯）

查询的输入：项、要的精度（位）、限制（内存、team 宽度）。输出一个计划值，内容是：
- **项数 N：** 由贡献事实算。
- **树：**
  - 切点按成本平滑切（v3 的 smooth log-factorial 切，时间中性、省内存）；
  - 叶批的长度；
  - 精确区域和受限区域的边界；
  - 块的切法（v3 的 PSR：p、p/2 候选，每 worker 的最小块）。
- **team：** 少数几个粗分叉按子 team 宽度分配，其余是串行子树。结点内的乘积按 mul 规则用 team（v4 的 team 运行时：分叉嵌套和 team_view）。
- **每个结点：** 保留的字数、乘积的选择（交给 mul 的查询，v4 的乘积查询已经纯且快）、存谱和点积的使用。
- **寿命：** 结点值在父结点合并后释放；孩子的值可以就地变成父结点的值（v3 的值通道和交接），由合并程序的死点决定。
- **报价：** 帧的峰值，精确。
- **可选：** GCD factorization 的策略参数。

计划值的大小随树深度变化，不再是定长 blob。v4 的其他计划也是"计划值加从 frame 取的表"，保持一致。

### 3.6 执行（`series_execute`）

- 按计划走树：
  - 叶批用字运算；
  - 合并读合并程序，调 v4 乘积；
  - 受限结点截断；
  - 块尾合并也是合并程序。
- 所有存储来自调用方给的帧，没有自己的 arena 和租约。v3 的帧租约 futex 曾占 56 % 周期，v4 的帧本来就是无锁的栈。
- team：粗分叉用 team_fork，乘积用 team_view（同 GCD）。

### 3.7 常数和终端（`constant`）

- **一个常数是：** 几个级数分量（每个是 3.1 的项）、一个线性组合（整数系数、除数），加一个终端配方。log 2 = 2A(3)、log10 的有理 atanh 组合，就是这种组合。
- **终端配方是对几个 v4 操作的组合：**
  - ratio：T/D 的一次除法（v4 div/fdiv）；
  - π：乘常数和 rsqrt(10005)（v4 fp 的 rsqrt/fsqrt）；
  - 分量组合：整数系数乘加。
- **输出两种，误差用同一种单位（最后一个 limb 的单位）：**
  - fp 常数：二进制定点 + 误差界，给 fp 层和以后的 exp/log 约化；
  - 十进制位：v4 radix，加保护分离证明舍入正确。
- **接口：** query/execute，和其他 v4 操作一样。例如 `sbn4::pi(e, out, limbs)`、`constant_query(id, precision, limits, plan)`。
- **公式目录：**
  - 第一批：π（Chudnovsky）、e、log 2；
  - 然后：ζ(3)、Catalan、log 3、log 10（代数常数如 √2 用 fp 的 sqrt，不走级数）；
  - γ 以后。
- 每个公式的项数、衰减、终端常数都在目录条目里，外存和常驻共用。

### 3.8 筛和因子（给 GCD factorization）

见 `bsplit-gcd.md` 第 5 节。这里只要求：
- 3.1 的项保留线性因子形式；
- 3.4 的精确结点能带 factor_set；
- 3.3 的合并程序有一个"合并前"的钩子。

## 4. 和 v3 相比，有意去掉或推迟的

| 去掉/推迟 | 理由 |
|---|---|
| C 的预言机/执行器回调接口（sbn3_series_*） | 只有级数库用；v4 用 C++ 的计划值和合并程序 |
| 类型化公式 | 数据公式覆盖 e、π、log；叶批由结构生成 |
| FiniteFormula 的 20 多个可选回调 | 事实层一次算出，计划里存结果 |
| 每阶段的乘积 memo、决策日志 | v4 乘积查询纯且快（mul 的计划是查表）；需要时再测 |
| 外存 | 推迟到常驻版完成；合并程序和计划要让外存能复用（不再写第四遍递推） |
| BBP 的位提取（验证用） | 推迟；可以用不同公式互相验证 |
| 浮点层自己的 π（GL）、log 2（AGM）、exp 级数 | 被 3.7 的生产者取代；AGM 路线留作对照 |

## 5. 实现顺序

每一步都有门（≤ 5 秒）和 bh 测量（对 v3 main-1008 钉频、y-cruncher）。

1. **项、分析、精确树、Common 和 Hyper 的合并程序**，用普通乘积。
   - 目标：e、π 的精确 T/D，小尺寸。
   - 门：
     - 和逐项累加的有理数比；
     - 和 v3 的 T/D 比（同公式时逐位相同）；
     - 收敛判定的正反例。
2. **受限结点、块尾合并、终端**（ratio、π 的 rsqrt 终端、radix）。
   - 目标：e、π 的全尺寸 W1。
   - bh 对 v3 和 y-cruncher。
3. **team 和寿命：** 粗分叉、乘积上 team、值的就地交接、精确报价。
   - 目标：W8/W16，峰值内存对 v3、y-cruncher。
4. **Binary 合并和分量组合：**
   - log 2（2A(3)，和 y-cruncher 同式）；
   - 有理 atanh、Zuniga 加速；
   - ζ(3)、Catalan。
5. **点积合并**（3.3 的 6F+3I，含异号补码）。用交替 A/B 对第 3 步。
6. **GCD factorization**（bsplit-gcd.md 的 M1–M3）。
7. **以后：** 外存；bit-burst exp/log（同一个引擎，叶子是大分子，"参数化叶子"）；p(n)；γ。

## 6. 开放问题

- **符号和点积：** 补码化减法后的修正成本、结果为负时的处理，在第 5 步定。
- **块切法：** v3 的 PSR 规则（p、p/2、16384·workers、9/8 滞后）是对 v3 乘积调出来的。v4 的乘积成本曲线不同，要重新测，而且和 GCD factorization 互相影响（块分大一点能约得更多）。
- **叶批的上限：** v3 的 64 项、3 个字一项，按 v4 的 mul_1 和 u52 核重新定。
- **成本模型：** 用 mul 规则的报价（字节）还是实测纳秒表。v3 的教训是代理单位没法和外存价格比，所以 v4 从开始就用纳秒。
