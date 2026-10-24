# 乘法与平方的接口（定稿）

状态：2026-10-24 定稿。主人："Please decide the design of the final dispatch API yourself. Focus on max efficiency and lowest overhead."
实测和探针在 `bench/runs/2026-10-24_api`。

## 1. 接口

调用者只包含 `src/api/mul.hpp`，命名空间 `sbn4`：

| 函数 | 作用 |
|---|---|
| `status mul(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn[, tu])` | 一次调用，任意尺寸，两个操作数可以任意顺序；`b == a` 且 `bn == an` 时按平方算 |
| `status sqr(const exec &e, limb *r, const limb *a, size_t n[, tu])` | 平方 |
| `mul_query(an, bn, square, limits, plan[, tu])` | 纯查询：计划和确切报价（帧字节、team 宽度、工作线程栈） |
| `mul_execute(plan, e, r, a, b[, tu])` | 按计划执行，不会失败 |
| `mul_describe(plan)`、`mul_algorithm_name(algorithm)` | 计划跑的是什么：算法、宽度和参数 |

- **存储（契约 01）：** r、a、b 都由调用者提供，r 不能和操作数重叠。临时量从 `e.stack` 取，返回前回退。
- **线程：** 用 `e.team` 里的 rank，宽度由规则决定：an+bn < 1536 不用 team，PQ16 最多 8 个 rank，NTT48 最多 32 个。`region::exec()` 给出区域的值栈和整个 team。
- **失败（契约 02）：** 只有两种：
  - `insufficient`：帧放不下最小的一级，`needed` 报出它的报价；
  - `unsupported`：超出 NTT48 的数学上限。

  失败时 r 不动。S 级从不失败。
- **调优表 `tu`：** 默认是编进库的那张。`tuning_install` / `tuning_load` 装入的表也可以传入（契约 05 的计划键）。

## 2. 分派

1. **an、bn 都不超过 8：** 内联一次跳表。平方用 `sqr_fixed`，其余用 `mul_small`。
2. **两边都在 u52 阈值以内**（mul 225，sqr 285）：尾调用 `mul_s` / `sqr_s`，不用帧，也不查询。
3. **其余：** `plan::mul_fresh`。
   - 先查一次调优表得到路由，再算第一级的报价，和帧的剩余空间比较。放得下就直接执行，不构造计划值。区域的值栈上，每次调用都走这条路。
   - L 级（NTT48 有自己的查询和阶梯）以及预算阶梯的后几级，经 `mul_query` / `mul_execute`。
   - 两条路的规则和报价完全相同：都用 `route_first` 和 `routed_need`。门禁让 fresh 调用在恰好等于报价的帧里运行（帧末接 PROT_NONE 页），所以首级报价和执行时实际取用的字节是一致的。

## 3. 取舍

- **平方单独一个入口：** 不靠比较指针来判断，阈值也直接按平方取：8 以内跳表，285 以内 u52。`mul(a, a)` 仍然按平方算，和 GMP 的 `mpz_mul` 一样。
- **计划层的函数用 using 导出，不再包一层：** 包一层的话，`exec` 在 `sbn4` 里、`mul_plan` 在 `sbn4::plan` 里，不加限定的调用会经 ADL 同时找到两个同签名的函数，编译报二义（`mul_gate` 编译时就碰到了）。
- **不做 C ABI：** 内联的小尺寸路径必须在头文件里。C ABI 等契约 08 定了再说。
- **运行时不再检查调优表项能不能跑这个形状：** 用到的每张表都已经过 `tuning_check`：
  - 每个 PQ16 表项覆盖它区间里的每种拆分（`tune_pq16_covers`）；
  - 每个 fold 区间都落在它的 fold 范围内；
  - 默认表由 `tuning_gate` 检查；调优例程按形状的容量建表。
  
  所以 `route_rule` 去掉了 `pq16_supported` 和 fold 范围的检查，改成 `SBN4_CHECKED_INVARIANT`，只在 checked 构建里每次调用都复核。这两项原来占 PQ16 查询的三分之一。
- **调用者的机器栈：** 仍然不在 `mul_plan` 里（team-api.md §9 已记下）。

## 4. 实测（W1，CPU 3，交替进程）

| 项目 | 之前 | 现在 |
|---|---|---|
| 1–8 limb：`sbn4::mul` / `sqr` 对直接调内核 | 差 ≤ 0.1 ns | 同 |
| fresh 比持有计划的 execute 多出的时间，300 limb | 72 ns（3.4%） | 17 ns（0.8%） |
| 同上，600 limb | 77 ns | 16 ns |
| `mul_query`，PQ16 尺寸 | 40–54 ns | 34–53 ns |

- fresh 调用的 A/B（6 轮）：
  - mul 226–600 limb：0.97–0.99；
  - sqr 286–300 limb：0.96；
  - 其余尺寸：0.99–1.01。
- 16384 limb 的 mul 两边都是双峰，按进程分成约 184 µs 和约 203 µs 两种。再交替跑 16 轮，快的一峰是 184.3 对 184.6 µs，不是回退。
- bh 上 1–4 limb 的 mul 和 sqr 比 GMP 慢（mul 1.02，sqr 1.36）。原因在驱动的计时循环里：每次调用都要写一份约 200 字节的执行记录，库本身不慢。新的 `v4.mul` 只计时库调用。

## 5. 修正：NTT48 在报价处被拒

- **问题：** `mul_query` 的 NTT48 预算阶梯先从预算里扣掉最坏情况的工作区对齐（2 MiB），再交给 NTT48 的阶梯。限额正好等于计划自己的报价时，查询被拒，`needed` 多报约 2 MiB。工作区按 64 或 4096 对齐的线性计划都这样：W1 上如 300k、1M limb；W2–W16 从 71k limb 起。fold 计划不受影响，它的报价本来就是按帧精确比较的。用报价大小的帧调用 fresh 入口，结果也是 `insufficient`。
- **修法：** `ntt48_limits` 加了 `frame_takes` 和 `frame_extra`，NTT48 的阶梯直接按调用者的帧给每个候选计价（`ntt48_frame_takes` 加输出拷贝），各候选用自己的对齐。
- **门禁：** 每一级的报价作为限额时，必须得到同一个计划，W1 和 team 都查。fresh 调用在恰好等于报价的帧里运行。

## 6. bh 上的标注

每个点都带 facts（`bench/perf/mul_facts.py`，作为规格的 facts_tool）。值来自驱动的查询：用计时调用同样的限额调用 `mul_query` 得到计划，再交给 `mul_describe`。

- **算法：** 用 bh 的 mul 编号：
  - 1 Bailey NTT，2 Flat NTT，3 scalar（v4 的基例），4 u52，5 PQ16 FFT；
  - 两种 fold 用名字写："PQ16 FFT fold"、"Flat NTT fold"。
- **参数：**
  - 都有：workers（实际用到的 rank 数）、trunk_bits（PQ16 的数字位数，或 NTT48 的 trunk 位数）；
  - PQ16：codec（0 PFA/PQ，1 CT/PQ，加 8 表示平衡数字）；
  - NTT48：np（素数个数）；Bailey 还有 C 和 M2。

PQ16 的变换长度（N、radix）只出现在查询记录的 geometry 里，因为 bh 没有对应的 fact 键。
