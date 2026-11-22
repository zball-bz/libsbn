# Team 与多线程写法：方案评估

状态：草稿（2026-10-22），等主人定。数字出处：
- `bench/runs/2026-10-22_mt`：夜间报告、`claude/README.md`、`claude/teambench`、`claude/plan`；
- Codex 的 M1–M3 验收（`mt-codex` 分支 `codex/M1..M3`）；
- bh：v4-1022a 和 y-cruncher 的 W1–W8 记录（`bench/runs/2026-10-22_bhmt`、`2026-10-22_ycmt`）。

## 0. 建议（一句话版）

**内核里写多线程**
- FFT 这类内核用 SPMD 区域加屏障，这是现在 `core/pq16/avx512/mt.hpp` 的写法。
- 简单的 O(n) 循环（fold 组装、规约、进位修复）用一个建在 team 上的 `team_for` 小工具。
- 不引入工作窃取任务池。
- **子 team 已经实现**（主人 2026-10-22：API 宜早定）：`team_view` 视图加 `team_fork` 二分，可以嵌套，各部分有自己的屏障。见 §8。

**team 交给计划层的方式**
- 查询拿线程上限，按规则把每个子乘积的宽度写进计划（契约 05 已定）。
- 执行时显式传一个小的执行上下文 `exec{frame&, team_view}`，代替现在的 `frame&`。
- 新鲜调用的服务入口把“查询 + 执行”合在一起，接收 `exec` 和线程上限。
- 核心层和计划层不读线程本地状态。值层（08）如需“当前上下文”，按设计文档用 `constinit thread_local` 裸指针，每个语句最多读一次。

## 1. 已定的约束

- **契约 01**：核心层和计划层只接受指针加长度、计划、表句柄；不读上下文，不读线程本地状态。门禁检查目标文件里没有 TLS 重定位。
- **契约 02**：
  - 线程是资源。查询的输入有线程上限，输出要报 Team 宽度和工作线程栈。
  - 报价是确切上界，执行不因资源失败。
- **契约 05**：
  - 查询拿到线程上限后，由规则决定实际宽度，小尺寸用 1 个线程。
  - 实际宽度写进计划，阈值表按宽度分档。
  - 作业 DAG 只把检查点、外存位置、线程划分展开成节点。
- **设计**（`allocation-needs.md`、`result-memory.md`）：
  - Team 工作线程由计划切出子帧，默认没有值栈；
  - “全局”要做成用户显式创建的对象。

所以“隐式的全局线程池”（FLINT 的做法：全局设定线程数，函数内部按需向全局池要线程）和“线程本地的当前 team”在核心层、计划层都不可用。下面只比较还剩下的方案。

## 2. 决定取舍的实测代价

| 项目 | 数值（w8，CCD 内） | 出处 |
|---|---|---|
| 空 region（派发 + join） | 124–132 ns（w4 约 100，w2 约 90） | teambench v3、v4 |
| central 屏障 | 168–185 ns（w4 约 100） | teambench v1–v4 |
| fork（w8 对半，两部分都空） | 130–170 ns；一直二分到单个 rank 的整棵树 400–440 ns | teambench v4 |
| 调用方算了 5–20 µs 后的 region | 200 ns（worker 在自旋） | teambench v3 |
| worker 在 MWAITX 里时的 region | 约 450 ns | teambench |
| worker 已 park 时的 region | 5.4–5.6 µs；提前 ≥5 µs 调 `team_wake` 时 460 ns | teambench v3 |
| 一次 PQ16 team 乘积的同步 | 1 个 region + 3 个屏障，约 0.7 µs | mtprof |
| 小尺寸的瓶颈 | 频谱在核间搬运，约 100 GB/s（N8192 W8：每阶段每 rank 约 2.2 µs） | `claude/README.md` |
| 值得上 team 的最小乘积 | an+bn ≥ 1536 limbs；更小的放在 team 上反而慢 4–8% | Codex M2，`plan/results.txt` |
| y-cruncher（任务池）的多核收益 | 16384 limbs 以下没有；16384–32767 为 1.2x | bh，`2026-10-22_ycmt` |
| v3 引擎的每阶段 fork-join（`_w`） | 输出串行，块数少（n 16384 时 4–8 块），W8 估计最多约 3x | `claude/README.md` |

结论：
- 同步开销已经降到每次乘积 1 µs 以内；
- 决定小尺寸效率的是数据搬运和串行部分；
- 任务调度类方案在 2048–16384 limbs 这段要付出的代价，从 y-cruncher 的数据看太大。

## 3. 问题一：内核里的多线程怎么写

| 方案 | 每次乘积的同步代价 | 小尺寸（2k–16k limbs） | 结果确定性 | 和“确切报价”契约 | 工程量 | 适用 |
|---|---|---|---|---|---|---|
| **A. SPMD 区域 + 屏障**（现行 vx rows） | 1 个 region + 每阶段 1 个屏障，约 0.7 µs | W8 2.1x（2048）到 4.1x（8192），M3 验收 | 逐位一致，静态划分 | 每个宽度的 scratch 有闭式公式 | 每种形状要专门写划分 | FFT 内核：PQ16，以后的 NTT48 |
| **B. 每阶段 fork-join / parallel_for**（v3 `_w`） | 每个阶段一个 region，约 0.15–0.3 µs × 阶段数 | 块太少时分不满 8 个 rank；不并行的部分（输出）成为瓶颈 | 逐位一致 | 可以报价 | 小，写法直接 | O(n) 的辅助循环 |
| **C. 工作窃取任务池**（Cilk/TBB；y-cruncher 的 push pool） | 每个任务约 µs 级；动态 | y-cruncher 在 16384 以下不拆任务，拆了也不赚 | 结果确定，调度不确定 | 每个任务的 scratch 要么动态分配，要么按最坏情况预留，和确切报价冲突 | 要一套调度器 | 极大的不规则递归（作业层），库内不需要 |
| **D. 子 team（rank 区间视图）** | 同 A，各子 team 有自己的屏障状态；fork 一次 130–170 ns | 让两个独立子任务同时跑，比如 fold 的环积和 mullo | 逐位一致 | 资源相加，可以报价（契约 05：同时存活的部分相加） | 已实现（§8） | 作业层的并行子树（binary splitting）；fold 内部的并发 |

建议：
- **A 用于内核**，现在已经实现，而且实测最好；NTT48 的 MT（计划第 4 步）沿用这种写法。
- **B 作为 A 上的小工具** `team_for(exec, n, grain, fn)`：内部是一个 region，按 grain 静态切分，只用于 O(n) 的辅助循环。它不另起线程，也不另设调度器。第二个问题（wraparound）里会用到它。
- **D 已经做了**：原先建议推迟到作业层有需求时再做。主人指出 binary splitting 之类的作业会让 0–3、4–7 各跑各的子树，这类 API 早定比晚定好，所以现在就进了 team 运行时，见 §8。A 和 B 都写在视图上，所以子 team 里同样能用。
- **C 不做**：它和确切报价、无隐藏分配这两条冲突，在我们关心的尺寸上也没有收益。

## 4. 问题二：team 怎么交给计划层

| 方案 | 写法 | 和契约 | 嵌套调用（mullo → mul → PQ16） | 宽度由谁定 | 评价 |
|---|---|---|---|---|---|
| **1. 末尾默认参数**（`mt-plan` 的 `team_use{team*, width}`） | `plan::mul(frame&, ..., tu, team_use)` | 不违反，但宽度由调用者给，不是规则定；team scratch 的预留是“有空间就用”，不是确切报价 | 一路往下传 | 调用者 | 原型可以用，定型不合适 |
| **2. 执行上下文对象** | `exec{frame &stack; team_view team;}`，计划层入口收 `exec&`，代替 `frame&` | 符合：资源显式传入，不读隐藏状态 | 天然往下传，子帧和子 team 都从它切出来 | 计划（见方案 3） | 推荐，作为执行时的形参 |
| **3. 宽度写进计划** | 查询收 `limits{bytes, threads}`，计划里记录每个子乘积的宽度和 team scratch 报价 | 就是契约 05 的条款 | 计划是一棵小树（或 O(1) 规则），执行时按计划取宽度 | 规则加按宽度分档的调优表（P3） | 推荐，作为宽度的来源 |
| **4. 线程本地的当前 team** | 计划层自己去读 TLS | 违反契约 01，门禁也会拒绝 | 隐式 | 运行时 | 核心层、计划层不可用；值层可以，见下 |
| **5. team 挂在 region 上** | `region_options.threads`，计划层从 region 取 team | region 本身是用户显式创建的全局对象，可以接受；但计划层入口现在收的是 `frame`，不是 region | 需要把 region 传下去 | 计划 | 可以作为方案 2 的来源：region 拥有 team，`exec` 从 region 构造 |

建议：**2 + 3，并以 5 作为 team 的拥有者**。
- **用户层面**：创建 region 时可以一起建 team（宽度、CPU 列表、栈）。team 的栈和存储在 region 内或调用者提供的存储里，报价进 region 的查询。
- **查询**（中等尺寸，O(1) 规则，不失败）：`mul_query(an, bn, limits)` 返回计划和资源向量。计划里记录：
  - 路线；
  - 每个 PQ16 子乘积的宽度（有 team 时，W1 形状不能切分就改用可切分的替换形状，规则同 `pq16_team_shape`）；
  - team scratch 的确切报价（各子乘积按宽度的 rows 缓冲取最大值）。
- **执行**：`mul_execute(plan, exec, r, a, b)`。服务入口 `plan::mul(exec&, ...)` 等于“查询 + 执行”合在一起，限额取 team 的宽度。
- **只读一次**：每个顶层入口在开头调用一次 `team_wake`，把 park 的唤醒（约 5.5 µs）藏在路由和建表后面。
- **值层（08）**：可以用 `constinit thread_local` 指向当前 `exec`，每个语句读一次后显式传给计划层。核心层和计划层仍然不读 TLS。

和 `mt-plan` 原型的差别：
- 宽度改由规则决定，不再是“调用者给多少就用多少”；
- team scratch 进入确切报价，不再是“看 frame 有没有空间”；
- 入口形参从 `(frame&, ..., tuning, team_use)` 收拢成 `(exec&, ...)`，tuning 仍作为显式参数（调优表 A/B 要用）。

## 5. 宽度规则（P3 的内容）

先用已有的验收数据定第一版，以后由 bh 的多核记录补齐：
- an+bn < 1536：1 个线程（M2/M3）。
- 宽度 ≥4：W1 形状不能切分时，换成可切分的最便宜形状；宽度 2 只在模型代价比 ≤1.3 时替换（M3：W2 保留的尺寸从 86 增到 118 个）。
- 连续调用、容量 8：从 2048 limbs 起取满宽度（M1、M3：166 个点全部保留 T8）。
- park 之后的首次调用不另设门限，靠入口处的 `team_wake` 处理。M3 里 park 条件下 166 点中 120 点保留 T8；`team_wake` 的正式效果还没有单独测过。

## 6. 主人的决定（2026-10-22）

1. 计划层入口改用 `exec`（代替 `frame&`），team 由 region 拥有：**同意，已实现（§9）**。
2. 查询的 `limits` 里加线程上限，计划记录宽度和 team scratch 报价；mul 的查询和执行拆开：**同意，已实现（§9）**。
3. `team_for` 小工具：不急，只是增加功能、不改接口，等第二个用户（第二段手写切分的 O(n) 循环）出现时再加。
4. 子 team（方案 D）：现在就做（§8）；作业层并行等作业层本身。

## 7. wraparound（fold）的并行开销：实测和处理

- **v4-1022a 驱动组合**（bh 里现在的多核记录）：fold 的 mullo 是串行的，71468 limbs 处 W8 只有约 2.1x，y-cruncher 在这一段反超。这是计划层没有 team 造成的。按第 4 节的方案把 team 传进计划层，这个问题就会消失。`mt-plan` 原型（Codex M3 验收）在这里是 4.33x。
- **原型里 fold 在 W8 下的拆分**（`bench/runs/2026-10-22_mt/claude/plan/results.txt`）：

| n limbs | 整体 | 环积 | mullo | 组装 |
|---|---|---|---|---|
| 71468 | 327 µs | 188 µs | 109 µs | 7.8 µs（串行） |
| 17867 | — | — | 22.7 µs（W1 30.7，只快 1.35x） | — |

  17867 处 mullo 几乎不加速，因为 W1 的调优表在这里选了 Mulders（k 2966，β 0.90），它的交叉项在调用线程上串行。
- **已做**（`mt-plan` 6f5c5de）：
  - 有 team 时，凡是完整乘积能上 team 的地方，mullo 都改用完整乘积。实测 W8 下完整乘积在每个 k 上都最快。
  - 组装 `fold_bnm1_team` 分到各 rank 上：每个 rank 先处理自己那段借位链，屏障之后再修正借位。
  - 门禁里有构造的边界用例，变异测试能抓到错误。
  - 效果：17867 mul −6%、sqr −5%；65536 −2.5%；71468 mul −3.5%、sqr −4.7%。
- **剩下的**：大尺寸时 mullo 那次乘积（71468 处相当于一次 56k limbs 的乘积）约占整体的三分之一，它在 team 上已经跑到约 4x。要再降，只能改 fold 本身的算法，例如用第二个环做 CRT，这超出了开销处理的范围，需要另行设计。

## 8. 子 team：视图和 fork（已实现，`mt` 分支）

主人（2026-10-22）：“提前留 team 可配置 / team 可 split 还挺重要的。比如之后实现 binary splitting，有可能 0–3 核、4–7 核各自运行各自的任务。这种 API 的确定应该早比晚好。”

**接口**（`src/team/team.hpp`）
- `team_view{team *t; unsigned base, width;}`：team 的 rank `base .. base+width-1`，由 rank `base` 的线程领导（leader）。`t == nullptr` 表示只有调用者自己。
- `team_run(view, fn, ctx)`：在视图的各 rank 上跑 `fn(ctx, rank, width)`，rank 从 `base` 起算；里面用 `team_barrier(view, rank)`。
- `team_fork(view, split, fn, ctx)`：两部分同时跑。`fn(ctx, 0, [0, split))` 在调用者线程上跑，`fn(ctx, 1, [split, width))` 在 rank `base+split` 的线程上跑，各自是自己那部分的 leader；两部分都返回后 `team_fork` 才返回。部分里可以再 fork，也可以 `team_run`。没有 team 或视图只有 1 个 rank 时，两部分在调用者上先后执行，每部分都是只有调用者的视图。
- `team_wake(view)`：提前唤醒视图里已 park 的 rank。
- `team_all(t)`、`team_part(view, first, width)` 构造视图；`team_regions(t)`：rank 0 领导过的 region 和 fork 数（诊断用，代替原来直接读 `t->epoch`）。
- 原来的 `(team*, width)` 重载保留，等于视图 `{t, 0, width}`，现有的 PQ16 内核和 fold 代码不用改。

**规则**
- leader 只在视图的其他 rank 空闲时发起 region 或 fork（不能在占用这些 rank 的 region 或 fork 部分里面发起）。checked 构建检查两件事：发起者是 rank `base` 的线程；视图里其他 rank 都已确认上一个交给它的 region。
- 第二部分的 leader 代码跑在那个 worker 的栈上（`team_options::stack_bytes`），所以作业层的报价要把这部分栈算进去（契约 02：查询报工作线程栈）。
- 两部分同时存活，各自的 frame 和 team scratch 相加（契约 05）。将来的 `exec` 在 fork 时同时切分 team 视图和 frame。

**实现**
- 每个 rank 有一个槽位，只在它当 leader 时使用：自己的 central 屏障（`arrive[s]`、`release[s]`）。region 计数放在 leader 自己的 rank 行里，因为槽位 s 的 leader 永远是 rank s 的线程。同时运行的部分不共享任何被写的行。
- region 的令牌是 `(槽位 << 48) + 槽内编号`，在整个 team 里唯一。worker 等自己邮箱里的令牌变化，做完后用同一个令牌确认，所以不管是谁领导都一样。屏障编号是 `(编号 << 16) + 序号`，在槽位内单调，屏障状态不用重置。
- fork 的第二部分作为“只有 1 个 rank 的 region”交给那个 rank，经一个跳板函数调用 `fn(ctx, 1, 子视图)`。fork 时一次唤醒整个视图里已 park 的 rank。
- 屏障只保留 central 一种：gather 和 dissemination 每个 rank 一行，在子 team 之间会冲突，实测也不比 central 快（teambench v1、v2），已删除。

**内存布局**：屏障对行的位置很敏感，详见 `bench/runs/2026-10-22_mt/claude/teambench/results-v4.txt`。
- 第一版把槽位做成 256 字节的结构（arrive、release 在一起）：w8 central 屏障在不同进程间 204–262 ns，旧版稳定在 181–190。
- 把 arrive 和 release 在 128 字节行对里的上下位置对调：233–237 ns，和 v3 记录里的 239–244 一致。
- 最终采用的布局：每个热行在 4 KiB 页内的偏移、在行对里的位置都和拆分前相同（槽位 0 的 arrive ≡ 128、release ≡ 192，mail、ack、rank 也照旧）。

**实测**（teambench v4 的最后一轮，CCD1 12–15、8–11，锁频 4.55 GHz；拆分前后的运行时交替跑，各 8 次，代码都按 64 字节对齐编译；取中位数）

| 项目 | 拆分前 | 现在 |
|---|---|---|
| 空 region w2 / w4 / w8 | 89 / 100 / 128 ns | 88 / 103 / 132 ns |
| central 屏障 w2 / w4 / w8 | 36 / 108 / 184 ns | 37 / 106 / 178 ns |
| caller 算 5–100 µs 后的 region（worker 自旋 2 µs 后进 MWAITX），w8 | 450 ns | 390–410 ns |
| park 后的 region，提前 ≥10 µs 调 `team_wake` | 460 ns | 470 ns |
| fork w8 对半，两部分都空 | — | 164 ns |
| 一直二分到单个 rank 的 fork 树（w8，7 次 fork） | — | 428 ns |
| w4 空 region：rank 0 领导 / rank 4 领导（在 fork 里） | — | 105 / 106 ns |
| w4 屏障：只有一半在跑 / 两半同时跑 | — | 108 / 116 ns |
| w5 屏障，rank 3 领导（奇数槽位） | — | 128 ns |

结论：
- 整 team 的 region 和屏障和拆分前持平，差别在进程间的波动之内（同一臂各次之间相差 10–40 ns）。
- 两个子 team 同时跑屏障，只比单独跑多约 8 ns。
- 一次 fork 的代价和一个空 region 相当。
- park 后、提前不到 5 µs 调 `team_wake` 的情形由 futex 唤醒决定，两版都在 2–3 µs 之间波动，没有可比的差别。

**门禁**（`tests/gate/team_gate.cpp`）
- 每个视图 (base, width) 都跑 region：每个阶段看到上一阶段所有 rank 的写入，每个 rank 跑在自己的 CPU 上，视图外的 rank 不参与。
- 随机拆分点的嵌套 fork 树：每个节点在 fork 前后各跑一个带屏障的 region；两部分互相等待对方开始（最多 1 s），所以串行的 fork 会超时；检查调用次数、最大深度和 `team_regions` 计数。
- MXCSR 传到 worker 和 fork 的第二部分。
- park 测试里加入随机的 fork 和随机视图的 `team_wake`。
- native、checked、asan、tsan 都通过；`pq16_team_gate` 在四种构建下也通过。
- 两个变异测试都会让门禁失败（超时）：屏障都用 0 号槽位；fork 先跑完第二部分再跑第一部分。

## 9. exec 与 mul 的查询/执行（已实现，`mt-plan`）

主人（2026-10-22）问三条决定的必要性，听完后说“可以，改吧”：第 1、2 条现在做，第 3 条等需要时再做。

**执行上下文**（`src/team/exec.hpp`）
- `exec{frame &stack; team_view team;}`：计划层入口收 `const exec &`，代替原来的 `frame&` 加尾部默认参数 `team_use`。嵌套调用不会再因为漏传 team 而悄悄串行。
- `exec_fork(e, split, bytes0, bytes1, fn, ctx)`：同时拆分 team 视图和帧，两部分各用自己的帧（后进先出的帧不能同时服务两个部分）。第二部分跑在 worker 的栈上。
- `region` 可以持有 team：`region_options.team` 给出宽度、CPU、栈和等待参数；team 的控制块和栈放在表段之后，和区域一起创建、一起销毁；`region::exec()` 返回值栈加整个 team。创建 team 失败时，区域按 team_prepare 的状态失败，不留下任何东西。

**mul 的查询和执行**（`src/plan/mul.hpp`）
- `mul_query(an, bn, square, mul_limits{memory_bytes, threads}, mul_plan &, tuning)`：纯函数，不分配。
- `mul_plan` 144 字节，平凡可拷贝，没有填充，可以逐字节比较。内容：
  - 路线和形状（含 team 替换形状），宽度，线程上限，预算阶梯走到哪一级；
  - 帧的确切报价，worker 栈；
  - 顶层乘积的表和 scratch 字节；NTT48 的计划。
- `mul_execute(plan, exec, r, a, b, tuning)`：不失败。
- `plan::mul(exec, ...)`：最小的 S 级内联，其余等于“查询 + 执行”，限额取帧的剩余空间和 exec 里 team 的宽度。

**宽度规则**（`team_width_for`）
- an+bn < 1536 limbs 不用 team；否则取上限之内 PQ16 切分支持的最宽宽度（8、4、2）。
- 形状由该宽度实测的路由表决定（§10）。最初是“W1 形状不能切分就按代价模型换形状”（宽度 2 只在代价比 ≤ 1.3 时换），后来被实测表取代。
- 折回乘积的环、拼接（k ≥ 4096）以及 mullo 里的每个乘积，各自按同一条规则。

**报价**
- 每个执行函数旁边有一个镜像的报价函数：`mul_need_of`、`folded_need`、`mullo_need`、`mullo_by_need`。它们按同样的规则、同样的 take 顺序算峰值，每次 take 都按最坏对齐计。
- 组合运算的计划只存本层的决定，折回里的子乘积在执行时按同样的纯规则重算（契约 05）。
- 预算阶梯有三级：用 team 的 scratch → 在 team 上只用串行 scratch（切分仍并行，输出串行）→ 只用调用者。三级都放不下时返回 `insufficient`，needed 取最小的一级。
- NTT48 没有 team 版本。它自己的阶梯拿到的预算，是调用者的预算减去对齐和非对齐输出的拷贝。
- worker 栈：在涂色的栈上实测，最多 29,008 字节（含线程描述符），报 64 KiB。

**为了让报价确切而改的行为**
- mullo 不再按数据去掉高位为零的 limb：原来执行路径取决于操作数的值，报价没法确切。这只影响高位恰好为零的输入的速度。
- mullo、mullo_by 的“平方”改为显式参数，原来靠指针相等判断。
- 原型里“帧有空间就用 team scratch，没有就悄悄降级”的做法去掉了：scratch 和宽度由查询决定，写进计划。
- 帧不够时，M 级现在也返回 `insufficient`，原来会写越界。

**门禁**
- mul_gate：66 个报价，覆盖 S、u52、PQ16 线性和折回、NTT48，以及平方和不平衡形状。
  - 每个都在恰好等于报价大小、末尾接 PROT_NONE 页的帧里执行，结果正确，没有分配。
  - 同一查询调用两次，结果逐字节相同。
  - 限额比报价少 1 字节时，要么选出更小的计划，要么返回 insufficient，并且按报出的 needed 能查询成功。
  - 峰值 / 报价在 0.80 到 1.00 之间。
- mul_team_gate：
  - team 宽度 2 和 4 下做同样的报价检查；限额少 1 字节时，24 个情形里有 23 个走到阶梯的第二级，执行结果正确。
  - 查询报出的宽度是调用实际用到的 rank 数的上界。
  - `exec_fork` 把 4 个 rank 拆成两半，同时各算一个乘积，每半有自己的帧。
  - worker 栈在报价以内。
- region_gate：区域持有 team，以及三种创建失败。
- 以上门禁在 native、checked、asan、tsan 四种构建下都通过，全部 16 个原生门禁也通过。

**实测**（`bench/runs/2026-10-22_exec`，ab.py，成对随机布局，锁频）
- 决策和原型相同，所以只核对拆开以后的开销。
- W1：1.001 ± 0.002，没有路线族被标记。
- W8 的 `plan::mul`：跑了 3 次，mul 1.002 / 1.003 / 0.999，sqr 1.008 / 0.989 / 0.991。偶有单次偏离，都没有复现。
- 结论：查询/执行拆开以及报价计算，没有带来可测的开销。

**还没做的**
- 调用者自己的机器栈还没进 `mul_plan`（契约 02 的“栈”一项；NTT48 的计划里有）。
- `team_for`（见 §6）。
- 按宽度分档的调优表、去掉运行时的形状替换：已做（§10）。

## 10. 按宽度实测的路由表（已实现）

主人（2026-10-22）问能不能让多线程的 PQ 曲线也平滑，同意先做这一项。实现和测量记录在 `bench/runs/2026-10-22_widths`。

- **表**：调优表多了 2/4/8 线程的 mul、sqr 路由，从总长 1536 起；blob 升到 v5。
- **运行时**：`route_mul(…, width)` 查该宽度的表，原型里按代价模型替换形状的做法去掉了。
- **调优例程**：带 team 运行时，对每个宽度测以下候选：
  - 能拆分的线性形状、环能拆分的 fold、该宽度下的 fold 修正 C_w(k)，都在 team 上测；
  - 其余形状、u52 和 NTT48 用同一进程里测的串行时间。
  
  测两遍：第二遍带着第一遍得到的宽度表重测，这样 fold 里 mullo 的乘积也按宽度表选形状。
- **默认表** `tuning-2026-10-22w`：单线程部分仍是 21d，宽度表来自一次 CCD1 上 8 线程的调优运行。

**结果**（A/B，成对随机布局，锁频；基线是 v4-1022b 的代码）
- 速度：W2 0.89–0.92，W4 0.93–1.00，W8 0.96–0.98；单线程 128 limbs 以上不变，1–8 limbs 快 12–40%（顺带修好了 exec 带来的回退）。
- 平滑度，相邻 1/8 倍频程台阶的均方：

| | v4-1022b | 现在 |
|---|---|---|
| W2 | 20% | 8.4% |
| W4 | 14% | 9.9% |
| W8 | 10.7% | 10.1–10.8% |

单线程同样的点上是 5.4%。

**W8 剩下的台阶**（最大 ×1.3）有两个来源，换表解决不了：
- 总长 16384 以下可拆分的变换尺寸太稀（非经典的奇数 radix 不能拆分）；
- fold 的修正在 8 个核上的并行效率远低于环。

对应的两项后续工作：用拆分 team 让 fold 的 mullo 和环同时跑；让更多形状能拆分。

## 11. fold 的修正在 team 上并行（已实现）

主人（2026-10-22）同意试第 2 项：让 fold 的修正在多线程下也并行起来。记录在 `bench/runs/2026-10-22_mullo`。

- **原想法不划算**：用拆分 team 让 mullo 和环同时跑，环会从 8 个核退到 4 个，环多出的时间远超修正本身。
- **实际做法**：
  - `plan::mullo_rows`：把短乘积按行块拆到 team 上，每个核算一块完整的 u52 乘积，再按列段相加。
  - 新增短乘积方法 rows，以及各宽度自己的短乘积表（调优表 v6）。
  - 调优例程在每个宽度下实测 full、u52、rows、Mulders 四种方法。
- **rows 的效果**：W8 下 k 约 200–1000 时比串行快 2 倍左右，W4 下快 1.1–1.8 倍，W2 不划算。fold 点（如 4871）在 W8 下快 15%，在 W4 下快 8%。
- **教训**：调优例程测的是热调用，每次重跑都会在候选接近的地方重新选择，有对有错（v4-1022d：W8 mul 的平滑度从 6.9% 变差到 8.0%）。所以默认表（22y）沿用 v4-1022c 已验证的宽度路由，只换上这次实测的短乘积表。这样做之后 A/B 没有任何路线族变慢，bh 上平滑度 W8 mul 6.9%→6.5%、W2 sqr 6.8%→5.5%。
- **W8 剩下的台阶**：
  - 两个可拆分变换之间缺中间尺寸（如 M3-98304 到 M1-131072），即第 3a 项要解决的；
  - k > 1024 的 fold 修正（rows 的上限）。


## 12. 工作线程栈：保护页和实测（重构 R2，2026-11-11）

记录在 `bench/runs/2026-11-11_backstops`（表 `worker_stack.txt`）。

**保护页**
- 每个 worker 栈下面有 256 KiB 不可访问的地址（`team.cpp` 的 `guard_bytes`）。越过栈底的 worker 在这里出错，不再写进下面那个
  worker 的栈顶（glibc 把线程描述符放在那里），或者 rank 1 下面的控制块。
- 保护页在调用者的存储里：`team_storage_bytes` 每个 worker 多算 256 KiB；`team_prepare` 用 mprotect 把它们设成不可访问，
  `team_destroy` 恢复成可读写（准备到一半失败时也恢复）。不分配，不改签名，不改契约。
- 为什么是 256 KiB，不是一页：构建没有 stack-clash 探测，比保护区大的一帧会整个跳过它。库里最大的固定帧是 153 KB
  （`series::exp_basis_query`），worker 上会跑的 NTT48 `emit_chunk_w` 是 138 KB；256 KiB 盖住它们，也盖住默认栈大小以内的任何一帧。
- 存储不接受 4 KiB 保护时（调用者自己的 hugetlb 页），一个都不设，`team::guarded` 为 false，只剩 checked 构建的保护字检查。区域里的
  team 总有保护：hugetlb 区域把 team 那一段换成 4 KiB 页（`allocation-needs.md` §8 的"区域的保护"）。
- 代价：
  - 区域里 team 那一段按 2 MiB 取整：W8 从 2 MiB 变成 4 MiB，W16 从 4 MiB 变成 8 MiB。只占地址（MAP_NORESERVE，保护页从不触碰）；
    同样大小的区域，值栈相应少 2–4 MiB。W4 及以下不变。
  - `lock_stack`：区域创建仅对值栈（`base + tables + team_bytes` 起）调用 `mlock`，不锁定 `team` 段（含控制块、worker 栈及 `PROT_NONE` 保护页），避免锁定并提交无用的保护页。
  - 区域里透明大页的 VMA 在 team 那段被保护页切开，worker 栈和控制块改用 4 KiB 页；表和值栈的 2 MiB 对齐不变。
  - team_prepare、region::create 的时间和 team 运行的 A/B：见 README。

**每个入口用多少 worker 栈**（`worker_stack_gate`）
- 50 个 C 级入口（乘积、mulmid、除法、开方、gcd 族、两个方向的进制转换、fp 一次调用和它们的 team 规划、常数和级数、筛法、
  Bernoulli、Gamma、p(n)），在涂色的 team 上跑，查询用 team 的宽度。栈是 1 MiB，所以超过默认值的会被量出来，而不是停在保护页上；
  比较的对象是默认的 256 KiB。门禁：W2、W4，到 stack_gate 各自的门禁最大尺寸；扩展层：W4 到扩展最大尺寸，W8、W16 在门禁尺寸上
  （进程要有那么多 CPU：`WSG_CPUS` 按 rank 顺序列出，探针用 bh 的 W16 顺序 12–15、8–11、0–7）。
- 结果：最大 142,856 B（扩展尺寸上的除法、开方、gcd 族、mulmid，W4；divrem，W16），是默认值的 55%；门禁尺寸上最大 121,728 B
  （format，W4）。没有入口超过默认值。
- 声明了 `worker_stack_bytes` 的计划（mul、sqr、mulmid、gcd、gcdext、jacobi、常数、级数、harmonic）：每个尺寸的峰值都在它的声明
  以内；声明为 0（不用 team）的计划，worker 的栈一点没动。
- 没有在 worker 上跑过比空闲时更深的：prime_sieve_generate（按设计串行）、poly_sieve（它的 rank 跑在值栈上，机器栈比 worker 空闲
  时的等待还浅）。
