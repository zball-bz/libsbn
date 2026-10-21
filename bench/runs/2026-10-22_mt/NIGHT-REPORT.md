# 2026-10-22 夜间报告：FFT 段多线程（Claude）

## 最新（08:50，先看这一节）

**分支**
- `mt`（7444cf1 + b69b5b3）：team 运行时改进和一个 repair 修复，可以合并的部分都在这里。
- `mt-plan`（2396d5c）：plan 层 team 原型，接口由你定，没有并入 `mt`。

**Codex M2：`plan::mul_team` 的完整 fresh-call 验收（库 f27dc22）**

报告在 Codex 工作树的 `codex/M2/README.md`。
- 规模：82320 个样本，GMP 校验和 heap 检查全过，(a)(b)(c)(d) 四项都完整跑完。
- **容量 8 连续调用**：
  - MUL/SQR 在 166 个点上全部保留 T8（相对 W1 和 T4 都 ≥3%，两组独立布局都成立）；
  - 相对 W1 的中位加速是 3.69x/3.54x；
  - 71468 limbs 是 4.27x/4.23x，耗时只有 M1 驱动组合（mullo 串行）的 0.46 倍。
- **park 后调用**：166 个点里 126 个选 T8、33 个选 T4、7 个选 W1。
- **W1 回归**：709f270 和 f27dc22 之间没有检出 ≥3% 的变化，整体比值 1.000–1.004。
- **Codex 指出的问题**：
  - 小 fold 比驱动组合慢 4–8%，原因是 k≈500 limbs 的 mullo 子积也被放到 team 上；
  - 容量 2 不做替换，所以有路由缺口；
  - 2 的幂尺寸偏弱。

**M2 之后的修复（诊断数，不是验收数，在 `claude/plan/results.txt`）**
- **小乘积不上 team**：an+bn < 1536 的乘积留在调用线程上。2543 limbs W8 从 16.0 降到 13.4 µs；门限设到 3072 会让 9329 和 71468 变慢。
- **替换形状按代价模型挑**：在所有能切分的宽码 CT 族里取最便宜的。2 的幂尺寸不再翻倍，例如 2048 limbs 用 N8192 b17u。
- **W2 也做替换**：只在替换形状的模型代价 ≤1.3 倍时。2048/4096/8192/13777/22188 limbs 的 W2 从 1.00x 提到 1.25–1.56x。
- **选择器剪枝**：每次调用的开销从 0.6–1.0 降到 0.12–0.29 µs。
- **repair 修复（`mt` b69b5b3）**：
  - 问题：乘积在某个 front 中途结束时，balanced 码在乘积之后的段全是 1。repair 往回找进位的代价对段数是平方级，radix 3 W8 每个 rank 要 11 µs。
  - 修复后，同一形状 W8 的耗时随操作数长度从 37.6–50.4 µs 收窄到 38.8–42.7 µs，结果逐位不变。
- **W8 的 1/4 octave 扫描**：

| n limbs | M2 验收（f27dc22） | 现在（诊断） |
|---|---|---|
| 2048 | 1.37x | 2.19x |
| 4096 | 1.79x | 2.64x |
| 8192 | 2.57x | 3.86x |
| 16384 | 3.14x | 3.41x |
| 32768 | 4.43x | 4.57x |
| 71468 | 4.27x | 4.43x |

- **Codex M3** 正在按同样的协议正式复测 2396d5c（brief 在 `BRIEF-M3.md`），覆盖容量 8 连续/park、容量 2、W1 回归。

**需要你决定**（和下面一样）
1. plan 层 team 接口：`mt-plan` 的写法是在 `plan::mul`、`mul_folded`、`mullo` 的末尾加默认参数 `team_use{team*, width}`，外加 `plan::mul_team`。
2. 2 的幂尺寸要靠 16 位 unsigned 形状的切分才能完全补上。需要对 vx 引擎的 M1 16u 形状重新做 envelope 准入扫描，或者照 rows 的做法重写 classic/PFA 引擎的切分。
3. W16 是否开始。

## 早晨更新（07:10 以后）

分支状态：
- `mt` 到 7444cf1，在夜里的基础上加了 team 运行时的改进；
- `mt-plan`（f27dc22）是 plan 层 team 原型，**没有并入 `mt`**，接口等你定。

### 1. Codex M1 验收完成（完整 fresh call，ab.py，库 709f270）

完整报告在 Codex 工作树 `libsbn_v4-codex` 的 `codex/M1/README.md` 和 `RESULTS.md`。
- 规模：190 个用例 × 3 种容量 × 2 种调用条件 × 10 个随机布局，102600 个样本，全部通过 GMP 校验和 heap=0 检查。
- **连续调用，容量 8**：83 个服务尺寸（2048–71468 limbs）的 MUL/SQR 全部保留 T8，按两组独立布局、≥3% 且 |t|≥2.78 判定。相对同进程 W1 的中位加速：
  - 2048：1.37x；
  - 32768：5.06x；
  - 65536：2.63x；
  - 71468：1.98x。
- **park 后调用**（park_us=500，调用间隔 ≥2 ms）：小尺寸吃亏，例如 N4096 W8 只有 0.55x。容量 8 下保守门限是 MUL 从 24196、SQR 从 13777 起用 T8。
- **两个发现，我都已处理**：
  - fold 区段的加速随 mullo 变长从约 5x 降到 2x，因为驱动侧组合里 mullo 是串行的。见下面第 3 点。
  - 容量 8 的 team 跑 T4 region 时，闲置的 parked rank 也会触发 FUTEX_WAKE。见下面第 2 点。
- 卫生按你规定的 bh 口径判定（SMT 兄弟核 busy 超过 10% 才作废）。正式网格有 12 次拒绝（6 次兄弟核 busy 超过 10%，6 次冷却超时），都已整对重做；零 busy 的比例作为质量标记列在 Codex 的报告里。

### 2. team 运行时（7444cf1，teambench `claude/teambench/results-v3.txt`）

- **伪共享**：控制线程每个 region 都写 `epoch`，而它和 worker 每次等待、每个屏障都要读的 `spin_ticks`/`park_ticks`/`barrier_kind` 在同一个缓存行上。把 epoch 挪到单独一行后，w8 的结果如下：
  - 空 region：215 → **126 ns**（w4 144 → 96，w2 120 → 90）；
  - 调用方算 5–20 µs 后再发 region：290 → **200 ns**。
- **布局陷阱**：新增的那一行如果插在各个 flag 前面，所有 flag 都会后移 64 字节，`central_arrive` 的 128 字节配对行随之改变，central 屏障 w8 从 180 涨到 240 ns。现在的布局让所有 flag 保持原偏移。
- **park 路径**：
  - parked 位图加一个共享 futex 字，每个 rank 等待自己的 bit，region 只用一次 FUTEX_WAKE_BITSET 唤醒其中已 park 的 rank。直接唤醒 w8 从 5.7–6.0 降到 5.4–5.6 µs。
  - 新增 `team_wake(t, w)` 预唤醒：调用方在 region 前 ≥5 µs 调用，w8 全部 park 后的 region 从 5.7 µs 降到 **460 ns**。
- 门禁：`team_gate` 的 park 测试加了随机宽度和随机预唤醒。team、pq16_team、mul_team 三个门禁在 native、checked、asan、tsan 下都通过，全部 native 门禁也通过。

### 3. plan 层 team 原型（分支 `mt-plan`，f27dc22，未并入）

- 新接口 `plan::mul_team(stack, r, a, an, b, bn, team, width)`。内部把 `team_use` 一路传给 `mul_routed`、`mul_folded`、`mullo`、`mullo_by`，所以线性 PQ16、fold 的环积、mullo 里的 PQ16 乘积都在 team 上跑。进入 PQ16 路线时先调用 team_wake。
- **形状替换**：W1 路线常把 mullo 里的乘积路由到 PFA 或 16 位 unsigned 形状，这些形状还没有切分。宽度 ≥4 时改用能装下乘积、又能切分的最小 16 位 balanced CT 形状（新增 `core::pq16_team_shape`、`pq16_team_splits`）。Codex 的 M1 数据显示，这类替换在 W4/W8 从 2048 limbs 起都赢，W2 在 2 的幂附近输，所以 W2 不做替换。
- 门禁：
  - `mul_team_gate`（新增）：team 乘积与 `plan::mul` 逐字节一致，覆盖 PQ16 和 fold 路线、宽度 2/4，也覆盖 park 后的调用；
  - `pq16_team_gate`：只看形状的判断与 `pq16_team_mode` 一致。
- 诊断数（`claude/plan/results.txt`；单进程、W1/W8 交替的 fresh 连续调用，**不是验收**）：

| n limbs | M1 驱动组合 W8（验收数） | `plan::mul_team` W8（诊断） |
|---|---|---|
| 2048 | 1.37x | 1.53x |
| 8192 | 2.42x | 2.55x |
| 19484 | 2.12x | 3.65x |
| 37316 | 2.55x | 4.41x |
| 52773 | 3.34x | 4.54x |
| 65536 | 2.64x | 4.20x |
| 71468 | 1.98x | 4.32x |

  - 25268–71468 全段 4.2–4.6x，8555 以上 3.4–4.8x。
  - 弱点是 2 的幂尺寸（2048 1.53x、4096 1.89x、8192 2.55x、16384 3.38x）。恰好 2^k limbs 时，只有 16 位 unsigned 形状（PFA 或 classic 引擎）装得下，balanced 形状少 1 个 limb，替换后要用大一倍的形状。
- **Codex M2** 正在用 ab.py 按 M1 协议正式验收 `plan::mul_team`（brief 在 `BRIEF-M2.md`）：
  - 容量 8 的连续调用和 park 后调用；
  - 和 M1 驱动组合配对比较；
  - W1 回归 A/B。

### 4. 需要你决定（更新）

1. **plan 层 team 接口**。`mt-plan` 的做法是：
   - `team_use{team*, width}` 作为 `plan::mul`、`mul_folded`、`mullo` 的末尾默认参数；
   - 外加 `plan::mul_team`；
   - 宽度暂时用调用方给的值。P3 的调优表（每个尺寸选几个 rank）还没做。

   要不要这样加，或者改成别的形式（例如 team 放进 region 或 tuning），由你定。
2. 2 的幂尺寸要靠切分 16 位 unsigned 形状才能补上。classic 引擎里保留了 v3 的多线程结构（每阶段一次 fork/join，`sbn_parallel_for` 在 v4 里是串行桩），我准备先试着把它接到 v4 的 team 上。
3. W16（跨 CCD）仍然等你批准。

---

（以下是夜里写的原报告）

分支 `mt`，截至 272d072。下文所有数字都是诊断条件：预备好的表、同一形状重复调用、mtprof、CCD1（12–15, 8–11），锁频 4.55 GHz，PM QoS awake。**这些不是验收数字**：完整 fresh-call 的验收由 Codex 的 M1 在做，见 `codex/M1/`。

## 结论

- P1b（并行输出）已接入，rows 模式重做了三次。
- P2 第一步（vx 的 radix 3/5/7）已完成。
- 环积（fold 的主体）已经可以用 team 做。
- team 运行时做了两项改进。

W8 相对 W1 的加速（W1 是单 rank 走同一套阶段，比串行乘积慢 0–4%，所以 131072 对串行约 6.1x）：

| | 8192 | 16384 | 32768 | 65536 | 131072 |
|---|---|---|---|---|---|
| M1 mul | 2.5x | 3.1x | 4.8x | 5.4x | 6.4x |

radix 3/5/7：4.2–6.3x（下表）。

每个改动都是逐位一致的：门禁 `pq16_team_gate` 逐阶段比谱，team 乘积逐字节等于串行乘积，环积逐字节等于 `mul_pq16_cyclic`。native、checked、asan、tsan 全部通过，全部 native 门禁也通过。

门禁的 team 最多只有 4 个 CPU，所以另在 CCD1 上用 W2/W4/W8 全宽度校验了一遍（`claude/verify/mtverify.cpp`）：351 个 team 乘积、234 个 team 环积，0 个不一致。

## 做了什么（按提交）

| 提交 | 内容 | 效果 |
|---|---|---|
| 987d932 | P1b 并行输出接入 Codex 的 segcarry。rows 模式改为原地，不再用行缓冲和 gather | W8 131072：3.3x → 5.5x |
| 6510dd6 | 短段经紧凑暂存块中转（2 的幂步长让一个 rank 的段挤在 16 个 L1 组里，IPC 1.35） | 16384 W8：17.6 → 13.6 µs |
| acf38bb | 分块融合（输入→stage 0、逆 stage 0→输出）；暂存只用于 L≤16；每个 rank 并行 repair；close 移到 region 之后；rows 从 8192 起用 | 131072 W8 6.1x |
| b02c56d | team：join 并行轮询各 ack 行 | 空 region w8：228 → 215 ns |
| 9e68a03, 9823f3a | P2：vx M=3/5/7（经典计划 lg n≥14，只有 16 位 balanced 被准入）；交叉配对单元；M 个 front 的并行输出；短段暂存 | 见下表 |
| d956af0 | `mul_pq16_cyclic_team`：环积 team 化 | 303 个环积逐阶段一致，210 个 team 环积逐字节一致 |
| aa84086 | team：空闲自旋 2 µs → 50 µs | 调用方计算 5–20 µs 后再发 region：w8 440 → 290 ns |
| 1011974 | 完全落在乘积内的段直接打包进 r | W8 快 1–4% |
| 6b792f4 | repair 每段只读最近的“常量 transfer”前驱 | tail：M1 0.4 → 0.15 µs，M7 2.9 → 0.8 µs |
| 248c7af | M1 原地长段用更大的块 | 131072：W2 228 → 218 µs，W4 120 → 115 µs |
| 709f270 | `pq16_team_mode` 不再分配内存、不读操作数，新增 cyclic 查询（Codex 审计提出）；门禁检查查询结果与实际执行一致 | — |
| c124177 | 全宽度校验程序 | 见上 |

## 数字

M1（`claude/mtmul/sweep-modes-4.txt`），单位 µs：

| N | limbs | W1 | W2 | W4 | W8 |
|---|---|---|---|---|---|
| 8192 | 2047 | 19.6 | 13.4 | 10.6 | 7.9 |
| 16384 | 4095 | 41.3 | 26.5 | 17.2 | 13.3 |
| 32768 | 8191 | 97.8 | 52.9 | 29.9 | 20.6 |
| 65536 | 16383 | 197.5 | 105.0 | 58.1 | 36.6 |
| 131072 | 32767 | 435.2 | 224.4 | 117.1 | 68.4 |

radix 3/5/7（`sweep-radix-4.txt`，分母是串行乘积），W8 乘法：

| 形状 | limbs | W8 加速 |
|---|---|---|
| M3 49152 | 12287 | 4.4x |
| M3 98304 | 24575 | 5.0x |
| M3 196608 | 49151 | 6.3x |
| M5 81920 | 20479 | 4.5x |
| M5 163840 | 40959 | 5.4x |
| M7 114688 | 28671 | 4.8x |
| M7 229376 | 57343 | 5.6x |

## team 运行时（你点名的重点）

- **基础代价（w8，CCD 内）**：
  - 空 region（派发 + join）约 215 ns；
  - central 屏障 173–193 ns；
  - MWAITX 唤醒后的 region 约 500 ns；
  - park 后约 7 µs，只在空闲超过 50 ms 后出现。
- **在乘积里**：每次乘积是 1 次 fork、3 个屏障、1 次 join，合计约 0.9 µs。8192 W8 时这部分占 11%，65536 以上占 2% 以下。
  - 剩下的差距来自数据交换：单元阶段读其他核的子块，逆 stage 0 读单元结果。
  - 131072 W8 时一次乘积要交换约 6 MiB，按 CCD 内约 215 GB/s 算约 24 µs。这与当时（W8 76.6 µs）比 W1/8 多出的部分相当；现在 W8 是 68.4 µs，只多出约 15 µs，说明交换已经部分被计算掩盖。
- **在 radix 3–7 的 phase 3 上试过并否决**：把逆 r22 融进 radix 输出，W8 反而从 83 µs 变成 90 µs（M7 114688）。
- **试过并否决（实测）**：
  - 每个 rank 轮询全部行的“平铺”屏障：387 ns；
  - gather 屏障改为并行轮询：196–212 ns，不如 central；
  - 用 prefetchw 抢占所有权，下一块、下一单元的 L2 预取：都在噪声内或更差。

详细表格和否决理由见 `claude/README.md`（各节按时间顺序），teambench 结果见 `claude/teambench/results-v1.txt` 和 `results-v2.txt`。

## Codex

M1：team 驱动和完整 fresh-call 验收（`BRIEF-M1.md`）。

- 计划：190 个 case，W2/W4/W8，连续调用和 park 后调用两种节奏，两组独立的 5 个随机布局；判据按 PLAN 的 ≥3% 且 |t|≥2.78。
- 驱动侧把 fold 拼成串行 mullo + `mul_pq16_cyclic_team`，回执里标明是驱动侧组合。
- 库基线是 aa84086。之后的三项小优化（W8 快 1–5%）已经告诉它；如果正式网格已开跑，会按 aa84086 跑完，之后补测。
- 试跑时 W4/W8 有很多批次因为 SMT 兄弟核上有后台活动被拒（它的标准是零 busy）。它想把主人会话里的进程（konsole、VS Code、herdr、Claude）临时限制到 CCD0。我没有同意，因为这超出了本次测量的范围；改为按 bh 的卫生规则判定（兄弟核 busy 超过 10% 才作废），零 busy 作为质量标记保留在回执里。它的 NOISE.md 显示兄弟核平均只有约 0.5% 忙。
- 我写这份报告时它还在跑。

## 需要你决定 / 下一步

1. **P3 接口**：库的 plan 层（`plan::mul`、fold、mullo）现在都没有 team 参数。fresh-call 上的 MT 目前只能由驱动组合。要不要把 team 加进 plan 层的契约、怎么加，属于你说的 v4 接口讨论。我没有擅自改 plan 层。
2. **还没切分的形状**：
   - PFA rec0（16 位 unsigned，中等尺寸的 W1 默认路线之一）；
   - 窄 CT（16 位 unsigned）；
   - 非经典 M>1 计划（n 2048–8192）。

   非经典计划受输出 32 点粒度限制，最多只能到 W4，算下来不比现有 M1/M3 形状在 W8 更快，所以没做。PFA 的切分要另写一套。等 Codex 的数字出来再按收益排序。
3. **W16（跨 CCD）**：按 PLAN 的 P4，需要你批准全机 housekeeping 和监测协议后才开始。跨 CCD 带宽只有约 42 GB/s，FFT 的全交换模式在 W16 上大概率吃亏。
4. **已知开销**：
   - radix 3–7 的 rows 路径在单 rank 时比串行多约 14%，主要在 phase 3，还没定位；
   - 小尺寸时（8192 W8，7.9 µs，理想 2.4 µs）每段的固定开销和屏障占大头；
   - rows 模式另需约 N×20/32 limb 的逻辑缓冲加段摘要，131072 W8 约 0.7 MB，对比 4 MB 的谱。
