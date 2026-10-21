# M2：plan 层 team 原型的 fresh-call 验收（Codex，2026-10-22 早晨）

## 现状

- M1 的结论（`codex/M1/README.md`）：fold 区段的 W8 加速随 mullo 变长从约 5x 降到 1.97x（71468 limbs），原因是驱动侧组合里 mullo 串行。
- Claude 在 M1 之后做了两件事：
  - **`mt` 7444cf1：team 运行时**。
    - 控制线程的 `epoch` 单独占一行；它原来和 worker 每次等待都要读的 `spin_ticks` 在同一行。空 region w8 从 215 ns 降到 126 ns，调用方算 5–20 µs 后再发 region，从 290 ns 降到 200 ns。
    - parked 位图加一次 bitset 唤醒：只唤醒本 region 里已 park 的 rank。你在 M1 里指出的“闲置 parked rank 引起额外 FUTEX_WAKE”已经去掉。
    - 新增 `team_wake(t, w)` 预唤醒：w8 全部 park 后，调用方提前 ≥5 µs 调用，region 从 5.7 µs 降到 460 ns。
    - 数据在 `claude/teambench/results-v3.txt`。
  - **`mt-plan` f27dc22：plan 层 team 原型**。
    - 新接口 `plan::mul_team(stack, r, a, an, b, bn, team, width)`。一次调用就是完整的 fresh 乘积：路由、表、scratch、执行、rewind，全在库内。
    - 线性 PQ16、fold 的环积、mullo 里的 PQ16 乘积都在 team 上跑。
    - 进入 PQ16 路线时先 `team_wake`。
    - 宽度 ≥4 时，如果 W1 路线的形状不能切分（PFA、16 位 unsigned 窄 CT、非经典计划的 radix 3–7），就改用能装下乘积、又能切分的最小 16 位 balanced CT 形状（`core::pq16_team_shape`）。
    - 门禁：`mul_team_gate` 检查与 `plan::mul` 逐字节一致，`pq16_team_gate` 检查 `pq16_team_splits` 与 `pq16_team_mode` 一致。四个变体全过。
    - 接口仍要主人定，**这个分支不并入 `mt`**。
- Claude 的诊断数（`claude/plan/results.txt`，单进程，W1/W8 交替的 fresh 连续调用，**不是验收数**）：
  - W8 在 fold 区段 25268–71468 limbs 是 4.2–4.6x，71468 处 4.32x（M1 驱动组合是 1.97x）；
  - 8555 以上 3.4–4.8x；
  - 2 的幂尺寸偏弱：2048 1.53x、4096 1.89x、8192 2.55x、16384 3.38x。

## 任务

### 1. 驱动

在 `mt-codex` 上 rebase 到 `mt-plan`（f27dc22），新增实现 `v4.service.plan_team.w2/w4/w8`：

- 每次计时调用就是一次 `sbn4::plan::mul_team(reg.stack(), out, a, an, b, bn, team, width)`；
- team 仍然是每进程建一次的持久 team（和 M1 相同）；
- 执行回执里记录：
  - `plan::route_mul` 的 tier 和形状；
  - `core::pq16_team_splits(shape, width)`；
  - 发生替换时 `core::pq16_team_shape(an, bn, width)` 的形状；
  - 本次调用 team 实际跑了几个 region（`team->epoch` 前后之差，它是 public 字段）。
  - region 为 0 的 team 调用要如实标成串行，不能标成 MT。
- M1 的 `v4.service.team.w*`（驱动侧组合）保留，用于在同一个库上做配对比较。

### 2. 测量

用 ab.py 和 M1 相同的协议：两组独立的 5 个随机布局，保留条件是 ≥3% 且 |t|≥2.78，两组都要成立。按优先级：

- **(a)** 容量 8（8–15，caller 8），continuous，服务网格 83 个尺寸 × MUL/SQR。同进程配对比较：
  - W1（`plan::mul`）；
  - `plan_team` T8；
  - `plan_team` T4；
  - M1 驱动组合 T8。
- **(b)** 同上，park 条件（沿用 M1 的 park 协议）。
- **(c)** W1 回归：`plan::mul` 在 709f270 和 f27dc22 两个库之间做 A/B。`mul_routed` 多了 team 分支，W1 不能变慢。
  - 如果 ab.py 的两库比较不方便，可以只抽 1/4 octave 的点，但要在报告里写明。
- **(d)** 如果时间够：容量 2、4 的 `plan_team` 对 W1。

每批 ≤5 秒，总时长尽量控制在 45 分钟以内。超时就按 (a)(b)(c)(d) 的顺序截断，并在报告里写明哪些没测。

### 3. 报告

写在 `codex/M2/README.md`，原始回执放在 `codex/M2/` 下，格式同 M1。内容包括：

- 每个尺寸的保留宽度和加速比；
- `plan_team` T8 对驱动组合 T8 的比值；
- 替换发生在哪些尺寸，以及替换赢还是输；
- park 条件下 `team_wake` 的效果；
- W1 回归结论；
- 建议的阈值。

## 规则（同 M1）

- 只在你自己的工作树 `libsbn_v4-codex` 上做。
- 编译用 `tools/build.py`，计时只用 ab.py，两者都自己拿锁。
- 不改 `src/`，需要改库就写进报告。
- 不保留二进制，不上传 bh，不改 AGENTS.md，experiments/ 只读，不用 sudo，Python 用 `-B`。
- SMT 兄弟核卫生按 bh 规则判定：busy 超过 10% 作废，零 busy 只作为质量标记。
- 完成后在 `codex/M2/README.md` 末尾写一句“M2 完成”，再回一句短消息。
