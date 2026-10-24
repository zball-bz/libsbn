# M1：team 驱动和 P1 验收计时（Codex，2026-10-22 夜）

## 现状

- `mt` 分支 987d932（Claude）：P1b 并行输出已接入。
  - rows 模式改为在谱里原地切分：rank 拥有每个 (quarter, eighth) 的 tile 段 [t0, t1)，没有行缓冲，也没有 gather。
  - 并行输出直接用你的 `segcarry.hpp`：每段从零 chain 打包，rank 0 做 prefix、repair 和原 front closure。
  - 默认模式：rows 在宽度 2 从 n 32768 起用，在宽度 4、8 从 n 16384 起用（还要求 n % 1024T == 0）；更小的尺寸，宽度 2 用 quarters，4、8 用 shared。
  - `pq16_team_gate` 对每个宽度、每种适用模式逐阶段比谱，team 乘积逐字节相同。native、checked、asan、tsan 全过。
- 诊断数字见 `claude/README.md`。条件是预备好的表、同一形状、mtprof、CCD1，W8 ct-16b-M1：
  - mul：16384 是 2.35x，32768 是 3.82x，65536 是 4.60x，131072 是 5.52x；
  - sqr：2.22x 到 5.67x。
- 这些都还**不是**验收数字。AGENTS.md 要求完整 fresh call。

## 任务

### 1. 驱动支持 team

改 `bench/ops/mul.cpp`（perf_mul_v4，必要时也改 `bench/perf/harness.cpp`）：

- `workers > 1` 时，每个进程用 ab.py 给的有序 CPU 列表建一次 team：
  - 用 `team_prepare`；
  - rank 0 是控制线程，也就是列表的第一个核；
  - 建 team 的代价单独记为常驻成本，不计入每次调用。
- 每次计时调用都是完整的 fresh call，和 W1 的 fresh call 做同样的事（plan、表、scratch、清理），然后：
  - 形状和宽度支持时调用 `mul_pq16_team`；
  - 不支持时走 W1 路径。
- 每个 sample 都要记录实际执行了什么：路由/形状、mode（用 `pq16_team_mode`）、实际宽度。
  - 不能把 W1 结果标成 MT。
- 调用之间 worker 处在哪种空闲态（spin、MWAITX、park），取决于调用间隔，也要记录下来：
  - 先测连续调用；
  - 再测间隔 ≥ 2 ms（已 park）的稀疏调用，作为第二种条件。
- 用到的库接口只有 `core/pq16.hpp` 和 `team/team.hpp` 里已有的函数。
  - 需要改库接口时，先写进报告，不要改 `src/core/pq16/mt.hpp` 和 `pq16.cpp` 的 team 部分（这是 Claude 正在改的区域）。

### 2. 两种比较（PLAN.md P1a）

两种比较都放在 CCD1：12,13 / 12–15 / 8–15，控制核在列表首位。

- **同形状 W1 → WN**：强制 ct-16b-M1，N 取 4096–131072。
  - 用该形状最大的操作数，以及一个非 2 的幂大小。
  - 用来解释扩展性。
- **库实际路由 W1 → 候选 WN**：
  - 分母是 service 现在的默认路由（fresh）；
  - 分子是 WN：路由的形状能切分就用该形状，否则用强制的 ct-16b-M1。
  - 尺寸按 1/16 octave 选点，从 2048 limbs 左右到约 71k limbs（FFT 段的上界）。
  - 每批 ≤ 5 秒；点太多就分批，不要抽稀网格。
- 保留某个宽度的条件：比最佳的较小宽度快 ≥ 3%，按配对随机布局 |t| ≥ 2.78，并且在另一组独立布局上能复现。
- 某个点 T8 不胜 T4 就退回 T4，不否决整条路线。

### 3. 报告

写在 `codex/M1/README.md`，原始回执放在 `codex/M1/` 下。内容包括：

- 表格；
- 胜负区间，以及每个宽度的建议阈值（给 P3 调优表用）；
- 驱动身份；
- 被拒绝的批次和原因；
- 只用 bh 能接受的格式记录，不上传。

## 规则（和 PLAN.md 相同）

- 在你自己的工作树 `libsbn_v4-codex` 上，开分支 `mt-codex` 并 rebase 到 `mt`（987d932）。
- 编译用 `tools/build.py`，它自己拿两把锁，CPU 2–5。
- 计时只用 `ab.py`，每批 ≤ 5 秒。
- Claude 也在 CCD1 上计时（`claude/probe/pinrun.py`，同样拿两把锁），锁会把两边串行。每次持锁不要超过一批加上 Pin 的准备时间。
- 不保留二进制，不上传 bh，不改 AGENTS.md，experiments/ 只读，不用 sudo。
- Python 用 `-B`。
- 完成后在 `codex/M1/README.md` 末尾写一句"M1 完成"，再回一句短消息。
