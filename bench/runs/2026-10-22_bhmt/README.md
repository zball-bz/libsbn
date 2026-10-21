# v4 多核进 bh（2026-10-22）

主人：bh 支持多线程的测量和记录了吗 → 可以，做吧。

## 1. 现状（做之前）

- bh 本身支持多线程：
  - 模式名 `fresh-wN` 里带线程数，bh 从名字里解析；
  - `host.json` 的 `cpu_sets` 定义了 w1–w32：w1 = 3；w2 = 12,13；w4 = 12–15；w8 = 12–15,8–11；
  - perfrun 的 spec 写 `driver_cpus_env` 时，用 `SBN_PERF_CPU`（caller）和 `SBN_PERF_CPUS`（team 的有序核列表）把核交给驱动；
  - `bh summary --mode fresh-w8 --ref w1` 直接给出相对单线程的加速比。
- 但 bh 里只有 v3 的多线程记录（main-1008，10-17 那晚）。v4 的 58 个 spec 全是 `"workers": 1`，`mt` 上的驱动也不建 team。

## 2. 改动

- **驱动**：`mt` a10270a，把 Codex M1–M3 的 team 驱动和 ab.py 的 MT 工具从 `mt-codex` 拿过来，原始回执没有带。
  - 驱动按请求的 workers，用 `SBN_PERF_CPUS` 给的核建一次 team，建 team 不计入每次调用。
  - `v4.service.team.wN` 是**驱动侧组合**，因为 plan 层还没有 team 参数：
    - 路由选到的 PQ16 形状能切分，就在 team 上跑；
    - fold 走串行 mullo，环积放在 team 上；
    - 都不行时，改用能装下乘积的最小 ct-16b 形状。
  - `v4.service.plan_team.wN` 只在定义了 `SBN4_PLAN_MUL_TEAM` 的分支（`mt-plan`）上编译。
- **spec**：`bench/specs/mt-1022/mul-v4-mt-1022a.json`，一个 spec 四个模式：
  - `fresh`（w1，`v4.service`，1–131072 limbs）；
  - `fresh-w8`、`fresh-w4`、`fresh-w2`（各自的 `v4.service.team.wN`，1024–131072 limbs）；
  - 8 个链接布局，每点 3 个进程，`driver_cpus_env`。
- **版本标签**：`v4-1022a`，code f9feed4f49e8e3b4（`mt` a10270a 的库）。

## 3. 试跑（本地 home，不上传）

- 上限 4096 limbs。第一次试跑的 20 s 预算被 W1 用完，MT 点全部 not run。改用只含 MT 模式的 `dry-mt.json` 重跑，W2/W4/W8 都正常出数。
- 兄弟核 busy 全是 0%。W2 有一个进程标出 `clock 4.409 GHz < 97% of the pinned 4.55 GHz`，这就是 `../2026-10-22_cpu3` §4 担心的“CCD1 大半空闲时”的情况。
- W2 在 x = 4096 比 W1 慢（1.49 倍）。原因是驱动侧组合在 2 的幂处换成大一倍的 ct-16b 形状，和 Codex M1 的 T2 0.67x 一致。这是 v4-1022a 的真实行为，照实记录。

## 4. 正式运行（`run-1022a.txt`，账本 `budget_ledger.json`）

**加速比**：W1 在 CPU 3，W2+ 在 CCD1，所以是跨 CCD 比较。表中是相对同版本 W1 的耗时比，< 1 表示更快。

| 模式 | 1024–2047 | 2048–4095 | 4096–8191 | 8192–16383 | 16384–32767 | 32768–65535 | 65536–131071 |
|---|---|---|---|---|---|---|---|
| mul W8 | 0.669 | 0.456 | 0.328 | 0.272 | 0.282 | 0.274 | 0.852 |
| mul W4 | 0.810 | 0.598 | 0.484 | 0.451 | 0.419 | 0.364 | 0.880 |
| mul W2（不完整） | 1.041 | 0.889 | 0.818 | 0.772 | 0.660 | 0.597 | 0.914 |
| sqr W8 | 0.705 | 0.474 | 0.340 | 0.286 | 0.274 | 0.293 | 0.852 |

- 65536 以上加速很小，原因有两个：
  - fold 的 mullo 在驱动侧组合里是串行的；
  - 71468 limbs 以上走 NTT48，没有 team 版本。
- 和 Codex M1 对得上：例如 W4 在 30048–32768 limbs 是 3.2–3.3x，M1 容量 4 下 N131072 最大操作数是 3.24x。

**hygiene**
- **W1**：合格。
- **W8**：p1 期间服务器核 CPU 6 busy 74%。
- **W2**：
  - p1 期间服务器核 busy 100%；
  - 方法预算 120 s 用完（W1 52 s、W8 75 s、W4 104 s 墙钟），226 个点里有 112 个没跑。
- **W4**：12 个进程里 11 个报“clock < 97%”，是误报，见下一节。

**W4 / W2 的“低频”是误报**
- bh 的遥测按 5 Hz 读每个核的 `cpuinfo_avg_freq`，取中位数：
  - W4、W2 时，caller 核是 4.5 GHz，worker 核在相邻采样窗口之间于 2.45 和 4.49 GHz 之间跳；
  - W8 时 8 个核都在 4.5 GHz。
- 用 `pinrun` 复现，N131072 乘积，W4 锁 12–15：

| 情形 | worker 读数 | 乘积耗时 |
|---|---|---|
| 连续乘积 | 4.48 | 117.9 µs |
| 每次乘积后 caller 串行 5 ms | 2.5 | 120.2 µs |
| W8，同样有间隔 | 4.50 | 71.1 µs（连续 69.6 µs） |
| team 建好但不发 region | 4.55 | — |

- 所以 2.5 GHz 只出现在两种条件同时成立时：worker 在两次 region 之间于 MWAITX 等待，而且 CCD 只锁了一部分核。计算本身仍是锁定频率：如果真按 2.5 GHz 算，乘积会慢约 1.5 倍，实际只慢 2%，这 2% 是唤醒开销，W8 也一样。

**bh 的两处修改**（`bh-mt-clock.diff`；bh 没有 git）
1. `runner.Telemetry.summary`：多核运行时，`ghz_busy` 只取 caller 核（cpus[0]）的中间采样，全集合的中位数另存为 `ghz_busy_set`。单核的结果不变。
2. `runner.wait_quiet` 加 `perfrun`：同一个 spec 的第二个运行起，先等服务器核在 0.25 s 窗口内 busy ≤ 25%（最多等 30 s）再开始。上一个运行刚上传完，服务器在做漂移检查、刷新页面，下一个运行的第一个进程就会被算成服务器繁忙。

bh 的测试全部通过：主套件 52、runner 25（新增 2 个）、perfrun 22、trials 9、fphist 8。只改了运行器，服务器不需要重新部署。

**还没处理**：W2 缺的点、W8 和 W2 的 p1 都需要重测。重测会超出“每个方法 2 分钟”的预算，等主人决定。
