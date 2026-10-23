# NTT48 多线程：Bailey 上 team（2026-10-24 夜）

主人："build on ntt48-port first. I agreed that you only parallelize bailey first … Please try all optimization that
you immediately come up with after the impl, coz im gonna sleep and can't respond."

分支 ntt48-port（worktree `/home/dev/bigint/libsbn_v4-port`）。Flat 仍然单线程（不按素数拆）。

## 1. 实现

一次 team region，三个阶段，阶段之间一个 barrier（y-cruncher 和 v3 的分法：每个工作项要么是一条行带的全部素数，
要么是一个素数的若干列块；没有纯按素数的拆分）：

| 阶段 | 工作项 | 分配 |
|---|---|---|
| 行 | A、B 的 16 行带（转置 + 全部素数的正向行变换，`stream_rows`） | 动态领取 |
| tile | 所有素数的 8 块 chunk，按素数顺序排成一条序列 | 动态领取；素数 q 的乘积写进素数 q−2 用完的 y 平面，只等 q−2 的计数（两个备用平面） |
| fused | 行区间（逆行变换 + Garner + 输出），最多 C/grain 个 | 动态领取；进位 journal 由调用者在 region 之后 join |

- `ntt48_plan::width`（来自 `ntt48_limits::threads`），只给 streamed + fused 的 Bailey 计划；工作区按 rank 一个 4 KiB
  对齐的 span，journal 按 item。`ntt48_execute(..., team_view)`；视图比计划窄时用更少的 rank（布局支持）。
- team 计划的几何：最小变换的平衡分割 log C = ⌊log M / 2⌋（见 §3）。
- plan 层：`plan::mul` 的 L 层把 exec 的 team 交给 NTT48（最多 32 rank），team 上不用单线程测的 fold 表；计划前先
  `team_wake`。
- 门禁：2、3、4 rank 的 team 上的强制 Bailey 乘法和平方；一个 12 rank 的 team（门禁的 4 个 CPU 各用几次）覆盖
  "rank 比 fused 行粒多"的情况。

提交：ac0013d8（team 路径）、6ecbdf5f（tile 滞后两个素数）、de26db60（平衡几何）、7431719a（fused 种子修复）。

**一个 bug（bh 的计时前残数检查抓到的）：** rank 数多于 fused 的行粒数时（W16，C = 64：8 粒），item 0 是空的，
item 1 从第 −1 行取种子，32768 limb 的乘积是错的。修法：从第 0 行开始的 item 取 C−1 行（不再看 item 编号），item
数最多 C/grain。门禁里 12 rank 的用例在旧代码上 4 个失败。v4-1024a 的两个 run 标了 +invalid。

## 2. 工具

- `probe/ntt48mt.cpp`：一次 fresh call（query + team_wake + prepare + execute，2 MiB 页工作区），中位数，以及每个
  rank 的阶段时间（`-DSBN4_NTT48_TEAM_TRACE` 的 rdtsc 戳）。旋钮 NK0..NK5：tile 粒度、每 rank 的 fused item 数、
  启动错开、行长度、T、行和 tile 阶段的 rank 数。`probe/build.sh` 只用这个宏重编 7 个实例和 ntt48.cpp。
- `probe/pinrun_mt.py`：两把锁 + bh 的 freqpin（4.55 GHz，CCD 不进 C3，风扇固定），SBN_PERF_CPUS 按 bh 的核组
  顺序。ab.py 的组模式要求核组外有 housekeeping CPU，w16、w32 没有，所以另写。
- `probe/bw.cpp`、`bwscatter.cpp`、`bwstride.cpp`：带宽上限和写模式。

## 3. 探针结果（不是 bh 记录；用来定方向）

4194304 × 4194304，np8（W1 = 131 ms）：

| 线程 | 时间 | 行 | tile | fused |
|---|---|---|---|---|
| W2 | 67.6 ms | 18.9 | 31.4 | 16.4 |
| W4 | 36.4 | 10.2 | 17.2 | 8.4 |
| W8 | 24.4 | 8.5 | 9.8 | 5.7 |
| W16 | 14.0 → 12.2（滞后 tile） | 4.3 | 4.8 | 2.8 |
| W32 | 15.3 → 13.0 | 4.5 | 5.2 | 2.5 |

- y-cruncher 同尺寸：W16 29.1 ms，W32 18.7 ms（它最好的）。我们 W16 是它最好的 0.65。
- **每素数 barrier → 滞后两个素数**：W16 tile 等待 1.6 ms → 0.15 ms；4M 14.0 → 12.2 ms，524288 1.69 → 1.44 ms。
- **W32 不如 W16**：每个阶段都受内存限制，SMT 不加带宽（W16 读 115 GB/s，NT 写 206，拷贝 147；W32 一样）。
- **几何**：W1 规则的行长 2^9 在小尺寸只有 8–12 % 的槽是活的。平衡分割在每个探测尺寸都最快：W8 65536
  0.591 → 0.311 ms，131072 0.700 → 0.539（y-cruncher W8 0.534）；W16 8M 27.0 → 25.6。
- **写模式**：NT 整行写成串、步长有 2^12 以上的因子时只有 53–67 GB/s，其它 ~110。fused 的输出步长是 T·C 字节；
  np6 的 T = 128 让 fused 慢一倍（2M W16：T = 128 2.87 ms，T = 120 1.43）。每列错开起点能恢复带宽（bwstride
  mode 2），但 fused 按行算、所有列同时满一行，要错开得按列缓存很多行。先靠选 np 避开。
- 没用的：fused 启动错开（40 µs / 0 / 10 µs 在 1 % 内）、每 rank 多个 fused item、更小的 tile 粒度（滞后之后 8 最好）。
