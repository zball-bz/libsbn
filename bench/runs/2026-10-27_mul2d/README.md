# mul_2d 的固定比较目标：★ v4-1024u 在 kladder-v1 上（2026-10-27）

主人 2026-10-27：二维的比较目标固定（mul 的 ★），用它的历史测量；采样用 bh 的 kladder-v1（`bh/schedule.py`，README
"2-D schedules"：an ≤ 64 全部 bn，往上 an 和比值 k 逐渐变疏，6227 个点），小点每点每进程 1 ms（target_ns = warm_ns =
250000，harness 标成 `perfrun-v2-t250`，和 1 ms 采样的旧数据分开）。

- 驱动：`libsbn_v4-api`（分支 mul-api，源码同 eb1a4470）原来的归档 `build/native/libsbn4.a`（sha256 前 16 位
  aee7eb1b93b9baf9，就是 v4-1024u 的 code）上只链接了 perf_mul_v4（没有重新编译任何源文件）。在别的目录重建同一个提交
  得到 d0d27c8fcebf6a1d（-g 把构建目录写进了调试信息），不是同一个版本。
- spec：`mul2d-target-w1.json`（W1 fresh，3 个进程 / 点，proc_cases 1024）。运行 143.7 s，21 个进程，6227 个点全测，
  卫生检查通过。
- 检查：对角线（an = bn）和 v4-1024u 的一维曲线（1 ms 采样）在 139 个共同点上，各频段几何平均 0.999–1.004，单点
  0.94–1.04：250 µs 的采样没有偏差。
- 第二次运行（同样 143 s，卫生通过）加了 `facts_tool`（2026-10-24_api 的 facts.sh：驱动的 query 给每个点的算法、np 等），
  二维图上的路由图和算法边界靠它；第一次运行的点没有 algorithm fact。以后的二维测量都要带 facts_tool。
