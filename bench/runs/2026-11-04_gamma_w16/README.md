# γ 的计时：W16、终端分项、链合并截断（2026-11-04）

- `pgam.cpp`：constant_query + constant_execute。帧先 mmap、MADV_HUGEPAGE 并预缺页；team 跑在 SBN_PERF_CPUS 上。
  - PARTS=1：调和、C、ln n 各单独计时；
  - DIGITS=1：十进制末十位，不计时。
- `ycgam.sh`：y-cruncher 0.8.7 brent-refined，pushpool 只用这些核，取它的时间线。
- 都在 `bench/runs/2026-11-02_1e9/longpin.py` 下跑：钉频 4.55 GHz，两把锁，命令前冷却，报告集合外最忙的 CPU。

| 文件 | 内容 |
|---|---|
| `w16_1.txt` | 没有分叉时：10^8 位 59.9 s，10^7 位 5.38 s；YC 27.30、2.20 s |
| `w16_probe.txt` | 块树对链合并（探针）：W16 时块树 53.2 s（10^8 位），W1 时 7.84 s（10^7 位） |
| `w16_fork1.txt` | 块树分叉（05ae55de）：10^8 位 21.05 s，10^7 位 1.42 s |
| `w16_parts.txt`、`w16_terminal.txt` | 10^8 位分项：调和 18.3 s，C 1.08，ln n 1.10，终端约 0.15；YC 的时间线 |
| `chaincut.txt` | 链合并截断（d10ee3d2）：链合并 W1 10^7 位 2.90 → 2.07 s，W16 10^8 位 5.29 → 4.19 s |
| `w1_yc.txt` | YC W1：10^7 位 14.43 s，10^6 位 0.877 s；v4 10^6 位 0.755 s |

正确性：10^7、10^8 位 W16 的末十位是 5442285800、7900236813，和 y-cruncher 的 `Euler's Constant.txt` 相同。
