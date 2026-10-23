# NTT48 多线程：先看 y-cruncher 和 libsbn v3 怎么做（2026-10-23 晚）

主人："Just move on to the threading work I guess. However, I don't think parallelize over np is a good idea.
Please dig into y-cruncher and libsbn-v3's parallelization first."

## y-cruncher 在 NTT48 尺寸上的多线程扩展（bh 实测）

- spec `mul-yc-mt-big.json`：131072–2^23，每 1/16 八度，W16 / W8 / W4，乘法。
- 驱动是 `libsbn_v4/bench/runs/2026-10-22_ycmt` 的适配层：y-cruncher 自己的推送线程池，`-TD:w`，线程绑在 bh 给的核组上。驱动重新构建，计时后删除。
- 3 个 run，hygiene 全部合格。W1 用已有记录（CPU 3）。

**W1 ÷ WN 加速比**（y-cruncher 对它自己）

| 线程 | 131K–262K | 262K–524K | 524K–1M | 1M–2M | 2M–4M | 4M–8M |
|---|---|---|---|---|---|---|
| W4 | 4.23× | 3.61× | 3.48× | 3.39× | 3.54× | 3.39× |
| W8（一个 CCD） | 8.48× | 7.07× | 4.54× | 4.38× | 5.00× | 4.94× |
| W16（两个 CCD） | 5.17× | 5.87× | 5.82× | 4.74× | 5.84× | 6.19× |

- 524K 以上 W8 只有 4.4–5.0×，W16 只有 4.7–6.2×：受带宽限制。
- 262K 以下 W8 超线性：8 个核的 L2/L3 合起来更大。
- 同样在 262K 以下，W16 反而不如 W8：跨 CCD 的开销。

## 调研结论（两份只读调研，原文在会话记录里）

**y-cruncher**

| 方面 | 结论 |
|---|---|
| 乘法算法 | 8K limb 以上走 VT3：15 个 a·2^32+1 的 IFMA 素数，长度 3·2^25，6 字节打包残数。和 NTT48 很接近 |
| 并行方式 | 递归 fork-join，四步法的块下标是并行轴；每个块里所有素数都处理。不按素数分 |
| 调度 | 推送池，任务数约 2×TD，动态分配；CPU 忙碌率 82–86% |
| 三个阶段 | 转换 → 块遍（逐点乘积融在里面）→ 逆变换 + CRT，阶段之间串行 |
| 进位 | 并行前缀；v0.8.3 出过 bug |
| CCD / SMT | 没有针对 CCD 的处理；有关掉 SMT 的模式 |

**libsbn v3**
- Bailey 各阶段都不按素数分：
  - 行遍：按行条带，每条带做所有素数；
  - tile：(素数, 8 块) 动态分块；
  - 融合的逆行 + CRT + 输出：每个 rank 一段行，最后串行 `fuse_join`。
- 只有 Flat 是每个 worker 一个素数。
- W16 在 0.5–1M limb 达到 7.5–9×，约 50% 效率。
- SMT 让 tile 慢 2.2×，融合遍慢 35%，所以关掉。
- 每个 CCD 读带宽约 58 GB/s，两个核就能占满。
- W32 时用较小的 C（ColumnTransfer 规则）。
