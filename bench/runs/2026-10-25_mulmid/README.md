# 中间积 mulmid：实现、调优和参照测量（2026-10-25）

主人："I think next should be mulmid, then we port fp; after all we build int div/sqrt/... upon fp div/sqrt/..."。定义问到主人时，主人选了带误差界的中间积。设计 `docs/design/mulmid.md`，误差证明 `docs/proofs/mulmid-error.md`，契约 04 新增"近似整数乘积"一节。

## 1. 路由的调优

- 工具：`bench/ndjson/tune mulmid default OUT`（`plan::tune_mulmid`，只测中间积的候选，其余表从默认表原样带过去）。
- 运行：`bench/runs/2026-10-24_w8band/probe/pinrun_mt.py w8`（两把锁，锁频 4.55 GHz），team 在 W8 集合（12–15、8–11）上，调用者在 CPU 12；5 轮，每个样本约 20 µs；用时 12.4 s。
  - 原始记录 `tune-mulmid-a.ndjson.gz`（每个候选的 5 个样本），`tune-mulmid-a.err.txt`。
  - 期间 W8 集合以外没有 >5% 的负载。
- 结果：`bench/rules/tuning-2026-10-25m.bin` = 22y 的全部表（`tune show` 逐行相同）加中间积的路由，生成默认表 `src/gen/tuning_default.hpp`。

单线程（键 k = an + 1，按 (k − 1) × ⌊k/2⌋ 的 Newton 形状测）：

| 键 | 选择 |
|---|---|
| < 469 | S 级（bn ≤ 7 基例的带，其余 u52） |
| 469 – 98304 | PQ16 减环（环长 ≥ an + 1 的形状，45 个区间） |
| 98305 – 237568 | NTT48 Flat 环（np 5–10） |
| 237569 – 262947 | 整个乘积 |
| 262948 起 | NTT48 Flat 环（np 4、5、6） |

- 短边界限：较长边 512 以下 96，640–8191 约 48–96，8192 以上 1–16。
- team（W2、W4、W8）：1536 起是在该宽度上拆分的 PQ16 环，到 98304；之后是 team 上的整个乘积（NTT48 环只在调用者上跑）。W8 在 2305–2863 也选了整个乘积。

## 2. 门禁

- `mulmid_gate`：
  - 内核对独立参照的窗口：48 limb 以内的全部形状，u52 的各个边界（保护数字、行流、Karatsuba 阈值和上限、细带分块、长边终点），随机形状；
  - u52 的栈峰值 278,696 B，界 293,696 B；
  - 计划层：每种方法强制执行，在恰好等于报价的帧里（帧末 PROT_NONE 页）跑，误差落在计划报出的范围内；限额等于报价时得到同一个计划；
  - 默认表每个区间的两侧、短边界限；覆盖（每个形状的计划，其级都能跑它）。
- `mulmid_team_gate`：2、4、8 个 rank 的 team，结果在误差内，和串行同一计划时逐字节相同，帧恰好等于报价。
- 18 个门禁在 native、checked、asan 下全部通过；两个 team 门禁在 tsan 下通过。

## 3. bh 参照测量

（测量中）
