# 2026-11-07 规则质量与阈值处的平滑（rulecheck，bh v4-1107p）

契约 05"规则质量（bh）"和"阈值处的平滑（bh）"（checks.md 05-7、05-8）。

- **驱动：** `bench/ndjson/rulecheck.cpp`（bh NDJSON，harness v4-rulecheck-1；`config/bench.json` 的 ndjson `rulecheck`）。
  - 1/16 倍频程网格从 16 起，每个点计时规则的 fresh 成本和每个候选的 fresh 成本（强制查询加执行，一次计时调用）：
    - 规则：lib libsbn，ver v4-1107p；
    - 候选：lib libsbn/diag，ver v4-1107p.<候选>。
  - 入口与候选：
    - rq_divrem（2n / n）：school、single、blocks，各带余数 low / ring / split；
    - rq_sqrtrem（2n）：word、single.low、single.ring；
    - rq_gcd（n, 15n/16）：small（Lehmer）、hgcd（默认开关）；
    - rq_finv、rq_fdiv、rq_fsqrt、rq_frsqrt（k = n）：强制查询接受的每个 fp_method。
  - 一次调用超过 5000 万周期的候选在该尺寸停下，以上不再试。
  - bh 里 `rq_X:libsbn:v4-1107p / rq_X:*best*` 就是"规则所选 ÷ 最优"。
- **运行：** W1，CPU 3，库 `4dbf8dc0ff820600`；3 个进程（布局 L0..L2），每个 18 s。hygiene：每个进程约 190 次非自愿切换。
- **汇总：** `summarize.py` → `summary.txt`。
  - 05-7：每个点取各进程中位数，规则 ÷ 最优按带统计。
  - 05-8：规则的方法在相邻两个格点之间换的地方，两侧"所选 ÷ 另一个"。

## 结果

- **规则 ÷ 最优（05-7）：** divrem、fdiv、finv、frsqrt、fsqrt、sqrtrem、gcd 的中位数都在 1.000–1.017。超过 3% 的点：
  - **gcd 在 395..1024 limb：** 64 个点里 25 个，最多 1.25。规则在 1024 limb 以上才从 Lehmer 换到 HGCD；HGCD（默认的 leaf 96、finish 768）从约 390 limb 起就更快。
    - 1024 是 `gcd_small_max = core::gcd::small_max`，不是按速度定的：在它以下 gcd 走机器栈、不用帧、不会失败（gcd.md）。
    - 提前换到 HGCD，就要让 395..1024 limb 用帧、可能报 insufficient。这是设计上的取舍，交主人定。
  - fsqrt 在 636、1448 limb：1.084、1.061（km_spec 与 km_root/km 的路由表）。
  - fdiv 在 1448：1.041。
  - sqrtrem 在 558：1.053（余数用低半还是环）。
  - divrem 在 16、21、59、61 limb：最多 1.057（小尺寸的余数选择）。
- **阈值处（05-8）：** 换点两侧所选多数都更快（0.72–0.99）。所选更慢的有：
  - gcd 在 1024 limb 处，small 比 hgcd 慢 18.8%（同上）；
  - fsqrt 在 636 处慢 8.4%、在 664 处慢 2.6%，在 1448 处慢 6.1%；
  - fdiv 在 1448 处慢 4.1%。
  - fp 的这几处都在 km / km_spec / km_root 路由表的换点上，重新调优可以改进。
- **乘积（mul、sqr、中间积、不平衡积）：** 规则就是调优器（`bench/ndjson/tune.cpp`，契约 05"调优表"）的离线完整搜索的输出：每个候选在 bh 上测，表按 1.5% 的容差生成。
  - 规则质量的证据是调优器的运行，和换表的 A/B（2026-10-21：M3 折回应延到约 56800 limb，−3 到 −9%）。
  - 本驱动不覆盖乘积：mul 的查询没有强制路线的接口。
