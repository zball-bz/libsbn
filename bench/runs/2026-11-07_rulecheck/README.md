# 2026-11-07 规则质量与阈值处的平滑（rulecheck v4-rulecheck-2，bh v4-1107r）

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
- **测法（v4-rulecheck-2）：** 每个候选先定批大小、各热身一批，然后 3 轮，每轮每个候选测一批，每轮换起点，取各自最快的一批。
  - 第一版 v4-rulecheck-1 是一个候选测完再测下一个，先测的总是规则。规则因此比计划逐字节相同的强制候选慢 3–10%（gcd 在 470..1069 limb，`gcd_query` 和 `gcd_query_forced` 的计划逐字段核对过）。
  - 那两次运行在 bh 里已标为 hidden。
- **运行：** W1，CPU 3，库 `afead5656ae90894`（v4-1107r：gcd 改了换点，见下）；3 个进程（布局 L0..L2）。hygiene：每个进程约 200 次非自愿切换。
- **汇总：** `summarize.py` → `summary.txt`。
  - 05-7：每个点取各进程中位数，规则 ÷ 最优按带统计。
  - 05-8：规则的方法在相邻两个格点之间换的地方，两侧"所选 ÷ 另一个"。

## 结果（v4-1107r）

- **gcd 的换点（主人 2026-11-07 定：按速度）：** 第一版测出规则在 1024 limb 以上才换到 HGCD。1024 是 `core::gcd::small_max`（不用帧的界），而 HGCD 约在 160 limb 与 Lehmer 持平、390 以上快 2–16%。
  - 现在 `plan::gcd_hgcd_min = 384`：gcd 与 Jacobi 在 384 limb 以下走不用帧、不失败的小内核，之上走 HGCD。Jacobi 的曲线和 gcd 一样，单独测过。
  - 改后 gcd、jacobi 的规则 ÷ 最优处处 ≤ 1.017；换点两侧：378 limb 处所选（small）慢 1.6% / 1.1%，395 处所选（hgcd）快 2.3% / 1.9%，都在噪声内。
- **规则 ÷ 最优（05-7）：** 中位数 1.000–1.011。超过 3% 的点：
  - fsqrt 在 636、664、1448 limb：最多 1.085；
  - fdiv 在 1448：1.065；
  - sqrtrem 在 558：1.044（余数用低半还是环）；
  - divrem 在 16–28 limb：最多 1.112；
  - fdiv 在 61–70 limb：最多 1.034。
- **阈值处（05-8）：** 换点两侧所选多数都更快（0.71–0.99）。所选更慢的都在 fp 的 km / km_spec / km_root 路由表上：
  - fsqrt 在 636（8.5%）、664（3.0%）、1448（7.3%）；
  - fdiv 在 1448（6.4%）。
  - 这是调优表的改进项（重新调优 fp 路由）。
- **乘积（mul、sqr、中间积、不平衡积）：** 规则就是调优器（`bench/ndjson/tune.cpp`，契约 05"调优表"）的离线完整搜索的输出：每个候选在 bh 上测，表按 1.5% 的容差生成。
  - 规则质量的证据是调优器的运行，和换表的 A/B。
  - 本驱动不覆盖乘积：mul 的查询没有强制路线的接口。
