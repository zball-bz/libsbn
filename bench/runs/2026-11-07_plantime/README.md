# 2026-11-07 规划时间与报价紧度（plantime，bh v4-1107p）

契约 01"查询加 prepare 单独显示"、02"报价紧度"、05"规划时间""报价/峰值""L 级查询的成本目标"（checks.md 01-2、02-2、05-6、05-9、05-11）。

- 驱动：`bench/ndjson/plantime.cpp`（bh NDJSON，harness v4-plantime-1，`config/bench.json` 的 ndjson `plantime`，2 个布局）。
  - 每个计划入口、每个尺寸 n（1/16 倍频程，从 16 到各自上限）三种模式：
    - `query`：只算本运算的计划层查询，限额与一次调用相同（region 的余量、1 个 rank）；
    - `execute`：拿这个计划执行，prepare 和按规则重算的子计划都在里面；
    - `fresh`：公开的一次调用。
  - 每个点的 facts：`quote`（计划的帧报价）；`peak`（在恰好等于报价的帧里执行时的高水位）；`touched`（毒值扫描：实际写到的最高字节）；`route`（方法或算法）。
  - 15 个入口：plan_mul、plan_sqr、plan_mulmid、plan_divrem、plan_sqrtrem、plan_gcd、plan_gcdext、plan_format、plan_parse、plan_fdiv、plan_fsqrt、plan_fexp、plan_flog、plan_fsin、plan_pi。
- 运行：W1，CPU 3，库 `4dbf8dc0ff820600`（a85a1cdd）。3 个进程（布局 L0..L2），每个约 41 s。hygiene：每个进程约 440 次非自愿切换，没有别的标记。
  - 页面示例（divrem 的 query 与 fresh）：
    http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22plan_divrem%3Alibsbn%3Av4-1107p%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22query%22%2C%22fresh%22%5D%2C%22bands%22%3A%5B%5B16%2C255%5D%2C%5B256%2C4095%5D%2C%5B4096%2C65535%5D%5D%2C%22rel%22%3Afalse%7D
- 汇总：`summarize.py`（读运行目录的原始记录）→ `summary.txt`。两项指标：
  - 查询占一次调用的比例：每个点取各进程的中位数，再在倍频程带内取中位数和最大值；
  - 报价 ÷ 峰值、报价 ÷ 实写。

## 结果

- **查询占比：**
  - 4096 limb 以上，各入口中位数都 ≤ 0.5%，只有 π 是 1.1%（最大 2.2%）。
  - 256..4095：中位数 ≤ 2.7%，π 是 6.2%（最大 15.6%）。
  - 16..255：π 49%，format/parse 11%，mul/sqr/mulmid 4–7%。注意 S、M 级的一次调用不查询，这里的 query 测的是计划层查询本身，fresh 并不付这份成本。
  - 对照 v3：mul 的 `pq16::select` 约 5.5k 周期，NTT 几何查询约 6.7k 周期；v4 的 mul 查询在 4096–65536 limb 是 200–410 周期。
- **报价紧度（报价 ÷ 峰值）：**
  - 中大尺寸多数在 1.000–1.03。
  - 偏松的几处：
    - gcdext：中位 1.6–2.4，最大 4.8（64 limb）；
    - gcd：最大 1.33；
    - π：256..4095 最大 1.65；
    - 小尺寸的 divrem 1.76、parse 1.43、sqrtrem 1.32；
    - flog、fsin：1.07–1.16。
  - 报价 ÷ 实写比报价 ÷ 峰值最多再高 0.5，多出的是取了但没写的字节，例如 mul 在 256..4095 达 1.31。
  - 报价不完整的情况（峰值 > 报价）一个都没有：执行都在恰好等于报价、后接保护页的帧里，门禁 ladder_gate 和 coverage_gate 也查同一件事。

## 目标（05-11，2026-11-07 按本次测量定，写进契约 05"成本预算"）

查询占一次调用的比例，按倍频程带取中位数（bh 的 plantime 曲线，query ÷ fresh）：

| 入口 | 256..4095 | ≥ 4096 |
|---|---|---|
| 乘积（mul、sqr、mulmid）、除法、开方、gcd 族、进制两向、fp div/sqrt | ≤ 5% | ≤ 1% |
| fp exp、log、三角（各自的计划层查询） | ≤ 2% | ≤ 0.5% |
| 常数（π） | ≤ 10% | ≤ 2% |

本次测量都在目标以内。偏松的报价（gcdext 最大 4.8 倍、π 1.65 倍）记在 checks.md 02-2，是以后的改进项；报价正确性不受影响。
