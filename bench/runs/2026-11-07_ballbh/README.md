# 2026-11-07 ball 半径紧度与中点修剪的收益（ballbench v4-ballbench-4，bh v4-1107p）

契约 04"半径紧度（bh）"与"中点修剪的收益可见"（checks.md 04-4、04-8）。

- **驱动：** `bench/ndjson/ballbench.cpp`，harness 从 v4-ballbench-3 升到 v4-ballbench-4，改了两处：
  - **半径的第三个切片：** x2 = −32，半径 2^(top − 32)。这时半径占主导，中点修剪到约 64 位（契约 04 的修剪）。
    - 库里不加修剪开关：开关就是隐藏状态。
    - 同一精度下，精确输入（x2 = 0，中点满精度）的时间 ÷ 宽半径的时间，就是修剪的收益。宽半径一侧还多做了半径运算，所以这个比值低估了收益。
  - **v4 行的两个 fact（计时之外算）：**
    - `tight`：结果半径 ÷ 真实误差。真实误差取输入 ball 各角点与中点上 |f(x) − M| 的最大值，f 用同一 ball 运算、精度高 128 位、在精确输入上算。
    - `rad_bits`：半径相对 p 位末位的 log₂。
    - bh 单位 `radius/err` 就是 tight。
- **运行：** W1，CPU 3，库 `4dbf8dc0ff820600`；20 个算子 × k = 1..512（1/16 倍频程）× 三个切片，只跑 v4 行。分 4 组，每组 4 个布局。
  - 有一组开始时计时 CPU 上有 firefox（占 10%），已重测，旧的那次在 bh 标为 invalid。
  - hygiene：每个进程约 300 次非自愿切换，没有别的标记。
- **汇总：** `summarize.py RUN_DIR ...` → `summary.txt`。按算子与 k 的带：三个切片上 tight 的中位数与最大值，以及精确 ÷ 宽的时间中位数。
- **页面（bsqrt 在 radius = 8 时的 radius/err）：**
  http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22bsqrt%3Alibsbn%3Av4-1107p%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22where%22%3A%7B%22radius%22%3A%5B8%5D%7D%2C%22unit%22%3A%22radius%2Ferr%22%2C%22bands%22%3A%5B%5B1%2C8%5D%2C%5B9%2C64%5D%2C%5B65%2C512%5D%5D%2C%22rel%22%3Afalse%7D

## 结果

- **精确输入（只有舍入项）：**
  - 半径 ÷ 真实误差的中位数在 5–22；个别点因为中点碰巧极准，比值很大。
  - 半径是 2^leps 量级的界，真实误差是 0 到半个末位之间的随机量，所以这个数度量的是舍入界的保守程度。
  - mul、add 对精确输入给出精确结果（半径 0），没有这一项。
- **带半径的输入（末 8 位、宽）：**
  - 多数函数是 1.00：exp、expm1、log、tan、asin、acos、atanh、acosh、cbrt、root7、div、mul、add。
  - 偏松的有：

    | 函数 | 半径 ÷ 真实误差 |
    |---|---|
    | atan2 | 约 2.9 |
    | sqrt | 2.0 |
    | log1p | 约 1.75 |
    | atan | 1.5 |
    | sin、cos | 1.3–1.5 |
    | sinh、cosh | 1.4–1.6 |
    | pow | 1.2–1.3（最大 2.2） |
    | asinh | 1.2–1.3 |

  - sqrt 的 2.0 与 atan2 的 2.9 是系统性的，大概是导数界按不利方向取了一个常数因子。这些是改进项，包含性不受影响（ball_elem_gate 用独立参照查包含性）。
- **修剪的收益（精确 ÷ 宽，同一 p）：**
  - 65..512 limb：25–310 倍，例如 bmul 78、bexp 137、bsin 约 280、batan 约 310。
  - 9..64 limb：4–22 倍。
  - 1..8 limb：0.6–2.5 倍。badd 在 1..8 limb 是 0.58：宽半径一侧的半径运算比省下的中点计算还贵。
