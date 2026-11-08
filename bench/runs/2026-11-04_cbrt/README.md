# fp cbrt（2026-11-04，functions.md 7 第 2 步）

内核 `src/core/fp/cbrt.cpp`，大精度 `src/plan/fp.cpp` 的 `cbrt_run`，接口 `api/fp.hpp` 的 `fp::cbrt`，证明
`docs/proofs/fp-cbrt.md`，门 `fp_cbrt_gate`、`fp_cbrt_forced_gate`、`fp_cbrt_large_gate`。库 6832d55d093833ca（ver v4-1104h）；
提交时的归档 bc4b004c6e946e13 只多了注释（调试信息的行号），机器码相同（`tools/same_code.py`：3471 个代码段、966 个数据段一致）。

## 1. bh（harness v4-fpbench-2，方法 fcbrt）

`run.sh`：small（k 1..512，hot + cold，24 个布局）、large（k 513..65536，hot，4 个布局）、comp（MPFR `mpfr_cbrt`、arb 和
mp_real 的 `root_ui(·, 3)`，k 1..4096，hot，1 个进程）。计时器（fpbench + fpcomp，库 6832d55d093833ca、libflint.a
b816fa3d50635c0e、libmpfr.a 48a6fe567b6ae506、libgmp.a ea7e418c6060daf8）跑完删掉。small 的第一轮开始时 plasmashell 占了
计时 CPU 10 %，标了 +invalid 重跑；三轮的卫生都是 ok。

对手 / v4（时间比，> 1 是 v4 快；CROSS）：

| k | 1..2 | 3..4 | 5..16 | 17..64 | 65..256 | 257..512 | 513..1024 | 1025..4096 |
|---|---|---|---|---|---|---|---|---|
| MPFR 4.2.2 | 3.27 | 3.43 | 2.16 | 1.79 | 2.47 | 3.11 | 4.07 | 5.50 |
| FLINT arb | 6.22 | 4.69 | 2.35 | 1.86 | 2.48 | 3.13 | 4.07 | 5.50 |
| FLINT mp_real | 6.70 | 10.95 | 6.46 | 4.10 | 3.84 | 3.71 | 3.60 | 3.22 |

页面：v4 和三个对手，hot 和 cold
http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fcbrt%3Alibsbn%3Av4-1104h%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22fcbrt%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fcbrt%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fcbrt%3Aflint%2Fmp_real%3A3.7-dev%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%2C%22cold%22%5D%2C%22rel%22%3Atrue%7D

（run 31161dd4（+invalid）、720c3b54、26176ee2、bfaddc91；原始数据在 bh 的 archive。）

## 2. 探针（`probe.cpp`，`longpin.py 3`，4.55 GHz 固定，ns / 次，热缓存；x ∈ [1, 2)·B^0 的 n 个 limb，leps = −64n，k = n + 2）

`probe.txt`。v4 / MPFR 0.31..0.62，v4 / FLINT root_ui 0.09..0.31，cbrt / sqrt 2.0..3.3：

| n | v4 cbrt | v4 sqrt | MPFR cbrt | FLINT root_ui 3 |
|---|---|---|---|---|
| 1 | 65.6 | 32.1 | 171.3 | 622.2 |
| 4 | 116.9 | 52.2 | 319.3 | 1029.6 |
| 16 | 371.1 | 124.7 | 675.5 | 2030.3 |
| 64 | 1423.7 | 564.5 | 2577.4 | 4785.4 |
| 256 | 6186.1 | 2063.6 | 18184.3 | 24725.8 |
| 500 | 16235.5 | 5210.2 | 50813.7 | 51878.1 |

这一轮的过程（同一个探针，n = 1 / 500）：第一版在通用的 fp 入口上 172 / 23300 ns（入口的形状逻辑占大半）→ 定点、core
乘积 123 → 窗口只取 ⌈(P + 8)/64⌉ 个 limb 108 → 一步的定长路径 79 → /3 移出依赖链 74 → 种子换成表 + Halley（libm 的
cbrt 加除法占 29 ns）64 → 两步定长路径（n = 2..4：146 → 114）；500 limb：残差 c0³ 改用中间积 18500 → 16200。

## 3. 测量的决定

- **中间积**（`mulmid_probe.cpp`，形状 (2H + 3) × H，ns）：H = 12 起 mulmid_u52 比全乘快（39.8 → 32.0；H = 64：425 → 257；
  H = 256：4774 → 2310），H = 8 时全乘更快（27.3 对 30.4）：root 在 H ≥ 12 用中间积。
- **种子**：100 万个随机输入的第一步 zE 全部 ≥ 50（|ε0| ≲ 2^−51.6），定长路径从不回退。
- **栈**：每个 k = 1..512 量过（全 1 和随机，三种指数余数）：峰值 / max(6144 + 104k, 2048 + 168k) ≤ 0.950（k = 182），
  512 时 81,556 B；声明的界 max(6144 + 112k, 2048 + 176k)。定长路径 920 B。
- **门**：fp_cbrt_gate 2.2 s（54,723 个精确核对，最差 |误差|/2^leps 0.58），forced 0.06 s（每条罕见路径和九个定长尺寸都
  走到），large 0.06 s（360 个 Newton 计划，k 到 6000）；ASan、checked 也过。变异测试（7 个内核、5 个大精度）：除了
  "残差网格粗 2 个 limb"（设计的 2 个 limb 守护，§7）和"报价漏掉除法"（测到的尺寸上除法的帧小于乘法的）以外都被抓到；
  "认证过度信任"只有 forced 门抓到（正常输入不靠它）。

## 4. 没做的

- k > 512 没有调优表（`fp_route_op` 没有 cbrt），一律 S 核到 512、以上 Newton 级；k = 513 比 512 慢一倍（150k 对 76k
  周期：一整级）。
- k 17..64 对 MPFR 只有 1.8×：通用路径的胶水（div3、循环）还占一半左右。
- team（MT）没量。
