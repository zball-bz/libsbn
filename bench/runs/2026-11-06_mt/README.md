# 超越函数的多线程（2026-11-06）

主人："Do 2 first, then 1, then do an optimization pass of multithreading performance of all those transcendental functions."
（2 = asin、acos、atan2 的大尺寸，见 `../2026-11-06_trig_inverse`；1 = 双曲函数，见 `../2026-11-06_hyp`；这里是第 3 步。）

证明：`docs/proofs/fp-exp.md` §25（块的部分、分组、块内分叉、团队上的停止深度）、`fp-log.md` §17（log 的对偶）、
`fp-trig.md` §24（复的块、atan 的对偶）。代码：`src/plan/fexp_parts.hpp`（`chunk_cost`、`part_groups`、`chunk_split`、
`bs_team`、`chunk_team`、`run_chunks`、`team_stop`），`fexp.cpp`（`burst`），`flog.cpp`（`log_general` 的团队分支），`ftrig.cpp`
（`run_tchunks`、`cbs_team`、`cchunk_team`、`atan_team`）。门：`tests/gate/fp_team_gate.cpp`（新）。

## 1. 做法

以前团队上只有乘积用多个 rank，bit-burst 的块一个接一个算：W8 对 W1 只快 1.9–2.1 倍（exp、sin，65536 limb），W16 = W8。
- **块是独立的因子**：先收集，再分成部分并行算（exec_fork 递归），每部分的积在父部分的 rank 上合并；一个 rank 时原样逐个算
  （逐位相同）。
- **log、atan 的对偶**（读数依赖前面的转动）：读数从低精度副本读（P ≈ 2·停止深度 + 8 个 limb，副本按低精度因子转），
  全精度的因子最后一起分部分算；读数只影响快慢。
- **分组**：按逐块实测的代价模型（`chunk_cost`，10 % 以内）二分搜索完工时间，大块独占多个 rank，其余装桶。
- **一块在多个 rank 上**：二分树的顶层分叉；合并只要求左段长是 2 的幂，所以按 rank 比例选 a + 2^j 的切点（bs 自己的切点在
  N = 2^17 + 3420 时让一边拿走 97.5 % 的项）。
- **团队上停止得更深**：余项级数的标量步主要在一个 rank 上（W8 65536 limb：sin 15 %、atan 23 %），exp、atan 的停止深度 × 4，
  log、sin/cos/tan × 2（实测选的）。
- 双曲函数由 exp、expm1、log、log1p 组成，自动继承。

## 2. 实测（scratch 探针 `build/scratch/mt/mt.cpp`，`run.sh`，钉频 4.55 GHz，ABBA 各两次，中位数；用完删除）

W1 在 CPU 12，W8 = 12–15、8–11，W16 再加 0–7。旧 = HEAD（45074dc3）的四个计划文件，新 = 本树（库 175d9c6ae37edfed）。
原始输出 `final.txt`，比值 `final_ratios.txt`（同一点两次的最大差 8.8 %，多数 ≤ 1 %）。新 ÷ 旧：

| 函数 | W | 1100 | 2100 | 4200 | 8192 | 16384 | 32768 | 65536 |
|---|---|---|---|---|---|---|---|---|
| exp | 1 | 0.993 | 0.994 | 1.001 | 1.001 | 0.995 | 1.001 | 0.998 |
| exp | 8 | 1.001 | 0.634 | 0.311 | 0.280 | 0.282 | 0.339 | 0.403 |
| exp | 16 | 1.008 | 0.664 | 0.260 | 0.240 | 0.232 | 0.271 | 0.272 |
| log1p | 8 | 0.620 | 0.612 | 0.340 | 0.301 | 0.344 | 0.368 | 0.408 |
| log1p | 16 | 0.633 | 0.618 | 0.287 | 0.256 | 0.284 | 0.298 | 0.307 |
| sin | 8 | 0.598 | 0.494 | 0.433 | 0.423 | 0.444 | 0.461 | 0.483 |
| sin | 16 | 0.577 | 0.478 | 0.368 | 0.336 | 0.359 | 0.346 | 0.374 |
| atan | 8 | 0.401 | 0.361 | 0.371 | 0.322 | 0.362 | 0.381 | 0.429 |
| atan | 16 | 0.402 | 0.318 | 0.271 | 0.248 | 0.265 | 0.281 | 0.294 |
| asin | 8 | 0.410 | 0.386 | 0.373 | 0.321 | 0.358 | 0.388 | 0.430 |
| asin | 16 | 0.420 | 0.335 | 0.284 | 0.235 | 0.298 | 0.287 | 0.305 |
| atan2 | 8 | 0.393 | 0.370 | 0.362 | 0.324 | 0.361 | 0.380 | 0.394 |
| atan2 | 16 | 0.406 | 0.323 | 0.279 | 0.251 | 0.277 | 0.281 | 0.338 |
| sinh | 8 | 0.995 | 0.650 | 0.320 | 0.283 | 0.333 | 0.350 | 0.413 |
| sinh | 16 | 0.997 | 0.685 | 0.277 | 0.249 | 0.271 | 0.281 | 0.298 |
| atanh | 8 | 0.689 | 0.624 | 0.353 | 0.329 | 0.344 | 0.379 | 0.405 |
| atanh | 16 | 0.742 | 0.662 | 0.288 | 0.274 | 0.295 | 0.311 | 0.312 |

W1 全部 0.993–1.004（一个 rank 的路径不变）。对 W1 的加速（新）：4200 limb 起 W8 3.3–5.1 倍，W16 3.9–6.9 倍（`final_ratios.txt`）。

各步的份额（同样的探针，ABBA，W8 / W16，4200–65536 limb）：
- 块分部分 + log 的对偶（之前一步）对 HEAD：exp 0.41–0.50 / 0.37–0.49，sin 0.48–0.55 / 0.44–0.79，atan 0.48–0.58 / 0.44–0.65，
  log 0.41–0.45 / 0.36–0.46；
- 分组 + 块内分叉对上一步：exp、log 0.76–0.97 / 0.70–0.85，atan、asin 0.68–0.97 / 0.53–0.87，sin 0.88–1.01 / 0.89–0.95；
- 团队上的停止深度对不加深：exp 0.82–1.00，log 0.93–1.00，sin 0.84–0.96，atan 0.73–0.92。

## 3. 正确性

- `fp_team_gate`（新，4 个 rank）：exp、expm1、sin、cos、tan、atan、asin、acos、atan2、log、log1p、sinh、tanh、asinh、atanh，
  600–6000 limb，各种参数区间（整数部分并进顶块、e^n、接近 1、深起点），在计划的精确报价上（帧尾 PROT_NONE；少一个字节
  insufficient）与一个 rank 的结果差 < 2^(leps + 1)，参数不变，一次调用与计划逐位相同。91 例 0.42 s；checked、ASan 69 例。
- 全部 72 个门通过（库 175d9c6ae37edfed）；fp 的 12 个门 checked、ASan 通过。

## 4. 变异（`mutate.py`，结果 `mutate.txt`）

22 个，native 门抓到 16 个。存活的 6 个：
- 结点的输出少报一个（bs 的、复的）：native 有余量；checked 构建抓到（帧的 take 越界）。
- log 的副本反向转：读数只影响快慢，dioph 的级数空间按最大项数报价，结果仍对；checked 的"读数在深度以下"不变式抓到。
- 报价只考虑对半拆分：等价（内部结点分支主导时，任意二叉拆分的报价之和相同：每个内部结点 prod + 4 out，叶子 part(1)）。
- log、atan 的副本不封顶：不可达（dioph 至多 J 次读数、burst 停在约 Wd/64；atan 的 Wd = k + D0 + 1，D0 ≥ k/2 走 tiny 路径），
  上限只是防御；checked 构建每次转动后核对副本在 s、sh 之内。

## 5. bh

未测（推迟）：bh 的 fpbench 没有这些函数的团队模式，W16 的 rank 里包括 CPU 3（桌面 Firefox 的线程在那里），与三角反函数、
双曲函数的 bh 计时一起在安静时做。

## 6. 缺口

- exp、sinh 在 1120 limb 以下没有块（dioph 不分块），团队只用于乘积：W8 = W1。
- 余下的串行部分：余项级数的标量步、最后的除法；W16 65536 limb 的 exp 有约 1/3 不在部分里。
- 深块的粒度：W8 65536 limb 每个 rank 一或两个深块，部分比理想慢约 19 %（分时共享多 rank 组可再省一些）。
- 多 rank 的效率 0.85 是一个常数（2 个 rank 实测）；3 个以上更低。代价模型只在 exp 的块上测过，log、三角用同一模型。
- 一块的分叉只在 ≥ 64 项的结点；部分的报价是上界，不紧（见 §4）。

## 6. bh 的 MT 行（2026-11-06，主人："ok，开始做0,1两步"，路线图阶段 0 第 1 项）

`run_bh.sh`、`segs_bh.txt`：fexp、flog、fsin、fatan、fasin、fatan2、fsinh、fatanh 在 hot-w8、hot-w16（bh `--cpuset w8 / w16`，
fpbench 从 768 limb 起在团队上），版本 v4-1106g（库 974b260e9f4da9c2：本轮 MT 之后、去重之后），k 768..65536，2 种布局；
重测用 `bench/runs/2026-11-05_log_large/retry.py`。112 段：W8 的 56 段全部入库；W16 的 56 段入库 35 段，21 段 4 次都
没过卫生线（W16 用 CPU 0–7，桌面的 Firefox、kwin、qq、t3code 在那边：计时开始时占用、兄弟核忙），留待桌面空闲时重测：
- w16 exp 3072 6143
- w16 exp 24576 49151
- w16 exp 49152 65536
- w16 sin 6144 12287
- w16 sin 12288 24575
- w16 sin 24576 49151
- w16 atan 768 1535
- w16 atan 3072 6143
- w16 atan 12288 24575
- w16 atan 24576 49151
- w16 atan 49152 65536
- w16 asin 1536 3071
- w16 asin 3072 6143
- w16 asin 6144 12287
- w16 asin 49152 65536
- w16 atan2 768 1535
- w16 atan2 3072 6143
- w16 atan2 6144 12287
- w16 sinh 768 1535
- w16 sinh 6144 12287
- w16 atanh 24576 49151

对单 rank 的最新一行（CROSS；W1 只测到 16384，exp 的 W1 行只到 4096）：W8 / W1 与 W16 / W1，768..4096 与 4097..16384：

| | W8 | W16 |
|---|---|---|
| exp | 0.64 / — | 0.73 / — |
| log | 0.55 / 0.23 | 0.59 / 0.18 |
| sin | 0.45 / 0.29 | 0.42 / 0.27 |
| atan | 0.34 / 0.25 | 0.26 / 0.19 |
| asin | 0.35 / 0.26 | 0.40 / 0.18 |
| atan2 | 0.34 / 0.25 | 0.26 / 0.18 |
| sinh | 0.65 / 0.22 | 0.58 / 0.18 |
| atanh | 0.57 / 0.23 | 0.62 / 0.20 |

（W16 的带有缺段，按在场的点平均。）页面：[fexp](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fexp%3Alibsbn%3Av4-1106g%22%2C%22base%22%3Atrue%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot-w8%22%2C%22hot-w16%22%5D%2C%22bands%22%3A%5B%5B768%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%5D%2C%22rel%22%3Atrue%7D)、[flog](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22flog%3Alibsbn%3Av4-1106g%22%2C%22base%22%3Atrue%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot-w8%22%2C%22hot-w16%22%5D%2C%22bands%22%3A%5B%5B768%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%5D%2C%22rel%22%3Atrue%7D)、[fsin](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fsin%3Alibsbn%3Av4-1106g%22%2C%22base%22%3Atrue%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot-w8%22%2C%22hot-w16%22%5D%2C%22bands%22%3A%5B%5B768%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%5D%2C%22rel%22%3Atrue%7D)、[fatan](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fatan%3Alibsbn%3Av4-1106g%22%2C%22base%22%3Atrue%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot-w8%22%2C%22hot-w16%22%5D%2C%22bands%22%3A%5B%5B768%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%5D%2C%22rel%22%3Atrue%7D)、[fasin](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fasin%3Alibsbn%3Av4-1106g%22%2C%22base%22%3Atrue%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot-w8%22%2C%22hot-w16%22%5D%2C%22bands%22%3A%5B%5B768%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%5D%2C%22rel%22%3Atrue%7D)、[fatan2](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fatan2%3Alibsbn%3Av4-1106g%22%2C%22base%22%3Atrue%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot-w8%22%2C%22hot-w16%22%5D%2C%22bands%22%3A%5B%5B768%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%5D%2C%22rel%22%3Atrue%7D)、[fsinh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fsinh%3Alibsbn%3Av4-1106g%22%2C%22base%22%3Atrue%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot-w8%22%2C%22hot-w16%22%5D%2C%22bands%22%3A%5B%5B768%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%5D%2C%22rel%22%3Atrue%7D)、[fatanh](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fatanh%3Alibsbn%3Av4-1106g%22%2C%22base%22%3Atrue%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot-w8%22%2C%22hot-w16%22%5D%2C%22bands%22%3A%5B%5B768%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%5D%2C%22rel%22%3Atrue%7D)。

