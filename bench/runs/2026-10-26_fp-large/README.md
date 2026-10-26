# fp-large 第 1 步：任意尺寸的 fmul / fsqr，200 limb 以上按实测分派（2026-10-26）

计划：`docs/design/fp-large.md`（主人 2026-10-26 同意；§6 的决定：200 limb 以上按实测分派，和整数乘积一样；范围到 2²²、
W1..W16）。证明：`docs/proofs/fp-large.md` §1。

## 1. 做了什么

- **入口：** `src/api/fp.hpp`：带 exec 的 `sbn4::fp::mul` / `sqr`。k ≤ 200 内联 S 级内核；之上查这个运算的调优表
  （`plan/fp.hpp`、`fp.cpp`）：S 级内核（到 512）、窗口的整个积（`sbn4::mul` / `sqr`，高半形状留最高 k limb）、零扩展窗口
  的中间积（`sbn4::mulmid`，只 mul）。查询 / 执行 / 说明和整数积一样（契约 05：计划只存本层的决定，积在执行时按同样的规则
  重新规划；报价按每次取帧的对齐计）。`spec/entries.json` fp_mul_x / fp_sqr_x（L 级，机器栈 135,168 B，门禁量到 11.9 KB）。
- **调优：** 调优 blob 第 10 版：六个 fp 路由槽（mul、sqr 现在用，inv、rsqrt、div、sqrt 留着）；`tune fp BASE OUT`
  （`plan::tune_fp`：k 201..2²² 的 1/16 倍频程格点，每个方法量一次，按 1.5 % 容差取区间，其余的表照 BASE），89 s。默认表
  `tuning-2026-10-26a`：fmul 的 S 级内核到 310（我原来估的 400 偏大），fsqr 到 458，之上整个积；72K 以上整个积和中间积
  在容差里交替。
- **门禁：** `fp_large_gate`（k 201..65537 每个方法强制、恰好等于报价的帧、和整个操作数的精确积比，最坏 2 单位；短操作数
  精确；一次调用的入口；比报价小的帧；栈）。24 个门禁全过。
- **计时程序：** fpbench 到 2²²（`KMAX`；512 以上 max(2, 16384/k) 个槽，输出 2n limb，超出 `BH_RAM_BUDGET` 的点跳过）；
  bh 的 `--cpuset` 给 team 和模式 `hot-wN`；每点带 facts（路由的方法、积的算法和 rank 数）；对手行（MPFR、FLINT 的 arf /
  arb / nfloat / mp_real、GMP mpf，`bench/ndjson/fpcomp.c`，研究副本 comp6.c 的调用，可变的池，热轮是直接调用的循环）在
  同样的池上、同一个计时程序里；harness 升到 **v4-fpbench-2**（§3）。

## 2. 结果（ver v4-1026c，W1，hot，v4-fpbench-2）

**对手**（每个 x 最快的对手 ÷ v4，> 1 是 v4 快；对手到 2¹⁶，mul / sqr / add / sub 到 2²⁰）：

| 方法 | 1..4 | 5..16 | 17..64 | 65..512 | 513..4096 | 4097..65536 | 65537..2²⁰ |
|---|---|---|---|---|---|---|---|
| fadd | 1.40 | 2.24 | 2.30 | 2.01 | 2.41 | 2.56 | 1.77 |
| fsub | 1.88 | 2.48 | 2.49 | 2.05 | 2.71 | 2.54 | 1.75 |
| fmul | 1.88 | 1.55 | 2.96 | 4.39 | 3.31 | 2.88 | 2.18 |
| fsqr | 2.15 | 1.68 | 2.12 | 4.19 | 3.75 | 3.36 | 2.52 |
| fdiv | 1.56 | 1.48 | 2.04 | 4.63 | — | — | — |
| inv | 2.76 | 2.21 | 3.18 | 6.01 | — | — | — |
| fsqrt | 3.35 | 2.08 | 1.71 | 2.87 | — | — | — |
| rsqrt | 8.81 | 4.02 | 4.57 | 5.48 | — | — | — |

（fdiv、inv、fsqrt、rsqrt 在 512 以上是第 2–4 步。大 k 上最快的对手是 FLINT 的 arb / arf / mp_real。）

**fp 层对整数积的开销**（ns；fmul / fsqr 是 fpbench 的 hot，mul / sqr 是 bh 的 fresh 参考版 v4-1024u，两个计时程序）：

| k | 256 | 512 | 1024 | 4096 | 16384 | 65536 | 262144 | 1048576 | 4194304 |
|---|---|---|---|---|---|---|---|---|---|
| fmul ÷ mul(k, k) | 0.78（S） | 1.00 | 1.02 | 1.01 | 1.02 | 1.01 | 1.08 | 1.06 | 1.00 |
| fsqr ÷ sqr(k) | 0.72（S） | 0.98 | 1.01 | 1.00 | 1.00 | 1.01 | 1.03 | 1.04 | 1.01 |
| fmul W16 加速比 | — | — | 1.32 | 2.81 | 4.08 | 5.45 | 4.88 | 6.67 | 8.69 |
| mul W16 加速比 | — | — | 1.31 | 2.95 | 4.28 | 5.67 | 7.70 | 9.59 | 10.09 |

- 和 v4-1025m（同一个旧 harness 的跨次比较）：fmul 311..458 0.90、459..512 0.75；fsqr 459..512 0.97；200 以下不变。
- 平滑：fp 层的切换点（310/311、458/459、512/513）没有台阶；曲线上的台阶是整数积自己的（例如 fsqr 71468 → 74632 +19 %，
  PQ16 折回 → NTT48）。
- 页面：<http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fmul%3Alibsbn%3Av4-1026c%22%7D%2C%7B%22k%22%3A%22fmul%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fmul%3Aflint%2Fmp_real%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fmul%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fmul%3Agmp%2Fmpf%3Adefault%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%7D>（fmul 和对手）、<http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fsqr%3Alibsbn%3Av4-1026c%22%7D%2C%7B%22k%22%3A%22fsqr%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fsqr%3Aflint%2Fmp_real%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fsqr%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22fsqr%3Agmp%2Fmpf%3Adefault%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%7D>（fsqr）、<http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fmul%3Alibsbn%3Av4-1026c%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%2C%22hot-w2%22%2C%22hot-w4%22%2C%22hot-w8%22%2C%22hot-w16%22%5D%7D>（fmul 的 team 宽度）、<http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fmul%3Alibsbn%3Av4-1026c%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22fmul%3A%2Abest%2A%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C512%5D%2C%5B513%2C4096%5D%2C%5B4097%2C65536%5D%2C%5B65537%2C1048576%5D%5D%2C%22rel%22%3Atrue%7D>（fmul ÷ 最快的对手，分段）。

## 3. 计时程序的问题：64 组新比特被分支预测器学会了

- d6bench / v4-fpbench-1 每轮把 64 组里的下一组最高两个 limb 写进槽里，让分支预测学不会操作数。64 组每 64 轮重复一次，
  预测器能学会：同一个点上 1 个预热 + 3 批和 20 批长批次的差，v4 fdiv k = 1 是 42 对 14 周期，MPFR fmul k = 1 33 对 15，
  fsqrt k = 3 172 对 149。一行跑多少轮由它自己的耗时决定，所以 hot 的数字（和行之间的比）取决于学到了几成。
- 改成 4096 组（`MUTSETS`，2 MB，顺序读）：短批和长批差在几个百分点以内，v4 fmul k = 1 不变（10.9）。harness 改名
  **v4-fpbench-2**；今天 v1 的运行都标了 hidden，八个方法在 v2 下重量了（v4-1026c）。
- 影响：v4 自己的 hot 曲线和 v1 差 ±2 %（fdiv 1..4 +11 %）；d6bench 给对手 7 批，对手在 k ≤ 2 被学得更多，旧的对手比较在
  那里偏向对手（例如 fmul 1..4 最快的对手 1.30 → 现在 1.88）。
- cold 模式和 harness 无关地按进程双峰（fadd k = 1 净 35 或 60–95 周期，v1 的移植运行里 13 个进程低、11 个高，今天 7 个低），
  24 个进程的中位数会跳：跨次的 cold 比较没有意义，只有同一进程里配对的比较可信（移植 README §3 的布局噪声）。

## 4. 下一步要用的杠杆

- **高半积的拷贝：** 高半形状把 2k limb 的积写进帧再拷最高 k limb（1M limb 时 8 MB，串行）：262K–1M 上 +3–8 %，W16 的
  加速比 4.9–6.7（积本身 7.7–9.6）。积只写出窗口（谱接口的 emit 窗口，第 5 步）或在 team 上拷。
- fdiv、inv、fsqrt、rsqrt 的对手基线到 2¹⁶ 已有；它们的大 k 方法在第 2–4 步。

## 5. 收据（给代理和复核的人）

- 调优：`tune-fp-1026a` d41bf35d-29a7-42ec-a019-7d31aea7f126（89 s，上下文切换标记；值不受影响，见 bh-run-noise 的经验）。
- v4-fpbench-2：small f321936f-9ab5-4864-8170-05d586799342，large 22dcff15-b5e2-42a6-b79b-22e2cd95bb86，w2 a376be54-ee32-4ef1-bbcb-cbce9741c05f，
  w4 e2d4e274-ec1f-46e9-a583-b808e2066e2a，w8 80c7e153-2780-417b-b794-7fc7a677029f，w16 d595b6a0-3989-4ac2-a792-ff8998ea9d41，
  comp 1945810d-f7a5-4d6a-b4cc-4e4c8c8b9d52，comp2 fa0ef167-ce80-42ed-a3a4-04ca54f42656；脚本 `run_step1.sh`。
- v1（hidden）：cd114340、a102fe51、c02d8380、c91cb413、58dd6c91、1ad1e1a0、9bb95c0e、7f656266。
- 计时程序：`FPBENCH_COMP_INCLUDE=<flint>/include:<gmp>/include FPBENCH_COMP_LINK=<flint>/lib/libflint.a:<libmpfr.a>:<gmp>/lib/libgmp.a
  tools/build.py ndjson --out DIR`（库 a4de5d08ac8f2fa5；GMP 6.3.0 zen3、FLINT 3.7-dev、MPFR 4.2.2），用完即删。

# 第 2–4 步：inv、rsqrt、fdiv、fsqrt 到任意尺寸（2026-10-26）

证明：`docs/proofs/fp-large.md` §2–§5。代码：`src/plan/fp.cpp`（`inv_run`、`rsqrt_run`、`div_run`、`sqrt_run`），入口
`src/api/fp.hpp`（带 exec 的 `sbn4::fp::inv`、`rsqrt`、`div`、`sqrt`），调优 `tune fp BASE OUT ops=...`。

## 1. 做了什么

- **inv（v4-1026d，表在 v4-1026e）：** Newton 阶梯。一级 n → n'（n' ≤ 2n − 2）：残差 1 − b x 是 [b_K, 0] × X 的中间积窗口
  （短除数时 X b 的精确积），修正 x e 用 fmul 在 w + 2 处路由的高半积（S 级内核、整个积或中间积）。每级误差 < 3 + 23/B
  单位，最顶一级直接写 z（不要保护 limb）。种子是 S 级内核，阶梯往下走到路由给 S 级内核的尺寸。
- **rsqrt（v4-1026e）：** 同样的阶梯（n' ≤ 2n − 3）：Y² 精确，残差 1 − x Y² 是 [Y², 0]（3n）× x 的窗口（2n）的中间积，
  修正 y e / 2。每级误差 < 2 + 4.6/B。
- **fdiv、fsqrt（v4-1026f）：** 一级 Karp-Markstein：倒数（inv 的路由）在 ⌈(k+3)/2⌉、平方根倒数（rsqrt 的路由）在
  ⌈(k+5)/2⌉；q₀ = a y（s₀ = x y）的高半积，残差 a − b q₀ 的中间积窗口（x − s₀² 用精确的平方），修正，一个保护 limb；
  误差 < 1 + 6.1/B。
- **路由（主人：200 limb 以上按实测分派）：** 调优在 k 201..512、512、513 上量 S 级内核和阶梯 / KM（阶梯的种子跟着新表变
  时量第二遍）。默认表 `tuning-2026-10-26d`：四个运算的 S 级内核都到 512（fdiv 在 480–512 两者差 1.5–4 %，区间跟着噪声
  翻：S 到 478、KM 479–499、S 500–512）。
- **门禁：** `fp_inv_large_gate`、`fp_rsqrt_large_gate`、`fp_div_large_gate`、`fp_sqrt_large_gate`（每个方法强制在恰好等于报价
  的帧里、报价的阶梯、一次调用、比报价小的帧、精确判定误差、栈）：最坏 1.74 / 2.00 / 1.11 / 1.00 单位，各 0.3–0.9 s；
  28 个门禁全过，fp 的门禁在 checked / asan / tsan 下也过。变异：残差的位置、奇偶、减半、窗口偏移都被抓住；两处截顶
  （只在结果离 B^e_top 不到 3/B 个单位时才需要）门禁走不到，是证明要的行。
- **计时程序：** fpbench 的 inv / rsqrt / fdiv / fsqrt 行到 2²²（同一个 harness v4-fpbench-2）。
- **中间积的路由（10880253，整数层）：** rsqrt 残差的 (3n, 2n) 形状比 Newton 形状的短边长，键处的 PQ16 环放不下时原来退到
  整个积（约 3 M(n)，rsqrt 在 2543、5087、10173 处 +44 % 的台阶）；现在取后面 8 个区间里第一个能跑它的（更大的环或
  NTT48），1.7–2.2 M(n)。Newton 形状不受影响。rsqrt 因此在 513–65536 快 10–15 %，fsqrt 2–8 %（v4-1026h）。
- **调优的样本：** 默认 20 µs × 5 轮让 fdiv 在 479..499 按 1.6 % 的差翻到 KM（fpbench 里比 S 级内核慢 2.1 %）；改成
  200 µs × 9 轮（`tuning-2026-10-26e`），四个运算都是 S 级内核到 512，fdiv 重测成 v4-1026g。

## 2. 结果（W1 hot，v4-fpbench-2；版本：inv v4-1026e，fdiv v4-1026g，rsqrt / fsqrt v4-1026h）

**÷ M(k)**（M(k) = bh 的 mul(k, k) fresh 参考版 v4-1024u，两个计时程序；512 处是 S 级内核）：

| k | 512 | 1K | 4K | 16K | 64K | 256K | 1M | 4M |
|---|---|---|---|---|---|---|---|---|
| inv | 1.27 | 1.62 | 1.80 | 1.78 | 1.54 | 1.69 | 1.77 | 1.84 |
| fdiv | 1.72 | 2.17 | 2.35 | 2.29 | 1.98 | 2.22 | 2.27 | 2.32 |
| rsqrt | 1.79 | 2.71 | 3.06 | 2.95 | 2.60 | 2.84 | 2.94 | 2.90 |
| fsqrt | 1.28 | 2.47 | 2.75 | 2.65 | 2.33 | 2.60 | 2.70 | 2.68 |

参照（计划 §2）：朴素 Newton 2 M、y-cruncher 复用变换后倒数 1.67 M、除法 2.17 M、平方根倒数 1.33 M；Harvey 倒数 1.44 M、
平方根 4/3 M。inv、fdiv 已在 y-cruncher 的复用值附近（还没有复用）；rsqrt、fsqrt 差得最多：一级要 Y² 加 (3n, 2n) 的中间积
加修正，约 3.4 M(n)，没有变换复用。

**对手**（每个 x 最快的对手 ÷ v4，> 1 是 v4 快；对手到 2¹⁸）：

| 方法 | 1..4 | 5..16 | 17..64 | 65..512 | 513..4096 | 4097..65536 | 65537..2¹⁸ |
|---|---|---|---|---|---|---|---|
| inv | 2.76 | 2.21 | 3.18 | 6.00 | 4.06 | 3.28 | 2.85 |
| fdiv | 1.57 | 1.47 | 2.04 | 4.62 | 3.98 | 3.34 | 2.83 |
| rsqrt | 8.81 | 4.02 | 4.57 | 5.47 | 3.06 | 2.49 | 2.22 |
| fsqrt | 3.34 | 2.08 | 1.70 | 2.86 | 3.16 | 2.74 | 2.36 |

**team**（W16 ÷ W1 的倒数，加速比）：4K 1.3–1.5，64K 3.3–3.6，1M 5.0–5.8，4M 6.5–6.8（fmul 8.7）。rsqrt 在 4K 和 256K 处 W16
比 W8 慢（1.31 对 1.46、3.68 对 4.61）：积的宽度规则；串行的部分（种子、下面几级、线性的拷贝）限制中等尺寸。

**平滑：** 和 ★ 比，512 以下（S 级内核）四个方法都在 ±0.5 %（hot）。S 级内核 → 大 k 方法的切换：inv、fdiv 在 512/513 没有
台阶（fdiv 7.63 → 7.61 µs）；rsqrt 512 → 535 +31 %，fsqrt +52 %（S 级的根太快：rsqrt 的阶梯在 201..512 是 S 级内核的
1.2–1.7 倍，fsqrt 的 KM 是块根的 1.5 倍）。阶梯里面：rsqrt（和用它的 fsqrt）在 9742→10173、19484→20347、38968→40693 还有
+17–20 %（更大的环 2.2 M(n) 对折回的 1.8 M(n)）；inv、fdiv 最大的台阶是积自己的（+11 %）。

**门禁里的最坏误差：** inv 1.74、rsqrt 2.00、fdiv 1.11、fsqrt 1.00 单位（契约 4）。

页面：<http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22inv%3Alibsbn%3Av4-1026e%22%7D%2C%7B%22k%22%3A%22rsqrt%3Alibsbn%3Av4-1026h%22%7D%2C%7B%22k%22%3A%22fdiv%3Alibsbn%3Av4-1026g%22%7D%2C%7B%22k%22%3A%22fsqrt%3Alibsbn%3Av4-1026h%22%7D%2C%7B%22k%22%3A%22fmul%3Alibsbn%3Av4-1026c%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%7D>（四个方法和 fmul）。

## 3. 下一步

- 第 5 步：谱（变换）接口（`docs/design/spectrum.md`），阶梯改用谱：inv 的 X 的变换给残差和修正共用；rsqrt 的 Y 用三次
  （平方、残差、修正）、x 的窗口变换一次；KM 的 y 用两次。目标是 rsqrt / fsqrt 的 3.4 M(n) 一级降到约 2.5，inv 2.05 → 1.7。
- 待主人：fsqrt 的块根要不要延伸到 512 以上（进帧，M 级；计划 §4.4），能去掉 512/513 的 +52 % 台阶。
- 收据：调优 tune-fp-inv-1026d d61a66e4、tune-fp-ladders-1026e e5dc8fae、tune-fp-km-1026f 51c9817c、tune-fp-ladders-long
  fb3d2b57、tune-fp-km-long ce2ca2dd；v4-1026d inv：14fe8dcc、9bf1e839、6f20a8d6、05636d38、a92d15ac、e6888d45、d9efc66d；
  v4-1026e：485b5b3a、3b16e552、9fc06158、d4a7cc28、771eda99、1b255548、766ef19c；v4-1026f：b5a56637、c5836f1c、b0ba59d8、
  64656df4、93f04898、521efec6、480cfa9d（4c8b8b3a invalid：W16 起点时别的进程占了一个计时 CPU）；v4-1026g fdiv：d1fe8d2d、
  2bd19fe4、caa6aa0b、8be7e069、3f6ef5e4、2fe3cdac；v4-1026h：939cf656、f327eb60、65718579、32322c0c、1e71cb84、90cdfd87
  （W16 起点标记 napi 10 %，和标了 invalid 的 42e83db1、313af15e 逐点几何平均差 0.4 %）。脚本 `run_step2.sh`、`run_step3.sh`、
  `run_step4.sh`。
