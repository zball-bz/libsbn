# fp 内核的移植（v3-u52 → v4）

（2026-11-03 起 v4 的 fp 文件按 `docs/design/layout.md` 4.2 换了位置和名字，对照在 `tools/layout_map.json`；本文记的是移植时的名字。）

主人（2026-10-25）："please go with v3-u52's fp kernels; I think the interface should match as we designed v4 fp interface
upon v3-u52"。顺序（主人 2026-10-25）：mulmid（已合并）→ fp → 建在 fp 上的整数 div、sqrt。

## 1. 接口：和契约 04 一致

04 的 fp 条款就是照 v3-u52 的内核写的，数值语义不用改：

- 表示：x = (d, e, ns)，值 (−1)^s · Σ d[i]·2^(64(e−n+i))，ns 的第 63 位是符号，低位是 n，n = 0 是零，最高 limb 非零，e 以
  limb 为单位。v3 的 `fx {d, e, ns}`、`fxr {e, ns}` 原样搬（`sbn4::fp`）。
- 误差：输入精确、规范、非零时 |结果 − 精确值| < 2^leps，结果在 limb 格点上，没有舍入方式。
- need（输出容量）：v3 的 `addsub_need`、`mul_shape` / `mul_need`、`div_need`、`inv_need`、`sqrt_need`、`rsqrt_need`
  都是 O(1)、内联，原样搬。
- 精确条件（04：加、减、乘、平方各一个 O(1) 判断）：v3 的公式在注释里（mul："M ≤ k 时精确"；add/sub：L1 不截断时
  精确），要写成数据（§3）。
- 范围：|e| ≤ 2⁵⁵、n ≤ 2⁵⁵、|leps| ≤ 2⁶¹，内核不查，ball 层保证。

## 2. v3-u52 的内核（`src/fp`，约 24.8K 行，大部分是生成的汇编）

| 运算 | 按 k 的路线 | 源文件 | 生成器（`tools/`） | 栈峰值（研究门禁量的） |
|---|---|---|---|---|
| add / sub | 标量 / AVX-512 在内部分开 | `x86_64/addsub.S`（手写）；`addsub.cpp`（可移植） | — | 小 |
| mul / sqr | `mul_shape` 的两种形状；标量行 / u52 在内部分开；窗口 ≤ 234 limb | `x86_64/mul.S`、`mul_glue.cpp`；`mul.cpp`（可移植）；M 入口 `mul_m` / `sqr_m`（调用者的 Frame） | `generate_fp_mul.py` | u52::scratch_bytes(234, 234) + 64 |
| inv | k ≤ 17 limb 上的 Newton；k 18..512 IFMA Newton 层（`inv_qv.cpp` + 引擎）；k ≤ 3 用 div 的倒数 | `x86_64/inv.S`、`inv_qv.cpp`、`inv_engine.S`、`inv_sched.hpp`、`qv_kit.S`（和 rsqrt 共用的层） | `generate_fp_inv.py`、`generate_fp_inv_engine.py`、`generate_fp_qv_kit.py`、`fp_inv/`（ksched、Karatsuba 策略） | 1,152 B（k ≤ 17），40,120 B（≥ 18） |
| rsqrt | k ≤ 6 和种子；k 7..10；k 11..512 IFMA Newton 层 | `x86_64/rsqrt.S`、`rsqrt_rsp.S`、`rsqrt_qv.S`、`rsqrt_engine.S` | `generate_fp_rsqrt_rsp.py`、`generate_fp_rsqrt_engine.py`、`fp_rsqrt/`（kl 计划） | 2,088 / 22,560 / 67,688 B |
| div | 标量除法到 k 21；k 22..512 倒数上的 Karp-Markstein | `x86_64/div.S`、`div_km.cpp`（`div_qv.cpp` 里的 IFMA 短除法 1a431a5 已删） | `generate_fp_div.py` | 86.5 KB（km） |
| sqrt | k ≤ 54 学校法；55..230 IFMA 块根（`div_qv.cpp`）；其余 rsqrt 上的 Karp-Markstein（v4 2026-10-26 改路线：≤ 54 学校法，55..62 Karp-Markstein，63..512 块根，§5） | `x86_64/sqrt.S`、`div_qv.cpp`、`sqrt_km.cpp` | `generate_fp_sqrt.py` | 1,160 / 14,064 / 63,112 / 109,208 B |

- 依赖 v3 核心：u52 的高半乘积 `sbn3i_mulhigh_u52`（mul.S 直接调用）和 u52 乘积（`backend/u52/kernels.hpp`），u52 的除法
  核心与估计（`division_core.hpp`、`division_estimate.hpp`，div_qv.cpp 的块根），标量字操作（`core/x86_64/word.hpp`），
  Frame（`runtime/scratch.hpp`）。v4 的核心有 mul_u52、mullo_u52、mulmid_u52、frame、word.hpp，没有 u52 高半乘积和 u52
  除法核心。
- 测试：仓库里只有 `tests/native/fp_div_test.cpp`、`fp_inv_rsqrt_test.cpp`；主要的门禁（fgate.py、gate5.py、d6bench check）
  和计时（d6bench、bh 的 fmul / fsqr / fdiv / fsqrt / fadd / fsub、inv / rsqrt 研究行）在研究副本里。
- 推导：生成器的 docstring 和源文件头里；rsqrt 的推导部分在研究记录里（`experiments/results/fpk_2026-10-12/rsqrt_s4x/joint`）。

## 3. 和契约 03 不一致、移植时要补的

1. **S 级覆盖到 k ≤ 512（03：fp 内核是 S 级，k ≤ 512 是主人定的范围）。** mul / sqr 的 S 入口只到 234 limb 的窗口，
   k > 234 时不检查、跳进错误的表（03 点名的漏洞）；更长的窗口走需要 Frame 的 M 入口。v4：S 入口到 512，高半乘积
   和全乘积用 v4 的 u52 栈上内核（scratch ≤ 5D + 64 已证明），栈上界按尺寸写进规格；门禁专门测 k 235..512。
2. **界作为数据：** 每个入口的范围、need、栈上界（尺寸的函数）、误差界（2^leps、格点）、精确条件、正确性等级写进
   `spec/entries.json`，生成 constexpr，门禁读同一份。v3 的栈峰值只在注释里。
3. **合法输入上没有 ud2：** v3 超出前提就停在 ud2。v4：入口范围之外不可达（接口只开放到 512），checked 构建断言前提。
4. **一种函数一份实现：** fp 的 inv、rsqrt、div、sqrt 就是 Newton 家族的 S 级；v3 里给整数用的其他倒数、rsqrt 不搬。
   高半乘积只有一份主体：移植 u52 高半乘积进 v4 核心，fp mul 和以后整数的用户都调它。
5. **生成器和全部输入进仓库，构建前 `--check`；** 只留生产选项（研究选项留在研究副本）。v3-u52 的 `tools/fp_*` 和
   `inv_sched.hpp` 已经在库仓库里，要确认每个生成器能从仓库内的输入重现产物。
6. **正确性等级：** 每个入口指向仓库里的证明（`docs/proofs/fp-*.md`，从生成器 docstring 和研究记录整理），或者声明为
   "最坏情况经验正确"并把最坏输入集放进仓库。
7. **门禁在库仓库里、≤ 5 s：** 用 v4 的精确整数乘法做参照，在 1/16 倍频程的 k 格点上查 |误差| < 2^leps、精确条件、
   栈上界、输出不越界（canary、保护页）、输入不变、确定性。研究副本里更长的扫描留作扩展层。

## 4. 步骤

1. add / sub（addsub.S、可移植版本作参照）、规格、门禁。
2. u52 高半乘积进核心；mul / sqr 到 k ≤ 512（mul.S 的生成器扩到 512，或在 234 以上调核心的栈上内核）。
3. inv、rsqrt（IFMA 引擎、qv_kit），div（div.S + Karp-Markstein），sqrt（学校法、块根、Karp-Markstein）；u52 除法核心
   跟着 div_qv 的块根移植。
4. 证明文件、`spec/entries.json`、生成器 `--check`。
5. bh：v4 的 fp 计时程序（NDJSON，方法名和研究副本的 fmul / fsqr / fdiv / fsqrt / fadd / fsub / inv / rsqrt 一样），和 v3-u52
   的曲线同一次 ABBA 比较（同样的机器码应当同样快；不同的地方要解释）。

每一步都先门禁、再计时，再提交。

## 5. 进度（2026-10-25）

- 步骤 1、2、3、5 完成：add / sub、u52 高半乘积、mul / sqr（到 512）、div、inv、rsqrt、sqrt 都在 S 级 k ≤ 512，入口、证明、门禁齐了；
  和 v3-u52 HEAD（1a431a5）的一次性差分：同样的输入同样的位（mul / sqr 在 v3 的 234 以内比）。
- 移植时改的（结果不变）：sqrt 的块根文件改名 `sqrt_qv.cpp`，它的 u52 块原语从 v3 的除法核心逐字搬进 `sqrt_qv_blocks.hpp`、
  `recip_u1024.s`（只给块根用，不进核心）；`sqrt_km.cpp` 全走 S 入口（没有 Frame），s0² 在 k = n0 + 1 上算（v3 的 k 到 516，
  超出 S 级）；学校法冷修正的 `T` 从 512 缩到 64 个 limb（v3 的 4 KB 不在任何声明里）。
- 栈声明按冷路径走到时的测量定（强制的引擎、全 1 的输入）；v3 的注释峰值（研究门禁）有两处偏小：rsqrt k 11..90 的冷精确遍、
  sqrt 的冷修正。
- 门禁按 IFMA 的计划 (n, u) 覆盖（链只由它决定）；Karp-Markstein 的罕见路径有强制构建的门禁 `fp_sqrt_forced_gate`。
- 没做完的：
  - 证明里的缺口（各证明的"缺口"一节）：sqrt 学校法（k 3..54）的界是这次新写的、需要复核；recip_u1024 的证书不覆盖
    最高 limb 恰为 2⁶³ 的输入；rsqrt k ≤ 2 的双精度初值界没有机械核对；rsqrt 的 Karatsuba 节点通道上界没有成文。
  - 契约前提：sqrt / rsqrt 依赖调用者的 MXCSR 是默认值（`kernel.hpp` 写了，契约 04 没写）。
  - 生成器的研究选项（引擎生成器 38 / 54 个命令行选项，PROD 选出生产的那一组）没有删；`--check` 只钉住生产输出。
    `rsqrt_engine.S` 的文件头还描述着 `--nv-keep` 删掉的路径。
- 步骤 5：`bench/ndjson/fpbench.cpp`（d6bench 的量法，v4 和 v3-u52 在同一进程，24 个布局），`bench/runs/2026-10-25_fp-port`：
  每个方法每段 ±1 % 以内；fsqrt k 463..512 v4 快 6 %（v3 那里走 M 入口）。
- 2026-10-26 fsqrt 改路线（v4-1026b，`bench/runs/2026-10-25_fp-port` §6、§7）：学校法 ≤ 54，Karp-Markstein 55..62，块根
  63..512（原来 55..230 块根、231..512 KM）。对旧路线同一进程逐对：55..62 0.83 / 0.95，231..462 0.75 / 0.76，463..512 0.68 /
  0.69（hot / cold），其余不变；最大的栈声明 72,960 → 26,880 B。从这一版起 v4 的 fsqrt 和 v3-u52 走的方法不同（都在契约里）。
