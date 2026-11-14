# 2026-11-11 expm1 的计划在 384..512 limb 接住 S 核接不住的参数（重构 R1b）

- **库：** 旧 = e5addd86（`refactor` 上的 R1），归档 011b414a33300a2b（`git archive e5addd86` 解到 build/scratch、`tools/build.py lib`）；
  新 = R1b 的代码，归档 5803a64d3b5236ff（探针、A/B 都用它；提交的树之后只改了门、文档和本目录，见 §10）。二进制不保留（探针、
  A/B 的驱动跑完即删）。
- **计时：** 两把基准锁内、CPU 3 锁频 4.55 GHz（`bench/ab/ab.py pinned`），之前 `quiet.py 3,19`（CPU 3 和它的 SMT 兄弟 5 个 1 秒
  窗口低于 5 %）。
- **改了什么：**
  - `core/fp/kernel.hpp`：`expm1_s_tier(x, leps)`（expm1_need ≤ 512，并且 exp_need ≤ 512 或 tiny）和 `expm1_s_every(k)`（k ≤ 383：
    这个形状的每个参数都在 S 层）；包装 `core::fp::expm1` 的前置条件改用 `expm1_s_tier`。
  - `core/fp/exp.cpp`：入口 `sbn4_fp_exp`、`sbn4_fp_expm1` 自己查 S 层（`SBN4_REQUIRE`，只在 checked 构建里求值）。
  - `plan/fexp.cpp`：`fp_exp_query`（expm1 只在 `expm1_s_every` 内给 S 核方法，384..512 报 dioph）、`fp_exp_execute`（expm1 计划
    k ≤ 512 时先按参数判 `expm1_s_tier`）、`fp_exp_fresh`（判据换成 `expm1_s_tier`）。
  - 门：`fp_exp_large_gate` 的 `gap`，`tests/support/exp_checks.hpp` 的 `planned`、`fresh` 不再跳过这些 k，`fp_hyp_gate` 的
    `gap_pieces`，`ball_elem_gate` 的 `gap_cases_run`。
  - 证明：fp-exp.md §1、§14（"512 以内的计划"）、§15、§16，fp-hyp.md §8。`docs/audit/abort-points.md` 重新生成（多两个前置条件）。

## 1. 缺陷和修法（A）

- **缺陷**（R1 的 README §5 报的，主管在 e5568abc、e5addd86 上确认）：`fp_exp_query` 只按 k 选方法，expm1_need ≤ 512 的计划都是
  S 核、帧 0；`fp_exp_execute` 的 S 核方法直接调 `sbn4_fp_expm1`。不 tiny 的 |x| < 1 在 expm1 的网格上 exp 要 ke = exp_top − L2 个
  limb，最多 ⌊4k/3⌋ + 2（fp-exp.md §14），超过 512 时 S 核越过它的前提：exp_frac 的 W 超过 520 limb 的表、alloca 跟着 W 涨。
  `fp_exp_fresh` 自己判了 ke ≤ 512，不满足的去查询，查询又给了 S 核。所以一次调用和计划都死：`expm1_plan.cpp`（R1 目录）在两棵
  旧树上 `fp::expm1` x ≈ 0.9·B^−120、k = 450 和 `fp::sinh` x ≈ 0.9·B^−134、k = 400 都 SIGSEGV。
- **修在哪里，为什么两处都要**（契约 05：计划由形状 k 定，执行收这个形状的任何参数、从不失败，帧的报价是确切上界）：
  - **查询（方法和报价）：** 只改执行不够。S 核方法的帧是 0，接不住的参数没有地方跑计划层；所以 k 的计划必须按这个形状最宽的
    参数报价。k ≤ 383（⌊4k/3⌋ + 2 ≤ 512，`expm1_s_every`）时每个参数都在 S 层，计划仍是 S 核、帧 0；384..512 报 dioph（和 513
    以上同一条路、同一份几何：kmax = ⌊4k/3⌋ + 3 ≤ 685）。
  - **执行：** 只改查询也不够：S 层的参数会改走计划层（慢，结果也不同）。所以 expm1 计划 k ≤ 512 时执行先判参数
    （`expm1_s_tier`），在 S 层的走 S 核：快路径不变，结果逐位相同；其余走计划层，ke 在 513..⌊4k/3⌋ + 2 < kmax 之间，形状都在
    报价之内（§15 的论证不变）。
  - **一次调用：** 同一判据。在 S 层的直接走 S 核（多出的只有 ke > 512 的 tiny 参数：以前它们先查询、计划的 S 核方法再调 S 核，
    结果相同，现在省掉查询）；其余查询再执行。
  - 和三角族 2026-11-07 的修法同一个模式（`trig_s_every` / `*_s_tier`，fp-trig.md "S 层按宽度"）。
- **界是紧的：** k = 384、x > 0、x.e = −128、顶 limb 在 [2^62, 2^63)：z = 64·128 + 1，4z < −64 L2 + 8 = 64·512 + 8，不 tiny，
  ke = 1 + 128 + 384 = 513。k = 383 时最宽的 ke 是 511。x < 0 时 ke = −x.e + k，从 k = 385 起超过 512。门在这些点上核对（§2）。
- **报价变了的计划**（§3.2）：只有 expm1 的 k = 384..512 和 sinh、tanh 的 k = 380..508（双曲的报价取 k + 1 .. k + 4 上各块的
  最大值，fp-hyp.md §8）。查过把 fp_exp 的报价算进去的别的调用者：pow / root（fpow.cpp）、gamma（special/gamma.cpp）、p(n)
  （partitions/pn.cpp）只查 exp（m1 = false），不变；ball 层的 expm1、sinh、tanh 走一次调用，没有自己的报价（它们的门用例见 §2）。

## 2. 门（C）和变异

- `fp_exp_large_gate` 的 `gap`：k = 383、384、385、450、512（ASan、TSan 只 383、384、512）。查询的方法和帧（383：S 核、帧 0；384 起
  dioph、帧 > 0；同 k 的 exp 计划仍是 S 核）。每个 k 的参数：x > 0（顶 limb 在 [2^62, 2^63)）在不 tiny 的最深指数、ke = 513 和 512 的指数；x < 0
  （顶位为 1）在它最深的指数；各自再深一个 limb（tiny）；x 在 [1, 2^40)。不在 S 层的走 `exp_checks.hpp` 的 `planned`（恰好
  报价大小、末端是 PROT_NONE 页的帧；限额 = 报价给同一个计划，少一个字节 insufficient 且 needed = 报价）和 `fresh`（一次调用不分配；
  半个报价 insufficient、z 不动；短帧的报价能跑），都对 `exp_ref.hpp` 的参照；在 S 层的要求计划的执行、一次调用和
  `core::fp::expm1` 逐位相同，再对参照。native、checked：10 个在 S 层之外、21 个在内，0.02 s；ASan 4 和 13。`planned`、`fresh` 以前
  对 k ≤ 512 直接返回，所以没有门走到这段。第一版用 8 个 k（再加 400、500、511），0.13 s，整个门 native 4.67 s、checked 4.72 s、
  ASan 4.87 s，离 5 s 太近，减到现在这样：4.57、4.62、4.72 s（门本来就在 4.5–4.7 s）。
- `fp_hyp_gate` 的 `gap_pieces`：sinh、tanh，k = 384、450、508（ASan / checked 跳过 450），两种符号，x 在 expm1 块（sinh：s 在网格
  L2 − 2 上；tanh：2s 到 N = k + 3 个 limb）不 tiny 的最深指数，块在 S 层之外；一次调用和计划（恰好报价的帧，少一个字节
  insufficient）都对参照。12 个用例（ASan、checked 8 个），0.02 s。
- `ball_elem_gate` 的 `gap_cases_run`：expm1、sinh、tanh，p = 64·450 位，中点在 B^−64、B^−100、B^−140 之下（exp 在 expm1 网格上
  > 512 limb，不 tiny），9 个用例（native、checked；ASan、TSan 和 p 13000 一样跳过）。
- **变异**（把 `plan/fexp.cpp` 换回 e5addd86 的，门和 kernel.hpp 不动；之后换回，sha256 核对，归档重建回 5803a64d）：
  - native：`fp_exp_large_gate` 失败（第一版 8 个 k：方法核对 13 处，然后执行越过 S 层后 10 s 超时；减到 5 个 k 以后再做一次：
    13 处，然后 SIGSEGV），`fp_hyp_gate`、`ball_elem_gate` SIGSEGV（exit −11）；`fp_exp_gate` 照常通过。
  - checked：三个门都停在 `precondition violated: fp expm1: expm1_need <= exp_max_limbs, and exp_need <= exp_max_limbs or tiny
    (the S tier) (src/core/fp/exp.cpp:534)`（D 的入口检查）。
  - 复现（R1 的 `expm1_plan.cpp`）链新库：五行都是 ok（`repro_new.txt`；旧库上第 1、4 行 SIGSEGV，见 R1 的 README §5）。

## 3. 逐位相同、报价（`ident.cpp`、`quotes.cpp`、`probe.sh`、`cmp.py`）

### 3.1 结果

- 网格：api 路线（`sbn4::fp::f`，region 的 exec）24 个函数：exp、expm1、sinh、cosh、tanh、asinh、acosh、atanh、log、log1p、sin、
  cos、tan、atan、asin、acos、atan2、cbrt、root（n = 5）、pow（y = 2.5、−1.25）、inv、div、sqrt、rsqrt；plan 路线（查询，再在恰好报价
  的帧里执行）exp、expm1 和六个双曲函数；S 路线 `core::fp::exp` / `expm1`（在 S 层内）。k = 1..16、1/16 倍频程到 512、376..392 每个、
  400..504 每 8、505..512 每个（115 个）；x.e = 1、0、−1、−2、−k/8、−k/4、−k/3 − 2..−k/3 + 2、−(511 − k)..−(513 − k)、−k/2、−k、
  −2k − 3，顶 limb 有无最高位，两种符号，1 和 k + 1 个 limb；leps 在格式的 |leps| ≤ 2^61 之内（第一版没有这一条：expm1 在 x.e = 1、
  |x| ≥ 2^62 时 64·(top − k) 溢出，算成了缺口，已改）。
- **缺口**的判定只用 format.hpp（两棵树都有）：expm1 的 k ≤ 512 且不在 `expm1_s_tier` 里，sinh、tanh 的 expm1 块同样（复刻
  fhyp.cpp 的块参数）。旧库在缺口上用 fork 出的子进程跑（不可 dump、5 s 的 alarm），记下结果；新库对门的参照
  （expm1：`exp_ref.hpp`，sinh、tanh：`hyp_checks.hpp` 的 `value_ok`）。
- 结果（`ident_summary.md`，两份输出的 sha256 在 `outputs.sha256`）：**480 630 个点，缺口外 469 234 个，0 个不同；缺口内 11 396 个，
  新库全部在参照的界内。** 缺口的 k：expm1 384..512，sinh 382..510，tanh 382..509（k ≤ 383 的 expm1 没有一个点在缺口里：
  `expm1_s_every` 的界）。旧库在缺口内：SIGSEGV 6 130，SIGFPE 369，5 s 内不返回 64，返回了（越过 S 层前提跑出一个值，没有核对）
  4 833。

### 3.2 报价

- `quotes.cpp`：每个 fp 计划族（exp、expm1、log、log1p、七个三角、六个双曲、inv、div、sqrt、rsqrt、cbrt、mul、root、pow）的查询，
  k = 1..1200 每个、再每次 +k/64 到 20000，团队宽度 1、2、4、8、16，无限额一次（码、frame_bytes、整个计划值的 FNV）、1 字节限额一次
  （码、needed）：172 875 个查询。
- **变了的只有三族**（`quotes_summary.md`）：
  - expm1（exp 1）：k = 384..512，五个宽度（645 个查询）：帧 0 → dioph 的报价，例如 k = 384：385 285 B（w 1）、624 802（w 2）、
    974 103（w 4）、1 548 586（w 8）；k = 512 w 16：2 690 098 B；1 字节限额从 ok 变成 insufficient（needed 385 285 .. 503 261）。
  - sinh（hyp 0）、tanh（hyp 2）：k = 380..508，五个宽度（各 645 个）：例如 k = 380 w 1 22 337 → 407 622 B，k = 508 w 16
    29 505 → 2 719 603 B。
- 其余 22 族逐字节相同（族的哈希旧新相同）。

## 4. 计时 A/B（`ab_expm1.cpp`、`ab_expm1.py`）

方法同 `bench/runs/2026-11-11_tiny`（bench/ab 的配对随机布局）：每轮一个种子，`tools/layout.py` 给两个归档和驱动的全部函数排序，
新旧各链一个驱动；5 轮，A B、B A 交替；每个用例约 1 ms 一次，7 次的中位数；一行的比取 5 轮的中位数；偏离 ≥ 3 % 且 |t| ≥ 2.78 才
标，并要第二次运行同向复现。驱动：`fp::expm1`（api）、预先查询好的 expm1 计划的执行（`expm1_plan`）、`fp::sinh`（api），k = 64、
200（对照）、384、448、512，x 有 k + 1 个 limb、正：half（[1/2, 1)），tiny（第一个 tiny 的指数），in512（exp 在 expm1 网格上恰好 512
limb：S 核最宽的不 tiny 参数；sinh 按它的 expm1 块），widest（最深的不 tiny 指数，只在它不是缺口时两边都跑）；out513 和缺口里
的 widest 旧库会死，只在新库的进程里、在所有共同用例之后单独计时。

```
flock … taskset -c 2-5 python3 -B bench/runs/2026-11-11_expm1_plan/ab_expm1.py link build/ab/r1b_expm1 OLD.a NEW.a --rounds 5
python3 -B bench/runs/2026-10-31_gcd/quiet.py 3,19
python3 -B bench/ab/ab.py pinned --cpu 3 -- python3 -B bench/runs/2026-11-11_expm1_plan/ab_expm1.py time build/ab/r1b_expm1 --reps 7
python3 -B bench/runs/2026-11-11_expm1_plan/ab_expm1.py report build/ab/r1b_expm1
```

两次（`ab/1_run1`、`ab/2_run2`，各自的种子在 arms.json）：

| 函数 | k | 参数 | 旧 ns | 新 ns | 新/旧 第 1 次（t） | 第 2 次（t） |
|---|---|---|---|---|---|---|
| expm1 | 64 | half | 3527.2 | 3529.5 | 0.999 (−0.68) | 0.998 (−1.49) |
| expm1 | 64 | tiny | 233.1 | 233.9 | 0.998 (+0.45) | 1.006 (−0.88) |
| expm1 | 64 | widest | 3778.3 | 3762.6 | 0.991 (−1.41) | 1.000 (−1.09) |
| expm1 | 200 | half | 16332.9 | 16359.0 | 1.002 (−0.02) | 0.999 (+0.30) |
| expm1 | 200 | tiny | 784.9 | 781.6 | 0.995 (−0.05) | 1.017 (+1.20) |
| expm1 | 200 | widest | 19233.4 | 19248.8 | 1.000 (−1.22) | 1.000 (+1.16) |
| expm1 | 384 | half | 53652.7 | 53852.2 | 1.003 (+2.39) | 1.001 (+0.49) |
| expm1 | 384 | tiny | 1910.8 | 1915.1 | 1.000 (+0.77) | 0.996 (−0.90) |
| expm1 | 384 | in512 | 72814.5 | 72676.9 | 1.000 (+0.00) | 1.000 (+0.72) |
| expm1 | 448 | half | 71979.1 | 71971.3 | 1.001 (+0.88) | 1.004 (+1.69) |
| expm1 | 448 | tiny | 2428.4 | 2424.6 | 0.997 (−0.44) | 1.001 (−0.70) |
| expm1 | 448 | in512 | 72163.9 | 72221.5 | 1.002 (+0.60) | 1.001 (+0.14) |
| expm1 | 512 | half | 93456.0 | 93498.1 | 1.001 (+0.69) | 1.003 (+1.95) |
| expm1 | 512 | tiny | 3048.9 | 3035.7 | 1.000 (+0.67) | 0.998 (−0.09) |
| expm1_plan | 64 | half | 3520.9 | 3553.9 | 1.003 (+0.38) | 1.000 (−0.39) |
| expm1_plan | 64 | tiny | 236.3 | 235.3 | 0.998 (−0.08) | 1.005 (−0.53) |
| expm1_plan | 64 | widest | 3783.4 | 3751.5 | 0.993 (−1.37) | 0.998 (−0.73) |
| expm1_plan | 200 | half | 16855.7 | 16870.6 | 1.001 (+0.60) | 1.000 (+0.81) |
| expm1_plan | 200 | tiny | 773.4 | 774.9 | 1.008 (+2.31) | 1.000 (+1.05) |
| expm1_plan | 200 | widest | 19227.6 | 19211.0 | 1.000 (−0.02) | 0.998 (−0.10) |
| expm1_plan | 384 | half | 52601.5 | 52695.7 | 1.002 (+0.74) | 1.003 (+2.08) |
| expm1_plan | 384 | tiny | 1900.2 | 1901.9 | 1.004 (+1.84) | 1.005 (+0.92) |
| expm1_plan | 384 | in512 | 72622.3 | 72729.2 | 1.002 (+6.00) | 1.000 (−0.16) |
| expm1_plan | 448 | half | 72214.1 | 72522.3 | 1.003 (+2.07) | 1.000 (+0.29) |
| expm1_plan | 448 | tiny | 2416.3 | 2423.2 | 0.997 (−0.07) | 1.002 (+0.62) |
| expm1_plan | 448 | in512 | 72088.5 | 72162.3 | 1.002 (+1.08) | 1.001 (+0.18) |
| expm1_plan | 512 | half | 91161.6 | 91482.5 | 1.004 (+3.71) | 1.003 (+0.65) |
| expm1_plan | 512 | tiny | 3027.8 | 3028.5 | 1.000 (+0.69) | 1.002 (+0.62) |
| sinh | 64 | half | 4608.9 | 4611.3 | 1.005 (+0.96) | 1.003 (−0.35) |
| sinh | 64 | tiny | 937.2 | 948.8 | 1.004 (+1.08) | 1.009 (+1.16) |
| sinh | 64 | widest | 4250.1 | 4263.4 | 1.000 (+1.21) | 0.998 (−0.68) |
| sinh | 200 | half | 20423.0 | 20477.7 | 1.003 (+1.39) | 1.002 (+0.43) |
| sinh | 200 | tiny | 2875.2 | 2872.6 | 0.998 (−0.48) | 1.006 (+1.36) |
| sinh | 200 | widest | 21750.2 | 21711.3 | 0.998 (−0.38) | 0.999 (−0.76) |
| sinh | 384 | half | 60300.0 | 60384.9 | 1.001 (+0.80) | 1.000 (+0.62) |
| sinh | 384 | tiny | 7150.2 | 7156.8 | 0.997 (−0.80) | 1.003 (+1.56) |
| sinh | 384 | in512 | 78012.6 | 78034.2 | 1.000 (+0.76) | 1.000 (−0.26) |
| sinh | 448 | half | 81662.4 | 81684.8 | 1.000 (+0.85) | 1.003 (+1.27) |
| sinh | 448 | tiny | 9275.4 | 9299.0 | 0.999 (−0.11) | 1.004 (+0.70) |
| sinh | 448 | in512 | 79043.3 | 79200.8 | 1.002 (+0.97) | 0.999 (−0.21) |
| sinh | 512 | half | 160981.5 | 162238.2 | 1.007 (+5.06) | 1.000 (+0.05) |
| sinh | 512 | tiny | 22929.0 | 22985.4 | 0.999 (+0.49) | 0.997 (−0.61) |
| sinh | 512 | widest | 55066.6 | 55412.7 | 1.004 (+1.47) | 1.002 (+0.23) |

（ns 是第 1 次 5 轮的中位数。）

| 函数（全部用例） | 第 1 次 | 第 2 次 |
|---|---|---|
| expm1 | 0.999 (t +0.09) | 1.001 (t −0.23) |
| expm1_plan | 1.001 (t +2.20) | 1.003 (t +0.21) |
| sinh | 1.001 (t +1.30) | 0.999 (t +0.61) |
| 全部 | 1.001 (t +1.67) | 0.999 (t +0.13) |

- 路线没变的地方（k = 64、200 全部，384..512 的 half、in512、tiny）：没有一行到 3 % 的线，两次都没有标记；最大的单行 1.017
  （expm1 k = 200 tiny，t +1.20，第 1 次 0.995）、1.008（expm1_plan k = 200 tiny，第 2 次 1.000），都在方法的分辨率以内。
  expm1_plan 在 384..512 的 S 层参数上多了参数判定（`expm1_s_tier`），量出来 0.0–0.4 %（in512 第 1 次 1.002、t +6.00，第 2 次
  1.000），在分辨率以内。k = 512 的 tiny（一次调用以前先查询再走 S 核，现在直接走）0.998–1.000。
- **缺口里（路线必须变，新库才有）**，新库的 ns（5 轮的中位数，括号里最小 .. 最大）：

| 函数 | k | 参数 | 第 1 次 | 第 2 次 |
|---|---|---|---|---|
| expm1 | 384 | out513 | 31262.7 (31003.4 .. 31721.9) | 31393.4 (31238.4 .. 31443.2) |
| expm1 | 448 | out513 | 36604.8 (35999.6 .. 37132.7) | 36112.6 (35931.4 .. 37188.5) |
| expm1 | 448 | widest | 38554.0 (37907.7 .. 39318.8) | 38078.8 (37963.0 .. 39275.6) |
| expm1 | 512 | widest | 46674.2 (46142.3 .. 47114.5) | 46288.5 (46122.9 .. 47091.4) |
| expm1_plan | 384 | out513 | 28978.8 (28670.9 .. 29159.4) | 28943.8 (28828.8 .. 29174.6) |
| expm1_plan | 448 | out513 | 33622.0 (33398.2 .. 33957.2) | 33239.0 (33027.6 .. 33818.6) |
| expm1_plan | 448 | widest | 35763.3 (35159.6 .. 36244.0) | 35286.7 (35126.8 .. 35848.5) |
| expm1_plan | 512 | widest | 43465.4 (43102.1 .. 43880.0) | 43333.4 (43182.6 .. 43805.4) |
| sinh | 384 | out513 | 36492.9 (36397.7 .. 36935.1) | 36572.3 (36410.7 .. 37100.0) |
| sinh | 384 | widest | 36483.3 (36367.4 .. 36866.6) | 36665.9 (36422.6 .. 37125.3) |
| sinh | 448 | out513 | 43910.7 (43274.3 .. 44526.7) | 43709.5 (43616.4 .. 44915.4) |
| sinh | 448 | widest | 45849.9 (45220.4 .. 46385.2) | 45500.0 (45435.9 .. 46721.9) |

  一次调用比预先查询好的计划多约 2.3 µs（每次的 dioph 查询）。**计划层比旁边的 S 核快**：k = 384 时 S 核在 in512（exp 512 limb）
  上 72.8 µs，计划层在 out513（exp 513 limb）上 31.3 µs；k = 448 的 half（S 核）72.0 µs 对 out513 36.6 µs。见 §8。

## 5. 扫描（B）：一次调用、计划的执行和 S 核前提的条件

按读代码（`plan/fexp.cpp`、`flog.cpp`、`ftrig.cpp`、`fhyp.cpp`、`fp.cpp`、`fpow.cpp`，`core/fp/kernel.hpp`）：

| 函数 | S 核的前提（kernel.hpp） | 一次调用走 S 核 | 计划选 S 核 | 执行 | 结论 |
|---|---|---|---|---|---|
| exp | exp_need ≤ 512 | need ≤ 512 | k ≤ 512 | 方法 | 一致（k 就是 exp_need） |
| expm1 | expm1_need ≤ 512 且（exp_need ≤ 512 或 tiny） | 旧：k ≤ 512 且 exp_need ≤ 512 | 旧：k ≤ 512 | 旧：只看方法 | **缺口，已修**（§1） |
| log、log1p | need ≤ 511 | k ≤ 511 | k ≤ 511 | 方法 | 一致：前提只是 need（fp-log.md §2.4：除法 ≤ 512；§6：接近 1 时不约化、不读表，W 可以超过表） |
| sin、atan、asin、atan2 | need ≤ 504 且（W ≤ 509 或 tiny） | `*_s_tier(x)` | `trig_s_every(k)`（≤ 407） | 方法，或 k ≤ 504 且 `*_s_tier(x)` | 一致（2026-11-07 修过同一类） |
| cos、acos | need ≤ 504（cos 还要 x.e ≤ 512） | `cos_s_tier`、`acos_s_tier` | k ≤ 504 | 方法 | k 上一致；x.e 见下 |
| tan | `tan_s_tier`（pole 附近 k + 2lz + 3 ≤ 510） | `tan_s_tier` | 从不按 k | k ≤ 504 且 `tan_s_tier` | 一致 |
| cbrt | cbrt_need ≤ 512 | k ≤ 512 | k ≤ 512 | 方法 | 一致 |
| inv、div、sqrt、rsqrt | need ≤ 512 | 路由给 S 核且 k ≤ 512 | 同 | 方法 | 一致 |
| mul、sqr | k ≤ 512 | 同 | 同 | 方法 | 一致 |
| sinh..atanh、pow、root | 没有自己的 S 核 | 各块经一次调用 | 报价取各块计划的最大值 | 块经一次调用 | 跟着 expm1 修好；sinh、tanh 的报价变了（§3.2） |

- 计划层运行里直接调的 S 核（估计值）：flog.cpp 331 行 log/log1p 在 D0 + WT 上（WT ≤ 24），ftrig.cpp atan2 在 D0 + 3、3、24 个
  limb 上：精度是固定的小常数，need 约 WT 个 limb，在 S 层之内（不是"执行信任 k"这一类）。
- 不是同一类、只报告：`fp_trig_execute` 声明的前置条件 "sin、cos、tan：x.e ≤ trig_max_exp" 只在一次调用里查（报 505），计划的执行
  （S 核方法）和 S 核入口在 checked 构建里都不查。

## 6. checked 构建的前置条件（D）

- **为什么 94 个门在 checked 下也过：** 两条都成立。`kernel.hpp` 的内联包装 `core::fp::expm1` 本来就要求 S 层（ke ≤ 512 或 tiny 且
  need ≤ 512），但计划层（`fp_exp_execute`、`fp_exp_fresh`）和 `fexp.hpp` 的内联调用直接调 extern "C" 的 `sbn4_fp_expm1`，不经包装，
  这条路上 checked 构建从来不查；另外没有门走到这个形状（`exp_checks.hpp` 的 `planned`、`fresh` 对 k ≤ 512 直接返回，`fp_exp_gate`
  只在 S 层之内直接调核）。
- **加的：** `sbn4_fp_exp`、`sbn4_fp_expm1` 入口的 `SBN4_REQUIRE`（`exp.cpp`）。release 里不求值（`common/check.hpp`），机器码不变
  （§10 的 same_code）。变异时 checked 下三个门都停在这里（§2）。
- **包装的前提收紧：** 以前 ke ≤ 512 一项就算。x ≤ −B 时 ke = 0，expm1_need 却可以任意大，减一的 alloca 有 expm1_need + 2 个 limb：
  `negbig.cpp`（x = −64 B，直接调 S 核，不可 dump 的子进程）：expm1_need 300 返回 B^k − 1 个单位，2 000 000 时 SIGSEGV；旧前提两个都收，
  新前提（`expm1_s_tier`）只收前一个。库里没有调用这样传（一次调用和计划都先判 k ≤ 512）；spec 的 fp_expm1 本来就写 k ≤ 512。
- **其他入口：** 计划层直接调 extern "C" 入口的还有 inv、rsqrt、div、sqrt（汇编入口，不能放 `SBN4_REQUIRE`）、cbrt、log、log1p、
  sin..atan2（C++ 入口，入口里都没有前置条件，只有包装里有）。按 §5 现在没有一条路传出层外的参数；要让 checked 构建在这些入口也
  拦住，可以同样在 C++ 入口里加一行（没做：不在本包）。

## 7. 可选问题：tiny_cubic 的缓冲间距（约 20 分钟）

- 假设：`xp::tiny_cubic` 的 6 个缓冲区相距 2k + 8 limb，k = 200 时 x²（b2）和 x²/2（b2h）相距 16 320 B ≡ −64 (mod 4096)，乘 1/2 时
  一边读一边写，4K 别名。
- 试法：变体把间距加 8 limb（k = 200 时各缓冲区两两相距 ≥ 256 B mod 4096，b2–b2h 256 B），其余同当前代码；R1 的 `tiny_ab.cpp`、
  `ab_tiny.py`（expm1、log1p、sin、atan，k = 1..200，edge 和 mid），A = 当前（5803a64d），B = 变体（10a15142），5 轮（`ab/0_spacing`）：

| 函数 | k = 200 新/旧（t） | 全部 k |
|---|---|---|
| expm1 | 1.003 (−0.58) | 1.005 (t +0.02) |
| log1p | 0.999 (−0.22) | 1.002 (t +0.17) |
| sin | 1.012 (+1.62) | 1.007 (t +1.17) |
| atan | 1.012 (+0.90) | 1.001 (t +1.34) |

- **没有确认：** 第一次就没有收益（全部 1.005），按规则不做第二次，代码不动。当前代码 k = 200 的 expm1 在这次里 757 ns（edge），
  和 R1 当时旧库的 754.8 ns 相当；R1 报的 1 % 在两个会话之间，不能直接比，看起来是布局或噪声。变体树和归档已删。

## 8. 发现但没修（不在 R1b 的范围）

- **exp 的 S 核在 512 limb 附近比计划层慢一倍多**（§4）：expm1 k = 384 时 S 核在 exp 512 limb 上 72.8 µs，计划层（dioph，一个
  rank）在 513 limb 上 31.3 µs；k = 448 half 72.0 µs 对 36.6 µs。exp / expm1 的 S 层和计划层的换点（512）可能远在交叉点之上，
  要按 fresh 总成本量（契约 05 "阈值按 fresh 总成本定"）。没有量 exp 本身。
- **sinh、tanh 的报价在 k = 380..508 变大很多**（§3.2：w 1 约 400 KB，w 16 约 2.7 MB，以前 22–30 KB）：这是 expm1 块在这些 k 上
  最宽的参数要的帧，报价必须盖住它；多数参数实际走 S 核。是否要给 expm1 的这段一个更省的方法（比如单 rank 的 dioph 报价、或者
  lean 一级）是另一件事。
- `fp_exp_large_gate` 现在 4.66 s / 5 s（native；新段 0.13 s），离预算近。
- 旧库在缺口上不总是 SIGSEGV：还有 SIGFPE 和不返回（§3.1），所以变异时 `fp_exp_large_gate` 是超时而不是崩溃。
- 本次第一版探针让旧库的子进程崩溃时写了核心转储：/var/lib/systemd/coredump 里留下 223 个 ident_old 的 core（96 MB，root 的目录，
  没有 sudo 删不掉），KDE 的 drkonqi-coredump-launcher 也随之崩溃约 480 次；变异时三个门也各留一个。之后子进程都设
  `PR_SET_DUMPABLE 0`（`RLIMIT_CORE` 0 不够：管道式 core_pattern 仍然调用 systemd-coredump，只是不存文件）。

## 9. 文件

- `ident.cpp`、`quotes.cpp`、`probe.sh`、`cmp.py`：逐位探针、报价探针、两边编译链接运行的脚本（`probe.sh OLD_TREE`，锁内）、比较；
  `ident_summary.md`、`quotes_summary.md`、`outputs.sha256`：比较结果和四份输出的 sha256。
- `ab_expm1.cpp`、`ab_expm1.py`：A/B 的驱动和轮次脚本；`ab/1_run1`、`ab/2_run2`：两次的原始输出和 report.md，`ab/0_spacing`：§7。
- `negbig.cpp`：§6 的 S 核直接调用。
- `repro_new.txt`：R1 的 `bench/runs/2026-11-11_tiny/expm1_plan.cpp` 链新库的输出。

## 10. 验收

- `tools/build.py check`（2026-11-11，提交的树的代码）：native、checked、asan 各 94 个门全过（第一版 `gap` 的 8 个 k；减到 5 个 k 以后
  `fp_exp_large_gate` 三个变体再跑一次，过）。native 归档 5803a64d3b5236ff，和探针、A/B 用的同一个。
- `tools/same_code.py` 旧（011b414a）对新（5803a64d）：机器码只有 `fp_exp_query`、`fp_exp_execute`、`fp_exp_fresh` 三个函数不同，
  多一个出线的 `core::fp::expm1_s_tier`，数据只有一个常数池（cst8）；S 核（exp.cpp 的入口）的机器码不变：入口的
  `SBN4_REQUIRE` 在 release 里不求值。
