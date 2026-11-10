# 2026-11-11 tiny 三次式合成一份、expm1 / log1p 的栈缺陷（重构 R1）

- **库：** 旧 = e5568abc（main，`refactor` 的起点），归档 25d546330a7afc01；新 = `refactor` 上 R1 的代码，A/B 量的归档 f48df495e90567ae
  （提交的树只多了 exp_parts.hpp 的注释改动，归档 aff8cf6406a31ab1，`tools/same_code.py` 核对机器码相同，见 §6）。二进制不保留（A/B 的
  驱动跑完即删）。
- **计时：** 都在两把基准锁内、CPU 3 锁频 4.55 GHz（`bench/ab/ab.py pinned`），每个进程从 Tctl ≤ 50 ℃ 开始；之前 `quiet.py 3,19`
  （CPU 3 和它的 SMT 兄弟 5 个 1 秒窗口低于 5 %）。
- **改了什么：**
  - S 层：expm1、log1p 的 tiny 路径和 trig.cpp 的 `tiny3` 合成 `core/fp/exp_parts.hpp` 的 `xp::tiny_cubic<Sq>`（Sq = 1、−1、0 是
    x²/2 的号，没有平方项时为 0）。帧是 (Sq ? 6 : 4) 个 2k + 8 limb 的缓冲区，只随 k；以前 expm1、log1p 按 3(n_x + k) + 16 limb 取。
  - 计划层：fexp_parts.hpp 的 `tiny_series<L1p>` 和 plan/ftrig.cpp 的 `tiny3` 合成 fexp_parts 的 `tiny_cubic`（plan/fexp_parts.cpp），
    两边各自把自己的缓冲区交给它。和 S 层那份不合：计划层的乘积在槽上（`mulx`，k 到 2²² 级），缓冲区在计划的帧里，项在网格 G 上
    按整数累加；S 层用 S 乘积（k ≤ 512）、机器栈，结果要和以前逐位相同。
  - 证明：fp-exp.md §5（"极小参数的实现"）、§7、§14，fp-log.md §7、§8、§14，fp-trig.md §1、§9、§16。

## 1. 缺陷和门

- 旧库：expm1、log1p 的 tiny 路径 alloca 6(3(n_x + k) + 16) limb。主管的探针：k = 202、x.e = −200 时 n_x = 50000 还行，n_x = 60000
  在 8 MiB 的栈上 SIGSEGV。新库（`ident.cpp big`）：n_x = 60000、200000 都正常返回（201 limb）。
- **门**（`tests/gate/stack_gate.cpp` 的 `s_cases`，`tests/support/guard.hpp` 的 `on_guarded_stack` 多了一个参数：栈下面放多大的
  PROT_NONE）：spec/entries.json 里每个操作数到 fp_length 的 S 层 fp 入口（20 个），k = 4 和 200，操作数 10⁵ limb（[1/2, 1)、负数、
  tiny、各函数的特殊点：1 ± B^−k 以下、接近 −1、x.e = 3、5、e1、top limb 9000、atan2 的小角和接近 π/2 等），每个用例在 fork 出的
  子进程里跑，栈下面 64 MiB PROT_NONE（随操作数长的帧落在里面，而不是跳过一页的保护页），峰值对 stack_const + 入口公式（按结果的
  need）。新库全部在界内，最大是界的 0.97（fp_inv k = 200，已有的界）。门还检查每个这样的入口都有用例。
- **短操作数也超界（旧）：** `tiny_stack.cpp`（`tiny_stack.txt`），x 有 k + 1 个 limb、刚过 tiny 门槛：旧的 expm1 在 k = 64、200、400、
  511 是界的 1.09–1.17 倍（例如 k = 200：64 616 B，界 57 152 B）；log1p、sin 的界宽，没超。新的三者都在界的 0.03–0.48。以前的门只在
  x.e = 1（不走 tiny）上量 expm1 的栈，所以没看到。门里加了 k + 1 limb 的 tiny 用例（expm1、log1p 和六个三角函数），共 160 次，0.10 s。
- **变异：** 把 exp.cpp 换回 e5568abc 的（expm1 用旧的 cap），门报失败：fp_expm1 k 4、200，长的 tiny 两种符号 "died (signal 11)"，
  k = 200 的 k + 1 limb tiny "machine stack 58800 B > declared 57152"（5 个）；log.cpp 换回旧的，fp_log1p 的 4 个长用例同样 died
  （这一次在加短用例之前）。之后都换回新文件，归档回到同一个 sha256（aff8cf6406a31ab1）。
- **其他入口：** 扫描里没有别的 S 层入口超界。（scratch 里第一版扫描经过 std::function 调用，fp_add、fp_sub 显示 72–88 B > 64 B；
  按 fp_gate 的方式直接调用是 0–40 B，那是包装的帧，门里基准和用例走同一个 lambda。）

## 2. 逐位相同（`ident.cpp`、`cmp.py`）

- 网格：函数 expm1、log1p、sin、tan、asin、atan、atan2（S 层直接调，k = 1..512 的 17 个点，按各自的 S 层条件），加上 api 调用
  （exec，内联的 S 核、S 核、计划层）的同样七个和 sinh、tanh、asinh、atanh、log(1 + t)，k = 1、4、16、64、200、300 和计划层 505..2000；
  每点两种符号，指数 0、−1、−k/8 − 1、−k/4 − 1、−k/4 − 2、−k/3 − 1、−k/3 − 2、−k/2 − 1、−k、−2k − 3（跨过两种 tiny 的门槛），
  操作数长度 1、2、k/2、k、k + 3、k + 4（要求逐位相同）和 k + 5、2k + 10、4k + 100（长：允许在契约内不同）。
- 结果：39 528 个点，旧对新 **0 个不同**（两个输出文件的 sha256 相同，`ident_outputs.sha256`；分组见 `ident_summary.md`）。其中 S 层
  直接调用走 tiny 的 13 660 个点（长操作数 4 594 个），api 调用走 tiny 的 9 750 个（计划层 4 500 个；计划层共 7 760 个点）。长操作数
  也逐位相同：S 层的乘积本来只读 x 的高 k₂ ≤ k + 1 个 limb（fp-exp.md §5）。
- api 的网格停在 k = 300，原因见 §5。

## 3. 计时 A/B（`tiny_ab.cpp`、`ab_tiny.py`）

方法是 `bench/ab` 的配对随机布局（`ab.py` 的 arm 只有整数驱动，所以用一个小驱动照做）：每轮一个种子，`tools/layout.py` 按
hash(种子, 函数名) 给两个归档和驱动的全部函数排序，新旧两边用同一顺序各链一个驱动；5 轮，A B、B A 交替，跑完即删。驱动：
expm1、log1p、sin、atan，k = 1、2、4、16、64、200，x 有 k + 1 个 limb（正、顶位为 1），两个指数：edge（tiny 判定成立的最大指数，
乘积最宽）和 mid（两倍深）；每个用例约 1 ms 一次，7 次的中位数。一行的比是两个指数的几何平均，再取 5 轮的中位数；判定照
bench/ab：偏离 ≥ 3 % 且 |t| ≥ 2.78 才标，并且要第二次运行同向复现才算。

```
flock … taskset -c 2-5 python3 -B bench/runs/2026-11-11_tiny/ab_tiny.py link build/ab/r1_tiny OLD.a NEW.a --rounds 5
python3 -B bench/runs/2026-10-31_gcd/quiet.py 3,19
python3 -B bench/ab/ab.py pinned --cpu 3 -- python3 -B bench/runs/2026-11-11_tiny/ab_tiny.py time build/ab/r1_tiny --reps 7
python3 -B bench/runs/2026-11-11_tiny/ab_tiny.py report build/ab/r1_tiny
```

**过程**（每次的原始输出和 report.md 在 `ab/`）：
1. `ab/1_outofline`：第一版共用函数被 clang 编成独立函数（它的 alloca 让内联器不内联），expm1、log1p 慢：全部 k 合起来 1.124、1.109，
   k = 1 时 1.27、1.20（5.2 → 6.6 ns），sin、atan 不变（旧 tiny3 本来就是独立函数）。改成 `[[gnu::always_inline]]`，三角族留一个
   `tiny3` 包装。
2. `ab/2_inline`：内联以后 expm1、log1p 仍是 1.056、1.045（k ≤ 16 的 edge 多 0.4–2 ns）。诊断（scratch，调用前把栈错开 0..56 字节，
   8 种对齐差都一样）：不是栈对齐。原因是乘积收的 x_t 在调用前现组（三个字存到栈上，被调的 S 核马上读：存转发），旧代码传的 x 在
   入口就存好了。改成不截时直接传 x。
3. `ab/3_final`、`ab/4_final_repeat`：最后的代码，两次：

| 函数 | k | 旧 ns（edge, mid） | 新 ns（edge, mid） | 新/旧 第 1 次（t） | 第 2 次（t） |
|---|---|---|---|---|---|
| expm1 | 1 | 5.2, 5.2 | 5.1, 5.1 | 0.978 (−22.29) | 0.975 (−5.32) |
| expm1 | 2 | 13.8, 6.8 | 14.2, 6.5 | 0.997 (+0.26) | 0.990 (−0.68) |
| expm1 | 4 | 17.5, 7.2 | 17.8, 7.1 | 0.999 (−0.61) | 0.987 (−2.40) |
| expm1 | 16 | 58.5, 23.7 | 59.4, 23.9 | 1.010 (+2.54) | 1.008 (+0.38) |
| expm1 | 64 | 227.2, 67.8 | 227.6, 68.6 | 1.004 (+0.73) | 1.020 (+3.36) |
| expm1 | 200 | 754.8, 167.6 | 774.6, 173.8 | 1.011 (+2.66) | 1.009 (+3.52) |
| log1p | 1 | 12.7, 6.5 | 12.8, 6.4 | 1.000 (+0.63) | 1.000 (−1.00) |
| log1p | 2 | 28.6, 13.5 | 28.7, 13.7 | 1.021 (+1.19) | 1.033 (+3.56) SLOWER |
| log1p | 4 | 31.2, 14.4 | 31.8, 14.5 | 1.018 (+0.79) | 1.028 (+2.03) |
| log1p | 16 | 63.8, 24.0 | 64.8, 24.4 | 1.015 (+1.49) | 1.013 (+0.86) |
| log1p | 64 | 229.0, 71.4 | 234.4, 71.4 | 1.008 (+0.98) | 1.001 (−0.35) |
| log1p | 200 | 765.9, 172.1 | 785.6, 172.9 | 1.007 (+0.95) | 1.017 (+4.28) |
| sin | 1 | 8.5, 7.1 | 7.7, 6.9 | 0.924 (−15.07) FASTER | 0.916 (−15.56) FASTER |
| sin | 2 | 22.6, 8.7 | 20.7, 8.1 | 0.941 (−3.43) FASTER | 0.973 (−1.85) |
| sin | 4 | 23.3, 9.3 | 22.9, 8.6 | 0.931 (−4.19) FASTER | 0.953 (−3.36) FASTER |
| sin | 16 | 68.7, 16.7 | 66.5, 15.2 | 0.935 (−12.70) FASTER | 0.942 (−5.69) FASTER |
| sin | 64 | 270.2, 60.8 | 264.6, 60.1 | 0.986 (−1.47) | 0.994 (−1.21) |
| sin | 200 | 970.3, 215.5 | 977.1, 213.0 | 1.004 (+0.09) | 1.000 (−0.44) |
| atan | 1 | 8.5, 7.1 | 7.9, 6.5 | 0.904 (−8.02) FASTER | 0.910 (−14.07) FASTER |
| atan | 2 | 22.1, 8.8 | 20.8, 8.3 | 0.934 (−2.51) | 0.946 (−3.41) FASTER |
| atan | 4 | 23.4, 9.4 | 23.2, 8.9 | 0.977 (−2.88) | 0.965 (−3.10) FASTER |
| atan | 16 | 67.8, 16.9 | 65.4, 15.2 | 0.921 (−6.50) FASTER | 0.915 (−9.16) FASTER |
| atan | 64 | 266.2, 60.7 | 264.8, 60.1 | 0.988 (−1.74) | 0.991 (−1.61) |
| atan | 200 | 974.1, 216.3 | 976.2, 214.3 | 0.997 (−0.74) | 0.992 (−0.77) |

（ns 是第 1 次 5 轮的中位数。）

| 函数（全部 k） | 第 1 次 | 第 2 次 |
|---|---|---|
| expm1 | 1.002 (t +0.68) | 0.997 (t −1.67) |
| log1p | 1.011 (t +2.63) | 1.013 (t +1.72) |
| sin | 0.958 (t −10.26) FASTER | 0.960 (t −8.03) FASTER |
| atan | 0.953 (t −5.60) FASTER | 0.956 (t −9.36) FASTER |
| 全部 | 0.981 (t −5.02) | 0.980 (t −4.52) |

- expm1、log1p：在方法的分辨率以内（整体约 1 %、单行约 3 %）。log1p k = 2 第二次被标 SLOWER（1.033），第一次 1.021 没标：没有复现，
  按规则不算；log1p 整体 1.1–1.3 %，在带内。
- sin、atan：两次都快，k ≤ 16 快 5–10 %（约 0.6–2 ns）：旧 `tiny3` 总在调用前现组 x_t，现在不截时直接传 x（上面第 2 步的同一原因）。
- tan、asin、atan2 的小角走同一个 `tiny3`，没有单独计时。

## 4. 变体的基线（e5568abc，改动之前）

`tools/build.py check --variant checked` 和 `--variant asan` 在 e5568abc 上各 94 个门全过（2026-11-11），没有已有的失败。

## 5. 发现但没修（不在 R1 的范围）

- **计划层 expm1 的 S 核分派：** `plan::fp_exp_execute`（plan/fexp.cpp 约 716 行）的 `s_kernel` 方法只按计划的 k（expm1_need ≤ 512）
  调 `sbn4_fp_expm1`，不看这个参数的 exp_need。|x| < 1 而不是 tiny 时 exp_need 可以到 ⌊4k/3⌋ + 2：expm1_need 在约 385..512 之间、
  exp_need > 512 时 S 核超出它的前提（`kernel.hpp` 的 expm1：exp_need ≤ 512 或 tiny），`exp_frac` 在 W > 520 上读参数表之外，
  alloca 跳出栈：SIGSEGV。`expm1_plan.cpp`：`fp::expm1`，x ≈ 0.9·B^−120、k = 450（expm1_need 450、exp_need 570、不 tiny）旧库新库都
  SIGSEGV；`fp::sinh`，x ≈ 0.9·B^−134、k = 400 同样（sinh 经 expm1_at）。`fp_exp_fresh` 自己直接调 S 核前两个都查了，计划的执行没查。
  所以 §2 的 api 网格停在 k = 300。
- 本目录别的发现：无。

## 6. 文件

- `tiny_ab.cpp`、`ab_tiny.py`：A/B 的驱动和轮次脚本；`ab/`：四次运行的原始输出（每进程一个文件，`arms.json` 是两个归档的 sha256
  和各轮的种子）。
- `ident.cpp`、`cmp.py`、`ident_summary.md`、`ident_outputs.sha256`：逐位相同的探针、比较脚本、按组的计数、两个输出的 sha256。
- `expm1_plan.cpp`：§5 的复现。`tiny_stack.cpp`、`tiny_stack.txt`：§1 短操作数的栈（旧、新归档各链一次）。
- 最后的 `tools/build.py check`：native、checked、asan 各 94 个门全过（2026-11-11）；`tools/same_code.py` 核对 A/B 量的归档
  f48df495 和提交的树的归档 aff8cf64 机器码相同（5017 个代码段）。
