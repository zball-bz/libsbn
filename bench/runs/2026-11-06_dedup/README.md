# burst 引擎去重（2026-11-06）

主人 2026-11-06："ok，开始做0,1两步"（路线图 `docs/roadmap.md` 阶段 0 第 2 项；方案见当天的讨论：实数引擎进单独的编译单元、
按环模板化、切分和读数各一份、小工具合并）。

## 1. 做了什么

| 提交 | 内容 |
|---|---|
| 4a8b763f | `fexp_parts.hpp` 的匿名命名空间改为 `namespace fparts`，函数体进 `plan/fexp_parts.cpp`（以前在 fexp.o、flog.o、ftrig.o 里各编译一份）；二分 `bs`、团队分叉 `bs_team`、报价 `part_quote`、`chunks_bytes`、一块的 `chunk_tq`、块分成部分 `chunks_part`、`run_chunks` 只写一份，按环模板化。实数环（exp、log）在 `fexp_parts.cpp`，旋转环（exp(iu)：三角）在 `ftrig.cpp`。`tspec` 并入 `cspec`（`swap` = 旋转环的 back）。 |
| 2316715d | 顶 limb 的切分（6 份：exp 的 burst，log 一个 rank 和团队上的顶块，atan_top、atan_wide、atan_team，三角的 eit）合成 `top_pieces`；深度倍增（2 份：burst、eit）合成 `burst_specs`。 |
| f7166092 | log 和 atan 的读数循环（各一个 rank、团队上的低精度副本，共 4 份）合成 `readings`；log 的 fix_add、negate、vsub 和三角的 fix_add、vdiff 并入 fparts。 |

没做的：log 和 atan 在团队上的"低精度副本"（`spin`、P 的取法）仍各写一份。两边的值类型不同（实的 val 对带符号的 sval，
`chunk` 对 `rotate_by`），每份约 20 行，合起来要给环再加一组接口，不划算。

## 2. 逐位相同（`probe.cpp`、`probe.sh`）

- 探针：17 个函数（exp、expm1、log、log1p、sin、cos、tan、atan、asin、acos、atan2、sinh、cosh、tanh、asinh、acosh、atanh），
  k = 600、1400、3000、4500、9000，每个函数 2–4 种输入（包括折叠的整数部分、e^n、log1p 的小 x、atan 的大 x、第二象限），
  宽度 1、2、4，有基（exp 的 13 个素数、三角的 32 个高斯素数）和无基，结果的哈希。老库（35710488，代码 175d9c6ae37edfed）
  和三次提交后的库逐位相同（`probe_out.txt`）。
- 最终结果对内部差异不敏感（差异落在保护 limb 里，各宽度的哈希本来就相同），所以另比报价：k = 505..40000 每隔 37、宽度 1、2、3、4、5、8、12、16，
  exp、expm1、log、log1p、7 个三角、6 个双曲的 frame_bytes，逐字节相同（`quotes exp d64041d917fa58ed log d0be216e8fc392d1
  trig c4db10ce99cc9ad5 hyp 2adaf3f0d467c88a`）。重写过的 `part_quote` 因此和两份旧的一样。
- 门：每次提交后 fp_team_gate、fp_exp_large_gate、fp_exp_huge_gate、fp_log_large_gate、fp_trig_large_gate、
  fp_trig_inverse_gate、fp_hyp_gate、fp_exp_basis_gate、fp_trig_basis_gate、fp_exp_gate、fp_log_gate、fp_trig_gate（native），
  其中 8 个另跑 checked 和 ASan，全部通过。

## 3. 机器码

| 目标文件 | 之前 .text | 之后 |
|---|---|---|
| fexp.cpp.o | 76 788 | 30 245 |
| flog.cpp.o | 79 402 | 33 247 |
| ftrig.cpp.o | 119 823 | 73 809 |
| fexp_parts.cpp.o | — | 43 158 |
| 合计 | 276 013 | 180 459（−95.5 KB，−35 %） |

（第 1–2 步之后量的；第 3–5 步只动了几百字节。）源码行数只少了约 110 行（4354 → 4242）：头文件里多出每个函数的声明和
注释约 230 行；去掉的是重复的逻辑（复的二分和团队层 ~430 行、6 份切分、4 份读数循环）。

## 4. 速度（`tprobe.cpp`；钉频 4.55 GHz，`longpin.py`）

新/旧，fresh 调用的中位数（15 / 7 / 3 次，按尺寸）：
- `abba.sh`（第 1–3 步，ABBA，W1 在 CPU 12，W8 在 12–15、8–11，W16 再加 0–7；exp、log、sin、atan、asin、atan2、sinh、atanh，
  k = 1100..65536）：W1 几何平均 1.001（0.995–1.015），W8 0.996（0.903–1.022）。W16 1.039，有几处 1.1–1.25：两轮"新"彼此
  不一致（例如 sinh 1100：680 对 488），是中间那段时间 CPU 0–7 上的干扰（当时桌面的 t3code 进程占满一个核）。
- `w16.sh`（W16 再测，老新交替 4 + 4 轮，k ≤ 16384）：几何平均 1.002，各点中位数 0.996–1.016。
- `ab45.sh`（第 4–5 步，老新交替 3 + 3 轮，log、atan、asin、atan2、atanh，k ≤ 16384）：W1 0.998，W8 0.999。

结论：中性，在测量噪声之内。

## 5. 文件

- `probe.cpp`、`probe.sh`：逐位探针（`probe quotes`：报价）。`tprobe.cpp`、`tbuild.sh`：计时探针。
- `abba.sh`、`w16.sh`、`ab45.sh` 及其输出 `abba.txt`、`w16.txt`、`ab45.txt`。
- 探针和老库的归档在 scratch 里，用完删除（不留二进制）。
