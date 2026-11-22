# 2026-11-11 拆大文件（重构 R5）

- **库：** 旧 = f59f8a2a（`refactor` 上 R3b 之后，batch 1 的终点；`git archive` 的树在 build/scratch 里构建 native、checked，测完
  删掉）；新 = 本包的提交（§7）。计时只用 native。二进制都不保留。
- **规则（brief R5）：** 纯搬家：语句、签名、属性不变；能变的只有定义放在哪里，以及两个新文件都要看到的原私有函数的链接和声明它的
  头文件。证明：`tools/same_code.py` 旧对新退出 0；不同的函数逐个列出大小并按入口计时 A/B。

## 1. 结果

| 原文件（行） | 拆成（行） | 形式 | 机器码 |
|---|---|---|---|
| `plan/fexp_parts.hpp`（2111） | `fexp_parts.hpp` 123、`fexp_parts_run.hpp` 300、`fexp_parts_bsplit.hpp` 207、`fexp_parts_tree.hpp` 631、`fexp_parts_chunks.hpp` 922 | 旧路径按序包含四个部分头文件 | 相同 |
| `plan/fp.cpp`（2104） | `fp.cpp` 188、`fp_mul.cpp` 168、`fp_inv.cpp` 433、`fp_rsqrt.cpp` 292、`fp_km.cpp` 554、`fp_root.cpp` 79、`fp_cbrt.cpp` 203、内部头 `fp_parts.hpp` 360 | 七个翻译单元（layout.md L4） | 28 个函数不同（§3）；A/B 没有一行两次都过 3 %（§4） |
| `special/gamma.cpp`（2922） | `gamma.cpp` 708、`gamma_context.inc` 189、`gamma_factorial.inc` 301、`gamma_stirling.inc` 611、`gamma_table.inc` 764、`gamma_low.inc` 199、`gamma_int.inc` 196 | 同一翻译单元，部分在原位包含 | 相同 |
| `plan/gcd.cpp`（2365） | `gcd.cpp` 319、`gcd_recursion.inc` 245、`gcd_engine.inc` 1119、`gcd_ext.inc` 678、`gcd_jacobi.inc` 176 | 同上 | 相同 |
| `series/harmonic.cpp`（1881） | `harmonic.cpp` 600、`harmonic_pair.inc` 132、`harmonic_lcm.inc` 175、`harmonic_leaf.inc` 242、`harmonic_merge.inc` 244、`harmonic_fork.inc` 224、`harmonic_chain.inc` 313 | 同上 | 相同 |
| `plan/ftrig.cpp`（1835） | `ftrig.cpp` 531、`ftrig_ring.inc` 222、`ftrig_atan.inc` 213、`ftrig_burst.inc` 243、`ftrig_sct.inc` 262、`ftrig_basis.inc` 261、`ftrig_inverse.inc` 152 | 同上 | 相同 |
| `plan/mul.cpp`（1314） | `mul.cpp` 592、`mul_route.inc` 281、`mul_ntt48.inc` 126、`mul_blocked.inc` 343 | 同上 | 相同 |
| `partitions/pn.cpp`（1267） | `pn.cpp` 483、`pn_shared.inc` 207、`pn_big.inc` 304、`pn_small.inc` 300 | 同上 | 相同 |

（行数含每个新文件开头的说明；部分文件的行是原文件的原行，顺序不变。）

### 1.1 每一刀为什么在那里

- **fexp_parts.hpp**（原有的 `// ----` 段）：run（开关、数、一次运行的尺寸和上下文、素数约化、Babai、截断的值、读数）| bsplit（二分
  引擎 `bs`/`bs_rf`、团队上的块、`part_quote`、部分的分配）| tree（一块在 w ≥ 2 个 rank 上：树的选择）| chunks（团队上块的选择：
  `pplan`、`pctx`、`part_plan`、`chunks_part`）| 旧路径留实数环的调用（`chunk`、`run_chunks`、`divide`、`epow`、`tiny_series`…）。
  每个部分包含前一个，包含者（fexp、flog、ftrig、fexp_parts.cpp）看到的声明和顺序与原来一样。选了"旧路径包含各部分"而不是改
  所有包含者：包含图不变，四个包含者都要用到全部四部分。
- **fp.cpp**（layout.md 4.2 的计划）：路线（`fp_route_method` 和无表规则、`fp_entry_runs`、`fp_describe`）| mul | inv 的 Newton 阶梯
  （各阶梯共用的一级也在这里：`high_method`、`high_fresh`、`add_high`、`residual_window`、`not_copy`、`negate_on`、
  `newton_update`；短除数的倒数 `fp_inv_short` 内联在 inv 的入口里，跟着 inv）| rsqrt 的 Newton、Halley 阶梯 | km（div、sqrt 的
  Karp–Markstein，`km_query`，两者的入口，`fp_div_short`：它被 div 的入口调用）| root（km_root、short_root 的运行）| cbrt。
  `fp_parts.hpp`：原来的 include、各文件内联用的小函数（匿名命名空间：尺寸、报价的小函数、`place_seed`、`negate`、`halve`、谱的
  尺寸…，`-Wunused-function` 用 pragma 关掉，没有加属性）、命名空间 `fp_parts` 里 16 个一处定义、别处调用的函数（`quotes`
  因 `add_high` 的签名一起进去）。
- **gamma.cpp**（原有的 `// ------` 段）：上下文的形状和乘积树 | 质数摆动的 m! | Stirling（上下文的构建、一次调用、上下文的计划和
  `gamma_ctx_query`/`gamma_ctx_execute`）| 小精度的表 | 低内存路线 | 整数点；`gamma.cpp` 留数、运行的尺寸、反射（70 行，和分派的
  反射帧在一起）和分派。
- **gcd.cpp**：HGCD 依赖的部件（约化矩阵、深度、团队上的线性步和点积、第二个 rank 上的叶、点积计划的备忘）| 引擎（`struct engine`，
  一个类，1078 行，没有在类中间切）| 扩展 GCD | Jacobi；`gcd.cpp` 留字的小函数、形状和报价、GCD 的循环和入口。从 GNU MP 移植的
  三个部分各自带上原文件的 GNU MP 版权声明（原样）。
- **harmonic.cpp**：共享变换 | lcm 的精确除法 | U 的奇部、叶批 | 合并、一块的精确树 | 团队上的一块 | 链；`harmonic.cpp` 留界、上下文、
  值、团队上的块树和它的计划、入口。
- **ftrig.cpp**：旋转环 | atan 的读数 | 约化、团队上的块、exp(it) | sin、cos、tan、tiny、atan | 带基 | asin、acos、atan2；`ftrig.cpp`
  留尺寸、运行上下文、带符号的值、运行的分派和入口。
- **mul.cpp**：按测量表的路线（`route_mul`、分块的代价规划）| L 级（NTT48）| 分块的积；`mul.cpp` 留路线类型、规则下的路线、线性
  PQ16 的运行和入口（并补了一段文件说明）。
- **pn.cpp**：阶段 A | 阶段 B 和中项的界 | 阶段 C；`pn.cpp` 留数、整数、运行和计量、查询和执行。

## 2. 为什么六个文件是"同一翻译单元的部分"

先按 brief 的做法试了真的拆翻译单元：

- **mul.cpp**（试切，没提交）：`route_mul` 和分块代价规划放进自己的单元，`route_total` 改外部链接、`envelope_shape` 放进内部头文件。
  `route_rule` 573 → 574 B、`blocked_setup` 3029 → 2997 B：调用处不再知道 `route_total` 的返回值范围（`mul_tier` 的比较和分支布局
  变了）。改成两个单元各编一份内部的 `route_total`：两份 615、647 B，和旧的 631 B 都不同（各自按本单元的调用点特化），
  `blocked_setup`、`route_mul` 也还不同。乘积的路线在每个 S 级以上的查询里都跑。
- **fp.cpp**（提交了，§3）：小函数放进头文件之后仍有 28 个函数不同，包括 cbrt 这样只调别的文件里全局函数的"孤岛"
  （`cbrt_run` 5244 → 5190 B）：跨单元的调用丢掉了编译器对被调函数的知识（返回值范围、副作用），不只是内联。
- 其余文件的耦合更紧（`islands.py`：按"用到有独立副本的内部函数"或"内联了的全局函数"连起来的组）：gamma 的各路线共用
  `mem<M>` 上的模板（`run_tab`、`rf_rect`、`run_int`、`build_ctx`）、`ops` 结构和十几个独立的内部函数；gcd、gcdext、Jacobi 都跑在同一个
  `engine` 上；harmonic 的段共用上下文 `hctx` 和它的独立帮手；pn 的阶段共用 `ctx<M>` 和模板 `big_term<M>`；ftrig 的段共用运行上下文和
  旋转环的模板实例。拆成单元要把这些改成外部链接或显式实例化，每一刀都改代码，热路径（乘积路线、HGCD 递归）也在里面。

所以这六个文件按原有的段拆成部分文件，由原文件在原位置包含：词法记号流不变，机器码相同（`same_code.py` 对每个对象文件，native 和
checked 都是 0 差异）。这是仓库已有的做法：`team/team.cpp` 在匿名命名空间里的固定位置包含 `team/x86_64/wait.inc`（layout.md 2.2：
同一翻译单元包含，搬家机器码不变）。每个部分的开头写明：属于哪个文件的翻译单元、在哪个命名空间里被包含、前后是哪一部分
（`gamma_stirling.inc`、`mul_route.inc` 在中途结束匿名命名空间，包含行上也注明了）。要改成独立的单元，以后按 fp 的样子加内部头文件
再做 A/B（这两条现在写进了 layout.md 2.6）。

## 3. 机器码（`same_code.py`、`same_code_resolved.py`）

- 原始的 `tools/same_code.py` 比较每个函数段的字节和重定位的（偏移、类型、加数）。拆单元以后，新对象文件的常量池（`.rodata`、
  `.rodata.cstN`）只装自己函数的常量，同一条指令读同一个常量，偏移却变了，于是被报成不同。`same_code_resolved.py`（本目录）把
  指向这些池的重定位换成它指到的内容（cstN 的条目、包含目标的对象符号，或到下一个符号/目标为止的字节及其重定位）来比较；COMDAT
  段（内联函数、inline 变量，链接时只留一份）按一份算。其余同 `same_code.py`。旧库对自己、fexp_parts.hpp 拆完后的库对旧库：两者都
  报相同。
- 结果（旧 f59f8a2a 对新，全库归档，native 和 checked）：原工具的输出 `fp_same_code_native.txt`、`fp_same_code_checked.txt`，解析
  后的 `fp_resolved_native.txt`、`fp_resolved_checked.txt`。11-11 在 59685694（fp 拆完时）上做；2026-11-14 在头 61f5ed7d 上重做（旧树
  重新 `git archive`、重新编译，归档的 sha256 和 11-11 的相同：native bb9c8c8c…、checked 986dd886…；新 native dccb307a…）：四个输出
  和 59685694 上的逐字节相同，fexp_parts.hpp 的部分头文件和六个文件的 `.inc` 部分没有带来一处不同。不同的只有 fp 的 28 个函数
  （native；checked 27 个，`cbrt_run` 在 checked 里相同），新旧按名字配对（`pair_table.py`），大小是函数段的字节：

| 函数 | 现在在 | native 旧 → 新（B） | checked 旧 → 新（B） |
|---|---|---|---|
| `fp_mul_query` | `fp_mul.cpp` | 130 → 121 | 130 → 121 |
| `fp_mul_fresh` | `fp_mul.cpp` | 2677 → 2500 | 2720 → 2564 |
| `high_method` | `fp_inv.cpp` | 243 → 42 | 243 → 42 |
| `add_high` | `fp_inv.cpp` | 430 → 239 | 430 → 239 |
| `inv_ladder` | `fp_inv.cpp` | 690 → 454 | 690 → 454 |
| `inv_level_quote` | `fp_inv.cpp` | 1208 → 1186 | 1208 → 1186 |
| `fp_inv_query_method` | `fp_inv.cpp` | 1652 → 1998 | 2008 → 2361 |
| `fp_inv_query` | `fp_inv.cpp` | 330 → 132 | 330 → 132 |
| `inv_run` | `fp_inv.cpp` | 6235 → 6641 | 6267 → 6547 |
| `fp_inv_fresh` | `fp_inv.cpp` | 794 → 634 | 794 → 634 |
| `rsqrt_ladder` | `fp_rsqrt.cpp` | 771 → 519 | 771 → 519 |
| `fp_rsqrt_query_method` | `fp_rsqrt.cpp` | 2229 → 2714 | 2597 → 3002 |
| `fp_rsqrt_query` | `fp_rsqrt.cpp` | 317 → 117 | 317 → 117 |
| `rsqrt_run` | `fp_rsqrt.cpp` | 10622 → 11171 | 10014 → 10757 |
| `fp_rsqrt_fresh` | `fp_rsqrt.cpp` | 613 → 415 | 613 → 415 |
| `km_spec_plan` | `fp_km.cpp` | 686 → 1002 | 686 → 1002 |
| `sub_from_on` | `fp_km.cpp` | 1385 → 1384 | 1385 → 1384 |
| `fp_div_query` | `fp_km.cpp` | 330 → 132 | 330 → 132 |
| `div_run` | `fp_km.cpp` | 6181 → 5623 | 6060 → 5552 |
| `fp_div_fresh` | `fp_km.cpp` | 692 → 495 | 692 → 495 |
| `fp_sqrt_query_method` | `fp_km.cpp` | 2567 → 2573 | 2721 → 2727 |
| `fp_sqrt_query` | `fp_km.cpp` | 346 → 135 | 346 → 135 |
| `sqrt_run` | `fp_km.cpp` | 4764 → 4433 | 4910 → 4649 |
| `fp_sqrt_fresh` | `fp_km.cpp` | 757 → 578 | 757 → 578 |
| `sqrt_ext_run` | `fp_root.cpp` | 2857 → 2517 | 2940 → 2486 |
| `fp_cbrt_query` | `fp_cbrt.cpp` | 3426 → 3093 | 3672 → 3376 |
| `cbrt_run` | `fp_cbrt.cpp` | 5244 → 5190 | 相同 |
| `fp_describe` | `fp.cpp` | 4811 → 4769 | 4811 → 4769 |

  （旧的一列都是 plan/fp.cpp 里的同名函数；`high_method`、`add_high`、`inv_ladder`、`inv_run`、`rsqrt_ladder`、`rsqrt_run`、`km_spec_plan`、
  `sub_from_on`、`sqrt_ext_run` 原来在匿名命名空间里，现在在 `fp_parts` 命名空间、外部链接。数据段里不同的只有
  `fp_sqrt_query_method` 自己的跳转表，40 B。）

- 原工具另外多报的：同一个内联函数（`exec_copy`、`exec_zero`、`detail::copy_part` 等）现在由多个 fp 对象各发一份 COMDAT（链接时一份），
  以及只差常量池偏移的函数。
- 变化的来源：`fp_route_method` 在 inv、rsqrt、div、sqrt 的阶梯和查询里原来内联，现在是调用（`high_method` 243 → 42 B，
  `fp_inv_query` 330 → 132 B）；一处定义、别处调用的函数失去内部链接时的特化（`km_spec_plan` 686 → 1002 B）；跨单元的调用点失去
  对被调函数的知识。都在 S 级以上（k > 400 的 mul、inv，k > 512 的其余）的规划和阶梯里。

## 4. A/B（fp，`fp_ab.cpp`）

- **计时程序**（`fp_ab.cpp`；11-11 的版本只从 k 450 / 600 起，没有 sqr、没有查询加执行，2026-11-14 扩充）：S 级以上（k > 200）
  不同的函数服务的四种调用。一次调用（`sbn4::fp::mul`、`sqr`、`inv`、`rsqrt`、`div`、`sqrt`、`cbrt`，区域的 exec：`fp_*_call` →
  `fp_*_fresh`：路线、帧、运行）；查询加执行（`qe`：`plan::fp_*_query`，限制 {0, 1}，再 `fp_*_execute`）；单独的查询（`query`：路线、
  阶梯、报价）；短操作数（`short`：一、两 limb 的除数，两 limb 的 x）。操作数指数 1、k + 2 limb、最高位为 1，leps 让结果恰好 k
  limb（mul、sqr 是高位形状）。k 覆盖默认调优表上每个运算的每种方法（`fp_ab methods` 的输出：`fp_methods.txt`）：k 256 和 400 / 450
  是路线选的 S 核，规划和一次调用的开销在这里占比最大（核本身 1–6 µs）；mul 400–2479 full、2500 middle；sqr 458 起 full；inv 540
  newton、569 起 newton_spec；rsqrt 512 起 halley；div 540 / 700 / 1020 km，600 / 900 / 2000 起 km_spec；sqrt 540 / 800 km_root，640 /
  2000 起 km_spec，1030 km；cbrt 600 起 newton。一直到 8000（cbrt 4000）。共 103 行。
- **方法**（同 R3、R3b：`bench/runs/2026-11-11_cxx_boundary/ab_run.py`）：A = f59f8a2a 的 native 归档（`build/scratch` 里的
  `git archive` 树），B = 61f5ed7d 的 native 归档（dccb307a…）；计时程序对每一边自己的树编译；每轮一个随机种子，按
  `tools/layout.py` 排两个归档和两个计时对象的全部函数，两边按同一顺序链接；5 轮，交替 A B / B A，每个进程 7 次、每行取中位数；
  CPU 3（和它的 SMT 兄弟 19）锁 4.55 GHz，quiet.py 先过；每个二进制跑完就删。判定：B / A 的轮间中位数过 3 % 且
  |t| ≥ t(0.975, 4) = 2.78 标 SLOWER / FASTER；一行要两次都标才算。两次各自重新链接（新的随机种子）。
- **结果：没有一行两次都慢，两次都没有一行标 SLOWER。** FASTER：第一次 query div k256（0.969），第二次 query mul k600、k2000
  （0.950、0.960）。按族（几何平均，`ab/fp1/report.md`、`ab/fp2/report.md`；全部 103 行两次并排：`fp_ab_table.md`，`ab_table.py`）：

| 族（行数） | 第一次 B / A（t） | 第二次 B / A（t） | 两次各行的范围 |
|---|---|---|---|
| mul（6） | 1.004（+0.26） | 1.000（−0.80） | 0.991–1.008 |
| sqr（4） | 1.003（+0.52） | 1.002（+1.61） | 0.997–1.008 |
| inv（7） | 1.004（−0.07） | 1.002（+1.91） | 0.989–1.022 |
| rsqrt（7） | 1.004（+1.85） | 1.003（−0.20） | 0.995–1.010 |
| div（10） | 1.002（+0.44） | 1.001（+1.41） | 0.994–1.010 |
| sqrt（9） | 1.003（+2.01） | 0.999（−0.79） | 0.994–1.012 |
| cbrt（6） | 1.002（+0.97） | 1.001（+0.32） | 0.996–1.005 |
| qe（18） | 1.005（+1.34） | 1.001（+1.13） | 0.989–1.016 |
| short（8） | 1.001（+1.27） | 1.000（−0.32） | 0.983–1.008 |
| query（28） | 0.980（−1.19） | 0.990（−1.47） | 0.950–1.030 |
| 全部（103） | 1.002（+1.26） | 0.999（−0.75） | |

  两次里有一次偏离超过 1.5 % 的行（A、B 是第一次的 ns）：

| 行 | A ns | B ns | 第一次 B / A（t） | 第二次 B / A（t） |
|---|---|---|---|---|
| inv k4000 | 61941.1 | 61671.2 | 0.996（−0.46） | 1.022（+1.97） |
| qe rsqrt k256 | 2624.6 | 2643.7 | 1.008（+1.56） | 1.016（+1.75） |
| short inv1 k600 | 593.6 | 597.5 | 1.000（+0.22） | 0.983（−1.28） |
| query mul k256 | 7.2 | 7.0 | 0.972（−1.33） | 0.972（−1.45） |
| query sqr k256 | 7.3 | 7.0 | 0.972（−2.77） | 0.986（−1.19） |
| query inv k256 | 6.7 | 6.8 | 1.015（+4.00） | 1.030（+2.01） |
| query rsqrt k256 | 6.3 | 6.4 | 1.016（+0.06） | 1.016（+5.72） |
| query div k256 | 9.7 | 9.4 | 0.969（−9.78）FASTER | 0.969（−2.34） |
| query mul k600 | 48.6 | 47.7 | 0.981（−2.90） | 0.950（−5.46）FASTER |
| query sqr k600 | 48.5 | 47.2 | 0.978（−3.72） | 0.984（−0.02） |
| query rsqrt k600 | 190.7 | 183.4 | 0.959（−1.40） | 0.978（−0.30） |
| query sqrt k600 | 32.7 | 33.5 | 1.024（+1.00） | 0.985（−0.75） |
| query cbrt k600 | 124.1 | 122.6 | 0.988（+0.52） | 1.022（+1.11） |
| query mul k2000 | 52.3 | 51.1 | 0.977（−1.87） | 0.960（−4.74）FASTER |
| query sqr k2000 | 52.4 | 51.2 | 0.975（−1.89） | 0.994（−0.60） |
| query rsqrt k2000 | 477.0 | 465.4 | 0.973（−1.34） | 0.981（−0.62） |
| query cbrt k2000 | 609.3 | 609.8 | 0.985（−0.20） | 0.985（+0.18） |
| query mul k8000 | 56.2 | 54.7 | 0.971（−2.01） | 0.998（−0.90） |
| query rsqrt k8000 | 812.2 | 781.9 | 0.951（−1.35） | 0.981（−0.72） |
| query div k8000 | 817.0 | 806.7 | 0.986（−0.98） | 0.985（−2.10） |
| query cbrt k8000 | 3226.3 | 3165.3 | 0.965（−1.08） | 0.991（−0.30） |

- **读法：** 只有单独的查询偏离到 2–5 %，而且两个方向都有，大多是变快。S 核范围里（k 256）的查询只做路线和一个零报价，
  6–10 ns：inv、rsqrt 的查询两次都慢约 0.1 ns（1.015–1.030；`fp_route_method` 现在是跨文件的调用，旧库里内联在
  `fp_inv_query`、`fp_rsqrt_query` 里，它们 330 / 317 → 132 / 117 B），mul、sqr、div 的两次都快 0.2–0.3 ns。mul、sqr 的查询在
  S 核以上快 2–5 %，阶梯的查询（inv、rsqrt、div、sqrt、cbrt，k ≥ 600）0.95–1.02。一次调用和查询加执行在 k 256（S 核加路线和帧）
  是 0.995–1.016，阶梯和 Karp–Markstein 的运行（k 540 起）0.989–1.022；超过 1.5 % 的只有 inv k4000 第二次 1.022（第一次 0.996）
  和 qe rsqrt k256 第二次 1.016（第一次 1.008）。
- **结论：** fp 的拆分保持七个翻译单元，不改代码（brief R5 第 2 项：没有两次都过 3 % 的行，不需要把 `fp_route_method` 或别的
  函数搬进 `fp_parts.hpp`）。

## 5. 检查

- **门禁**（61f5ed7d，两把锁、CPU 2–5；`r5_check.txt`）：`tools/build.py check` 在 native、checked、asan 上各 **97 个门全过**
  （2026-11-14；最慢的门 fp_exp_large_gate 4.57 / 4.62 / 4.77 s，上限 5 s）。`extended` native：**29 个里 28 个通过**，失败的只有
  stack_extended，即已知的 gamma 界（519248 B，n = 724 > 491520），和 R2、R3 一样，整层 528.2 s（上限 600 s）。11-14 那次 extended
  跑到第 19 个门时机器重启了，2026-11-22 整层重跑（截断的那次前 19 个门结果相同）。
- **机器码**（§3）：same_code.py 和 same_code_resolved.py，旧 f59f8a2a 对头 61f5ed7d，native 和 checked。除 fp 的 28 个（checked
  27 个）函数以外全部相同。
- **结果和报价逐位相同**（2026-11-22，`probe.sh`，摘要 `probe.txt`）：旧 = f59f8a2a 的 native 归档配它自己树的头文件，新 = 61f5ed7d。
  fp 有 28 个函数的机器码变了，所以拿这三个探针核对。
  - R1b 的报价探针（`bench/runs/2026-11-11_expm1_plan/quotes.cpp`）：每个 fp 计划族的查询，k 1..1200 逐个、往上到 20000，宽度
    1、2、4、8、16，加上限 1 字节时的 needed。**172875 行，旧对新相同。**
  - R1b 的结果探针（同目录 `ident.cpp`）：每个有 S 核和计划的 fp 函数，到 k 512 的 api、计划和 S 核。**480630 行，相同**
    （f59f8a2a 已有 R1b 的修正，两边都按新的一边跑）。
  - `fp_ident.cpp`（本目录，k 512 以上的阶梯）：mul、sqr、inv、rsqrt、div、sqrt、cbrt，k 201..1200 逐个、往上每步 k / 32 到 16384，
    两种长度（k + 2 和 k / 3 + 1 limb），一次调用和"查询 + 在恰好报价大小的区域里执行"，加一、两 limb 的短操作数。
    **33464 行，相同。** 16732 个查询全部成功，每个点的计划执行结果和一次调用的相同。
  
  这次补完没有改代码，所以不需要 brief 要求的"改了代码就跑的探针"；这里核对的是 59685694 的拆分本身。

## 6. 看到了、没动的（给以后的包）

- **同名小函数各写一份：** `status insufficient(uint64_t, uint64_t)` 有 11 份（series/constant、exp_basis、plan、trig_basis；
  plan/fp_parts.hpp、fcompose.hpp、div、sqrt、fexp_parts.cpp、gcd，加 fexp_parts_run.hpp 的声明），`status unsupported()` 3 份（div、
  sqrt、gcd），`norm(const limb *, size_t)` 3 份（plan/gcd.cpp、core/gcd/avx512/small.cpp、special/bernoulli.cpp）。R7 的"小函数"。
- **放错位置的注释：** plan/fp.cpp 里 `km_query` 的注释原来在 short_root 段的标题上面（这次跟 `km_query` 放在一起，只动了这一行的位置）；
  plan/mul.cpp 的 `blocked_setup` 的说明（"The blocked route of an x bn ... by its entry"）在 `blocked_worker_stack`、`route_direct` 之上，
  离 `blocked_setup` 三十行（在 `mul_blocked.inc` 里原样保留）。
- **过时的名字：** plan/flog.cpp 第 119 行说 "fexp_parts.hpp's prime_power"，`prime_power` 在 plan/fexp.cpp；ftrig 的 "fexp_parts.hpp's
  chunks_bytes"（现在在 `ftrig_burst.inc`）：没有 `chunks_bytes`，是 `chunks_frame`；docs/design/layout.md 4.2 的 `plan/fp/*.cpp` 目标
  和这次的 `plan/fp_*.cpp` 名字要在 R4 对齐。
- **库里的测量开关：** fexp_parts 的四个部分头文件里有约 40 个 `#if EXP_*_TRACE / EXP_SWITCHES / EXP_DUMP` 块（含 `std::getenv`、
  `printf`），plan/fexp.cpp 7 个，ftrig 的 `TRIG_PROFILE`，pn 的 `PN_SWITCHES`，gamma 的 `SBN4_GAMMA_INT_PROBE`、`SBN4_GAMMA_BETA`、
  `SBN4_GAMMA_TAB_RMAX`：默认编译掉，但测量代码在发布的源码里。
- **fp_describe 重算计划：** 它为每种方法重做一遍查询里的尺寸和报价（所以 fp_parts.hpp 里的尺寸函数都要给它看到）；描述可以存在
  计划里，或由查询填好（R8/R9 的计划值）。
- **mul.cpp 的 `[[maybe_unused]] fold_in_range`** 只给 checked 的不变式用。
- **gcd.cpp 混用 `static` 和匿名命名空间**（`quote_gcd`、`quote_gcdext`、`quote_jacobi` 是 `static`，其余在匿名命名空间里）。
- **超过 120 列的行**：这些文件里原有不少（gamma、ftrig、tune.cpp、slot.hpp…），本包新改的注释行只在原行已超的地方超。
- **仍然超过 1200 行的：** `plan/gcd_engine.inc` 1119 行是一个类（`struct engine`），没有在类中间切；`plan/fexp_parts_chunks.hpp` 922 行。
- **不合 layout.md 2.6 的两个旧 `.inc`：** `team/x86_64/wait.inc`（名字没有 `team_` 前缀；在 ISA 目录里，L2 定的）和
  `core/u52/avx512/addsub_nc.inc`（v3 的宏模板，`interp.hpp` 用不同的宏包含三次）。改名或改成模板是代码的搬动，这次没做。
- **fp 的路线不再内联：** S 核范围里 inv、rsqrt 的单独查询两次都慢约 0.1 ns（6.7 ns 上 1.5–3 %，§4），低于判定线。要收回的话，
  `fp_route_method` 的函数体可以作为内部函数放进 `fp_parts.hpp`，让 fp.cpp 的导出版本和各单元的调用都用它（各单元一份副本）。
- 已知的：四个 binary splitting 引擎（series/engine、fexp_parts、harmonic、gamma 的 ψ 树，审计 7）没动。

## 7. 提交和文件

- **提交**（`refactor`，f59f8a2a 之后）：
  - 0b9c5ec6：`plan/fexp_parts.hpp` 拆成四个部分头文件；
  - 59685694：`plan/fp.cpp` 拆成七个翻译单元，加内部头文件 `fp_parts.hpp`；
  - 9d3e03df：`special/gamma.cpp` 拆成六个部分；
  - 4cba7fef：`plan/gcd.cpp` 拆成四个部分；
  - 09321311：`series/harmonic.cpp` 拆成六个部分；
  - d68af063：`plan/ftrig.cpp` 拆成六个部分；
  - 4f200aeb：`partitions/pn.cpp` 拆成三个部分；
  - 8928f21e：`plan/mul.cpp` 拆成三个部分；
  - 61f5ed7d：`gamma_stirling.inc` 的包含行补一句注释；
  - 本目录所在的提交：这份记录，`docs/design/layout.md` 的状态、第 2.6 节（部分文件的规则）、第 3 节的 fp、第 4.2 节、第 5 节的 L4。
  
  11-11 的会话在 61f5ed7d 之后断了网。§3–§5 和这个目录是 2026-11-14 / 22 补的：重做 same_code，扩充 `fp_ab.cpp` 后测了两次
  A/B，跑了门禁和恒等探针。代码没有再改。
- **这个目录：**
  - 拆分：`split/split_fexp_parts.py`、`split/split_fp.py`（fp.cpp 的拆分，逐行照搬）、`split/split_inc.py` 和 `split/specs/*.py`（六个文件
    的行范围、部分的说明、包含行）。输入是 `build/scratch/<文件>.orig`，即 `git show f59f8a2a:src/<路径>`；ftrig.cpp 是 0b9c5ec6 的
    （fexp_parts 的提交改过它三处注释，多一行）。
  - 分析：`split/islands.py`（耦合的组）、`split/xref.py`（谁用谁）、`split/calls.py`（对象里每个函数段还调用谁）、`split/cmp_tu.py`
    （用旧对象的编译命令编新文件、比较）。
  - 机器码：`same_code_resolved.py`、`pair_table.py`；输出 `fp_same_code_{native,checked}.txt`、`fp_resolved_{native,checked}.txt`（§3）。
  - A/B：`fp_ab.cpp`、`ab_table.py`；`fp_methods.txt`、`fp_ab_table.md`，`ab/fp1`、`ab/fp2`（每次的原始输出、种子和归档的 sha256、
    锁频、quiet、report.md）。
  - 检查和探针：`r5_check.txt`、`probe.sh`、`fp_ident.cpp`、`probe.txt`（§5）。
  - 二进制、旧树、探针的完整输出都在 build/scratch 里，测完删掉。
