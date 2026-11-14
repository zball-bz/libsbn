# 2026-11-11 C++ 层和库的边界（重构 R3）

- **库：** 旧 = 5b22b108（`refactor` 上的 R2），归档 46659daf4a509ee6（`git archive` 的树在 build/scratch 里构建，测完删掉）；新 = R3
  （提交范围见 §11）。A/B 和探针用的新归档：66dc028c03717fa4（596387f1）；atan2 / pow / root 的修正（§4.3）之后 3c7ea9f1366a2305
  （b939bcc5，只改了 elem.cpp），它的 A/B 是 `ab/layer2`、`ab/layer3`，bh 的第二遍（§8）、恒等探针（§6）也用它。二进制都不保留。
- **计时：** 方法同 R2（`bench/runs/2026-11-11_backstops`）：`ab_run.py` 每轮一个种子，`tools/layout.py` 给两个归档和两个计时
  目标文件的全部函数排序，两臂各链一个驱动；这次计时程序按臂分别对着**自己那棵树的头文件**编译（新的 Ball 运算符返回代理、链接
  `eval`，旧头文件编出的目标文件链不了新归档，反之亦然）。两把锁内，bh 的 `freqpin` 把 CPU 3 和它的兄弟 19 锁在 4.55 GHz，
  `quiet.py` 之后 5 轮 A B / B A 交替，每个进程从 Tctl ≤ 50 ℃ 开始；一行的比取 5 轮的中位数，偏离 ≥ 3 % 且 |t| ≥ 2.78 才标，要第二次
  同向复现才算。每组跑两次（`ab/<组>1`、`ab/<组>2`：种子、原始输出、report.md、锁频、quiet）。
- **命令：**
  ```
  flock … taskset -c 2-5 python3 -B bench/runs/2026-11-11_cxx_boundary/ab_run.py link build/ab/r3_scope1 bench/runs/2026-11-11_cxx_boundary/scope_ab.cpp OLD_TREE OLD.a /home/dev/bigint/libsbn_v4 NEW.a
  python3 -B bench/runs/2026-11-11_cxx_boundary/ab_run.py time build/ab/r3_scope1 --cpus 3 --reps 5   (pilot、ball、layer：--reps 7)
  python3 -B bench/runs/2026-11-11_cxx_boundary/ab_run.py report build/ab/r3_scope1
  python3 -B bench/runs/2026-11-11_cxx_boundary/summarize.py scope build/ab/r3_scope1 build/ab/r3_scope2 > scope_table.md
  python3 -B bench/runs/2026-11-11_cxx_boundary/summarize.py ball build/ab/r3_ball1 build/ab/r3_ball2 > ball_table.md
  ```

## 1. A：Integer 没有作用域时，哪些运算丢了计划

`plans.cpp`（`plans.txt`，旧库）：每个运算自己的查询不设内存上限（第一选择）对最小一级的报价（内存 1 字节先报 insufficient，再按它
的 needed 查询；这就是旧的 `cxx::run` 在堆上跑的计划），n = 16 .. 10⁶，除法三种形状（2n − 1 除以 n 的商和余数，n + 4 除以 n）：

- **只有乘积和平方的计划不同：** 乘积从 140000 limb 起（第一选择 NTT48 Flat 8 / 6 个素数，最小一级 NTT48 Bailey 8 个素数），平方在
  200000、400000（Flat 6 对 Flat 5 个素数）和 10⁶（Flat 6 对 Bailey 8）。
- 除法、开方、gcd、format、parse 的报价和内存无关，两个计划逐字节相同；它们只是多规划一次、多一次失败的调用。

没有作用域对作用域（同一个进程里两臂交替，每次一个调用；`scope_ab.cpp`，目标块有余量，只剩 scratch 和计划），两次运行
（`scope_table.md` 全表）：

| 运算 | n | 旧 无 / 有作用域 | 新 无 / 有作用域 | 新 / 旧（无作用域） |
|---|---|---|---|---|
| mul | 140000 | 2.379 / 2.387 | 1.039 / 1.045 | 0.433 / 0.434 |
| mul | 262144 | 2.150 / 2.159 | 1.025 / 1.022 | 0.492 / 0.492 |
| mul | 400000 | 1.849 / 1.849 | 1.039 / 1.039 | 0.560 / 0.559 |
| mul | 10⁶ | 1.622 / 1.618 | 1.093 / 1.090 | 0.665 / 0.667 |
| sqr | 262144 | 1.059 / 1.054 | 1.006 / 1.011 | 0.981 / 0.993 |
| sqr | 10⁶ | 1.215 / 1.226 | 1.097 / 1.095 | 0.901 / 0.896 |
| divrem / div / rem | 16 | 1.165–1.213 | 1.081–1.112 | 0.896–0.935 |
| divrem / div / rem | 64 | 1.088–1.109 | 1.051–1.081 | 0.944–0.978 |
| to_string | 16 / 64 / 256 | 1.244 / 1.092 / 1.073 | 1.079 / 1.033 / 1.022 | 0.86 / 0.94–0.95 / 0.95–0.96 |
| from_string | 16 / 64 | 1.234–1.264 / 1.144 | 1.176–1.191 / 1.120–1.137 | 0.90–0.96 / 0.98–0.99 |
| sqrt | 256 / 1024 | 1.032 / 1.077 | 1.008–1.011 / 1.031 | 0.976 / 0.956 |
| gcd | 全部 | 1.00–1.11 | 1.00–1.11 | 0.999–1.007 |

- **丢计划的只有乘积和平方**（大的那一端）：现在没有作用域时跑的是第一选择，cxx_boundary_gate 核对它就是区域里那个计划。
- 其余运算的损失是"失败一次再按报价重来"（规划两次、一次失败的调用）：除法小形状 16–21 % → 8–11 %，to_string 24 % → 8 %；
  剩下的是堆 scratch 的一次分配和查询本身（from_string：parse_query 要建 digit plan、算帧；作用域里一次调用走 64 KiB 的余量
  捷径，不算报价，所以还差 18 %）。
- 作用域那一臂新旧相同：`mul 262144 scope` 两次都标了 1.035 / 1.037，`sqr 262144 scope` 1.03；只跑作用域一臂（`scope_ab ... scope`，
  `ab/scopeonly`）时 65536–400000 全部 1.000–1.003。原因是同一进程里前一个无作用域调用：新的走 Flat，堆上 15 MB 的新帧刚被缺页、
  清零，紧跟着的作用域调用受它影响。不是作用域路径变慢。

### 1.1 还剩的：堆 scratch 的内存（`gap_probe.cpp`，`gap_probe.txt`，锁频 CPU 3，背靠背 9 次取中位数）

| | mul 140000 | mul 400000 | mul 10⁶ | sqr 10⁶ |
|---|---|---|---|---|
| 作用域 | 2.867 ms | 9.697 | 27.380 | 18.897 |
| 没有作用域（R3） | 2.860 | 9.708 | 29.722（每次 30 次缺页） | 20.604（26 次） |
| 同一个计划、一块复用的 scratch | 2.871 | 9.710 | 27.496 | 18.903 |
| 没有作用域，mimalloc purge_delay = −1 | 2.855 | 9.672 | 27.505 | 18.901 |

- 计划相同以后，140000、400000 背靠背时没有差别。10⁶ 还慢 8.5–9 %：mimalloc 默认 10 ms 后把释放的内存交还 OS（purge），一次乘积
  27 ms，所以每次调用都重新缺页 60 MB（30 个 2 MiB 页，内核清零）。关掉 purge 就和作用域一样。A/B 计时程序里 140000–400000 的
  2–4 % 也是这个（调用之间隔着别的用例，purge 已经发生）。
- 这是分配器的策略（值不在作用域里时"按报价借、用完即还"，契约 08），不是计划；这次没改。可选的做法见报告（比如 purge 的延迟
  不短于一次调用，或者给没有作用域的大调用一个线程本地、有上限的 scratch 缓存），要主人定。

### 1.2 小值（`pilot_ab.cpp`：2026-11-06 试点的语句，n = 1 .. 128，无作用域和作用域）

两次运行，没有一行到 3 % 的线。按语句的几何平均（新 / 旧）：c = a + b 1.000 / 0.999，c = a * b 0.986 / 0.985，acc += a 1.000 /
1.000，acc = (acc x + y) % m 0.993 / 0.983，add(c, a, b) 0.997 / 0.998，mul(c, a, b) 0.989 / 0.973；全部 0.993 / 0.991。
`acc = (acc x + y) % m` 从 16 limb 起无作用域 0.92–0.97（标 FASTER：要帧的除法不再先失败）。最大的 1.045（n 2 的取余，t 0.53，
噪声）。

## 2. A：失败和泄漏

- **泄漏：** `target()`（Integer）和 `prepare()`（Ball）新分配的结果块，在随后的调用抛 `std::bad_alloc` 时没人释放（scratch_new
  失败、`resource_failed`；divrem 第二块分配失败时第一块也漏）。现在由 `fresh_guard` 管着，提交时才交出去。
- **门禁的办法：** `cxx::counters().fail_after = n` 让第 n 次块或 scratch 分配抛异常；checked 构建（含 ASan）记释放的块数
  （`freed`），门禁比较抛出前后的活块数。LeakSanitizer 看不见 mimalloc 的块（mimalloc 自己 mmap，`MI_TRACK_ASAN` 只下毒），
  所以 asan 门禁靠这个计数报告泄漏（§7 的变异）。native 的释放路径不加指令，那里只核对目标不变。
- **Ball 的例外：** ball 层跑两次 fp 函数的那些（`run_estimated`：fn_call、atan2、pow、root）第一次成功写了 z、第二次报
  insufficient 时，`z` 已经变了（ball/elem.hpp 说状态时 z 不动，这里不成立）。目标是 Ball 自己的块、调用又抛了异常时，C++ 层
  把它设成 [0 ± ∞]（精度不变）。门禁里 95 次抛出中有 4 次是这样。基本运算只调一次 fp 运算，失败时 z 不动，目标保持原值。
- **状态：** `resource_failed` 仍然一律抛 `std::bad_alloc`，丢掉状态的 code（insufficient：报价比允许的大；unsupported：超出
  乘积等的上限）、subject（memory_bytes、size_limit…）、value（上限编号，例如 radix 的 201–203、NTT48 的 101）、needed、limit。

## 3. B：ball 层的预备形式

- 形状：基本运算 `ball::prepared {detail::plan q; int64_t need;}`，`add_prepare` … `sqrt_prepare`，执行是带 `const prepared &`
  的同名重载；函数、atan2、pow、root 是 `ball::fn_prepared {need, p, tb, rtop, R, how, f}`，`fn_prepare` / `atan2_prepare` /
  `pow_prepare` / `root_prepare` 和对应的执行重载；常数是 `constant_prepare(c, p, series_limits, constant_plan &)` 和
  `constant_value(e, z, plan)`（不失败）。原来的 `X_need` 和 `X` 签名、结果都不变。
- 逐位相同：ball_gate 的 26540 个用例、ball_elem_gate 的 8721 个用例（含常数：区域的余量和不设上限两种）都用预备形式再算一次，
  need、状态、中点、指数、半径一致。
- 原来的 fn_need / fn_call / atan2* / pow* / root* 现在由共用的 always_inline 半段组成；机器码变了（§4.3、§8）。

## 4. 速度：层、过程式、运算符（`ball_ab.cpp`，`ball_table.md` 全表；`layer_ab.cpp`）

### 4.1 Ball（k = 1、2、4、16 limb，p = 64 k；精确输入、末 8 位的半径；ns，旧 → 新（两次的新 / 旧））

| | 层（一次调用） | 层的 need + 调用 | 过程式（目标有余量） | 过程式（新值） | 运算符 r = a op b | 复合 x = a; x op= b |
|---|---|---|---|---|---|---|
| mul k1 精确 | 13.5 → 13.8 (1.00 / 1.03) | 17.6 → 17.7 | 19.7 → 17.8 (0.90 / 0.91) | 24.6 → 21.1 | 34.6 → 18.2 (0.51 / 0.53) | 38.7 → 25.5 |
| mul k1 半径 | 19.2 → 19.4 | 25.8 → 25.9 | 27.8 → 24.0 (0.86 / 0.87) | 32.6 → 31.9 | 45.5 → 24.7 (0.54 / 0.56) | 47.8 → 36.4 |
| mul k4 半径 | 26.5 → 26.4 | 32.0 → 32.1 | 34.6 → 33.6 | 39.3 → 41.8 (1.06 / 1.07) | 48.5 → 33.6 (0.69 / 0.70) | 52.9 → 45.0 |
| div k1 半径 | 40.4 → 40.4 | 51.1 → 51.1 | 52.8 → 43.0 (0.82 / 0.82) | 57.0 → 48.4 | 66.0 → 43.8 (0.66 / 0.67) | 70.2 → 52.7 |
| div k16 精确 | 138.8 → 139.3 | 140.1 → 141.5 | 143.1 → 143.1 | 147.6 → 151.1 | 157.8 → 142.6 (0.90) | 163.5 → 157.8 |
| sqrt k1 半径 | 27.9 → 27.9 | 35.2 → 35.2 | 36.4 → 32.0 (0.88) | 52.7 → 36.3 (0.69) | 59.3 → 43.4 (0.73) | |
| atan k1 精确 | 108.1 → 107.8 | 121.0 → 121.3 | 124.4 → 115.1 (0.92) | 131.1 → 118.0 | 143.6 → 146.8 | |
| exp k1 精确 | 91.6 → 92.0 | 98.6 → 98.2 | 100.8 → 100.2 | 110.3 → 107.8 | 118.8 → 115.4 | |
| sin k1 半径 | 200.9 → 200.8 | 221.1 → 221.1 | 222.3 → 210.2 (0.95) | 229.2 → 217.3 | 238.6 → 227.0 | |
| log k1 半径 | 172.5 → 172.4 | 203.3 → 202.6 | 205.2 → 181.4 (0.89) | 212.5 → 186.1 | 222.3 → 195.3 (0.88) | |
| atan k16 精确 | 947.3 → 924.4 | 947.0 → 934.9 | 953.6 → 927.5 | 962.9 → 933.9 | 978.0 → 958.5 | |

- **层**本身新旧一样（基本运算的头文件内联没动；函数的一次调用 ±1 %）。
- **过程式**（目标有余量）：一次计划，0.82–1.00；现在 ≈ 层 + 3–7 ns（mul k1 精确 17.8 对 13.8：两次 `view()`、选块、`run` 读一次
  线程本地指针和 lambda、`finish`；带半径 k4 7 ns）。
- **运算符**（乘、除）：代理以后 ≈ 过程式（mul k1 精确 18.2 对 17.8；以前 34.6），0.51–0.90。函数的运算符（`r = exp(a)`）
  返回新值，总有一次分配，≈"过程式（新值）"。
- **复合 / 别名：** 目标是操作数，ball 层要求结果和输入不重叠，只能新分配一块：`x op= b` 比 `r = a op b` 多 4–12 ns（含 x = a 的
  一次拷贝，约 1 ns；mul k1 精确 25.5 对 18.2，div k1 半径 52.7 对 43.8）。以前（`a = a op b`）也是一次新块，所以新旧都是 0.64–0.93。
- **标出的一行：** `mul k4 radius fresh`（新值）两次 1.065 / 1.07（39.3 → 41.8 ns），同一形状的过程式（有余量）0.97、运算符 0.70。
  别的半径用例的"新值"减"有余量"从约 4.5 ns 变成 5–8 ns，精确输入反而变小；分配和释放路径没变（`block_new`、`fresh_guard` 多
  一个比较）。没查清，列在报告里。

### 4.2 Integer 的小值：见 §1.2。

### 4.3 层原有的调用（`layer_ab.cpp`：fn_call 的 atan、tanh、atanh、exp、sin，atan2，pow；k 1、4、16；精确、末 8 位、宽半径）

- 第一版（66dc028c，`ab/layer1`）：**atan2 慢 3–11 %，pow 2–4 %**（标 SLOWER），fn_call 的函数 ±1 %。bh（§8 第一遍）同样：batan2
  1.02–1.06，bpow 1.01–1.025。原因：预备形式让 atan2 / pow / root 的执行半段各有两个入口，编译器就把 `run_estimated` 留成一份
  不内联的副本（5b22b108 里它们都内联，只有 fn_call 的那份在外面，451 B）。
- 修正（b939bcc5）：`run_estimated_inline`（同一函数体，always_inline）给 atan2、pow、root 用，fn_call 仍用外面那份。之后两次
  （`ab/layer2`、`ab/layer3`）：atan2 1.002 / 0.985，pow 1.007 / 1.005，全部 1.005 / 0.999，没有一行标 SLOWER。

## 5. 门禁

- **cxx_boundary_gate**（新，-fexceptions；native 0.16 s，asan 0.36 s）：
  - 无作用域的帧：mul、sqr、divrem、div、rem、sqrt、gcd、to_string、from_string 的 203 个形状，跨过每个运算的不要帧范围：api 的一次
    调用在没有余量的 exec 上成功的形状不取 scratch，其余恰好一次、字节等于该运算不设上限的查询报价；值等于作用域里的；checked 构建
    里该运算自己的查询在要帧时恰好一次、不要帧时零次（C++ 层的不要帧判断和计划层的一致）。
  - 计划：乘积 140000、400000、10⁶ 和平方 10⁶ 无作用域时的 scratch 是第一选择的报价，它的描述（算法、素数、位数、变换、列、宽度、
    帧）和 1 GiB 区域的余量给出的计划相同，最小一级是另一个计划。
  - 抛出：Integer 和 Ball 每个运算的每次分配轮流失败（目标为共享的零、或有余量；有无作用域）：95 次抛出，目标不变（Ball 先写了
    自己块的是 [0 ± ∞]），checked / asan 里没有块活下来。
- **ball_gate、ball_elem_gate：** 每个用例再用预备形式算一次（§3）。ball_elem_gate 3.92 s（以前 3.90 s，上限 5 s）。
- **cxx_ball_gate：** 运算符（代理、复合、别名、临时量、右值、`auto` 代理）和过程式逐位相同、精度相同，800 个用例；c 有余量时
  `c = a op b` 不分配，构造一次分配，`a = a op b` 每次一块。
- **cxx_axioms_gate：** 环的公理经运算符（`r = a op b`、r 是 a 时 `r op= b`），精确和 p 2、64、300、1000。

## 6. 结果逐位相同（`ident.cpp`、`probe.sh`、`ident_outputs.txt`）

Integer 的每个运算（过程式、运算符、`a = a op b`、`a op= b`、`a = b op a`、`a = a op a`、临时量、即将销毁的操作数；0 .. 10⁶ limb，
文本 5 种进制）和 Ball 的每个运算（17 个函数、pow、root、atan2、常数到 2¹⁸ 位、mul_2exp、cmp、同样的运算符形式；p 2 .. 44800，
精确、末 8 位、宽半径），每个都在三种设置下：没有作用域、1 GiB 区域的作用域、2 MiB 区域的作用域（大的调用退回到堆）。
**11508 行，旧对新 0 行不同**（3c7ea9f1 和 66dc028c 都是；两边输出的 sha256 相同）；每个库里三种设置之间也没有一个用例不同。

## 7. 变异（`mutate.sh`，`mutate.txt`）

| 变异 | 门 | 结果 |
|---|---|---|
| 无（对照） | cxx_boundary_gate native、asan；ball_gate；ball_elem_gate；cxx_ball_gate | 0 个失败 |
| A：`run_planned` 一律走旧路（空帧，再按报价） | cxx_boundary_gate native | 4 个失败：三个乘积和一个平方的 scratch 是最小一级的报价 |
| A：同上 | cxx_boundary_gate checked | 20+ 个失败：每个要帧的形状自己的查询做了两次 |
| L1：integer.cpp 的 fresh_guard 不释放 | cxx_boundary_gate asan、checked | 20+ 个失败：mul、sqr、divrem、div、rem、sqrt、gcd、from_string、代理"1 个块活过了抛出" |
| L2：ball.cpp 的 fresh_guard 不释放 | cxx_boundary_gate asan | 11 个失败：Ball 的 mul、div、sqrt、exp、pow、root、atan2、constant |
| B1：`mul_prepare` 用 p − 1 规划 | ball_gate（编译时用变异的头文件） | 3 个失败：预备形式和 need + 调用不同 |
| B2：`fn_prepare` 的估计高 64 位 | ball_elem_gate | 20+ 个失败 |
| C：`eval` 不设精度 | cxx_ball_gate | 20+ 个失败：精度规则和运算符用例 |

第一次跑时门禁的抛出用例共用一个目标，第一个运算完成后目标就有了余量，后面的运算不再新分配块，L2 只抓到 mul 和 constant；
改成每个运算一个新目标以后是上表（596387f1）。

## 8. bh（ballbench，`bh_run.sh`）

- ballbench（harness v4-ballbench-4，只跑 v4 的行，hot，CPU 3 锁频 4.55 GHz，四种布局，三个半径切片：0 精确、8 末 8 位、−32 宽），
  R3 改了机器码的 20 个方法（17 个函数、bpow、batan2、broot7；badd、bmul、bdiv、bsqrt 是头文件里的内联，没变），k 1 .. 64（层的固定
  开销在这里；更大的 k 是 fp 内核，没变）。旧库记为 **v4-1111r2**（5b22b108），新库 **v4-1111r3**（66dc028c，第一遍）、
  **v4-1111r3b**（3c7ea9f1，修正后，第二遍）；每个方法新旧交替。81 个运行：80 个卫生通过，1 个（basin v4-1111r3，计时 CPU 上开始时
  有 19 % 的进程）标 +invalid 并重测（`bh_runs.txt`）。
- `bh cmp OP:libsbn:NEW/OP:libsbn:v4-1111r2 --modes hot --bands 1-2,3-8,9-16,17-64`（CROSS：不同运行，没有 A/A 带），全表 `bh_cmp.txt`：
  - 第一遍（v4-1111r3）：宽半径上 batan 1.05、batan2 1.05–1.06、bpow 1.025、btanh / batanh 1.02；精确和末 8 位多数 ±1 %，batan2
    1.01–1.03、bpow 1.005–1.02。由此查出 §4.3 的不内联。
  - 第二遍（v4-1111r3b）：60 行 × 4 个带在 0.970–1.028 之间；batan2 0.999–1.009，batan 宽 1.007。剩下偏离 1 % 以上的：bpow
    1.015–1.024（k ≤ 16）、btanh / batanh 宽 1.013–1.021、batanh 末 8 位 k 1–2 1.028、bacosh 宽 0.970–0.978（快）。配对随机布局的
    A/B（§4.3）里同样的函数 pow 1.005 / 1.007、tanh 1.001 / 0.996、atanh 1.002 / 0.995，在方法的分辨率以内；bh 这里每边四个布局、
    不配对，±2 % 的布局差别在两遍里同向出现。
- 页面（第二遍，新 ÷ 旧，四个带）：
  - batan2：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22batan2%3Alibsbn%3Av4-1111r3b%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22batan2%3Alibsbn%3Av4-1111r2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D
  - bpow：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22bpow%3Alibsbn%3Av4-1111r3b%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22bpow%3Alibsbn%3Av4-1111r2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D
  - btanh：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22btanh%3Alibsbn%3Av4-1111r3b%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22btanh%3Alibsbn%3Av4-1111r2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D
  - bexp：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22bexp%3Alibsbn%3Av4-1111r3b%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22bexp%3Alibsbn%3Av4-1111r2%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C2%5D%2C%5B3%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D
  - 其余 16 个方法的链接在 `bh_cmp.txt` 末尾。
- 计时程序（两边的 ballbench.L1 .. L4）跑完即删。

## 9. 给契约 08 的提议（只是文字，契约没改）

- **"结果内存"，替换"没装作用域时，调用先在空帧上跑……用完即还。"：** 没装作用域时，形状不要帧的运算（运算自己的判断：S 层
  乘积，word / school / hensel 除法，到 sqrt_small_max 的开方，HGCD 以下的 gcd，小的文本转换）在空帧上调一次调用，不分配；要帧的
  用运算自己的查询、不设内存上限（第一选择，也就是作用域里内存够时跑的计划）规划一次，按计划的 frame_bytes 从 mimalloc 借一次
  临时空间，执行，用完即还。没有先失败再重来的调用，计划只做一次。Ball 的运算（ball 层调 fp 层的一次调用）暂时仍是先在空帧上
  调、不够时按状态里的报价借。
- **"求值"，加一条：** Ball 同 Integer：两个左值的 +、−、×、÷ 返回一层的代理，赋给已有对象时走过程式接口 op(c, a, b, p)（p 按
  "Ball 的精度"的运算符规则），构造时按 need 一次分配；复合赋值 a op= b 就是 op(a, a, b, p)；即将销毁的操作数接收结果。ball 层
  要求结果和输入不重叠，所以目标是操作数时（a op= b、a = a op b）总要新分配一块；即将销毁的值取负原地做。
- **"失败"，加一条：** 资源失败抛 std::bad_alloc，状态（code、subject、上限编号、needed、limit）不随异常传出（需要时再加一个从
  bad_alloc 派生、带 status 的类型）。抛出时调用新分配的结果块都释放；目标保持原值，例外：Ball 的函数（初等函数、atan2、pow、
  root）若已在目标自己的块里写过（ball 层两次运行中的第一次），目标变成 [0 ± ∞]，精度不变。
- **"检查"，加一条：** 没有作用域时，不要帧的形状不取 scratch，要帧的恰好一次、字节等于该运算不设上限的查询报价，计划和作用域里
  相同；每次分配失败都不泄漏块（checked 构建统计释放）。
- **"成本预算"，加一条：** 没有作用域的大调用和作用域里跑同一个计划；scratch 每次新借，mimalloc 的 purge（10 ms）让 10⁶ limb 的
  乘积每次重新缺页、多 8–9 %。

## 10. 没做的、看到的

- **没有作用域时的大调用每次重新缺页**（§1.1）：分配器策略，留给主人。
- **作用域里区域不够时**仍是旧路（先在区域上失败，再按最小一级的报价走堆，`run`）：这次只改了没有作用域的情形。
- **Ball 没有作用域时仍"先失败再按报价"**：ball 层调 fp 层的一次调用，fp 层只报最小一级的报价；一般的做法（报价同时带最小和
  第一选择）是以后的一包。
- **ball 层的契约缺口：** `run_estimated` 第二次失败时 z 已经写了第一次的结果（§2）；要么头文件改说法，要么第二次先在别处算。
- **from_string 在 16–64 limb** 无作用域仍比作用域慢 12–19 %：parse_query 每次建 digit plan、算帧；作用域里的一次调用走 64 KiB 的
  余量捷径不算报价。
- **函数的运算符**（`exp(a)` 等）总是返回新值（一次分配）；只有 +、−、×、÷ 有代理。
- **C++ 的 `cmp`** 每次用 `std::vector` 分配差的空间。
- **Ball 的"新值"在带半径的乘法上慢 2.5 ns**（§4.1），没查清。
- 以前就有的：`stack_extended` 的 gamma（519248 B 对声明的 491520 B），R3 没动。

## 11. 门禁、提交、文件

- `tools/build.py check`（b939bcc5）：native、checked、asan 各 97 个门全过（R2 的 96 个加 cxx_boundary_gate）；`extended` native：29 个
  里 28 个通过，stack_extended 失败（gamma 519248 B，n = 724 > 491520），和 R2 一样，整层 525.1 s（上限 600 s；596387f1 上 523.9 s）。
- 提交（`refactor`）：7e125cf6（B：ball 层的预备形式和它们的门），76bff20e（A：没有作用域的计划、泄漏、Ball 包装用预备形式、
  cxx_boundary_gate），b3282dfd（C：Ball 的代理、复合、右值），596387f1（D：门禁的抛出用例每个运算一个新目标），b939bcc5
  （B：atan2 / pow / root 重新内联 run_estimated），本目录所在的提交（文档和这个目录）。
- 文件：src/cxx/{scope.hpp,block.hpp,integer.cpp,ball.hpp,ball.cpp}，src/ball/{ball.hpp,elem.hpp,elem.cpp}，
  tests/gate/{cxx_boundary_gate,cxx_ball_gate,cxx_axioms_gate,ball_gate,ball_elem_gate}.cpp，config/tests.json，
  docs/audit/abort-points.md，docs/design/cpp-wrappers.md（§12）。
- 这个目录：`plans.cpp`（计划的调查）、`scope_ab.cpp`、`pilot_ab.cpp`、`ball_ab.cpp`、`layer_ab.cpp`（计时程序）、`ab_run.py`、
  `summarize.py`、`gap_probe.cpp`、`ident.cpp`、`probe.sh`、`mutate.sh`、`bh_run.sh`；输出 `plans.txt`、`scope_table.md`、`ball_table.md`、
  `gap_probe.txt`、`ident_outputs.txt`、`mutate.txt`、`bh_runs.txt`、`bh_cmp.txt`、`ab/`（每组的原始输出、种子、锁频、quiet、report.md）。

## 12. R3b：注入器只在 checked 构建里；`mul k4 radius fresh` 那一行（2026-11-11）

- **提交（`refactor`）：** bfe18b26（A：`fail_after` 只在 checked 构建）、9942a430（B：分配计数不用加锁指令、`run()` 的第一次调用
  直接初始化状态、`scratch_new` 不内联）、本节所在的提交（记录）。
- **库：** 旧 = 5b22b108（`git archive` 的树在 build/scratch 里构建，归档 7d2d7268）；R3 = a2f39fcb（归档 3c7ea9f1，就是 §4–§8 测的那个）；
  中间版 d8ce9e54（R3 + A + 计数不加锁）、65692125（再加 `run()`；它的 ball.cpp.o 和最终版逐字节相同）；最终 21ade909（9942a430）。
  二进制、scratch 树测完都删了，只留身份（各组的 `arms.json`）。
- **计时：** 同 §4：`ab_run.py`，配对随机布局、5 轮，CPU 3 锁在 4.55 GHz，计时程序按臂对着自己那棵树编译；一行偏离 ≥ 3 % 且
  |t| ≥ 2.78 才标。新计时程序 `r3b_ab.cpp`：mul、div × k 1、2、4、16 × 精确、末 8 位的半径 × 四种写法：proc（`mul(r, a, b, p)`，
  目标有余量）、fresh（`Ball t; mul(t, a, b, p)`：§4 标出的那一列）、newval（`Ball t = a * b`：简报说的"新值"）、oper（`r = a * b`，
  目标有余量）；`r3b_ab 0 CASE ITERS` 只跑一个用例（perf、栈扫描用）。

### 12.1 甲：`fail_after` 只在 checked 构建里

- `alloc_counters::fail_after` 只在 `SBN4_CHECKED` 下有（sanitizer 变体都是 checked 构建）；native 的 `injected_failure()` 是空函数。
  cxx_boundary_gate 的抛出用例只在 checked、asan 里跑（95 次抛出，和 R3 一样），native 跳过并打印
  `throw cases skipped (native: the fault injector alloc_counters::fail_after exists in checked builds only)`。
- **证明**（`native_alloc.py`：每个修订的 src/cxx/integer.cpp 用 native 库的同一条命令编译，比较 `block_new`、`scratch_new` 的指令和
  重定位，地址去掉）。`native_alloc_bfe18b26.txt`：`block_new` 和 5b22b108 的**逐条相同**；`scratch_new` 比 5b22b108 只多 R3 的
  `scratch_bytes`（一条 `lock addq`）；`g_counters` 32 B（4 个计数），没有一条重定位指向 `fail_after`（偏移 32，`.bss+0x1c`）。
  a2f39fcb 有 4 条。`native_alloc_9942a430.txt`（乙改了计数以后）：`block_new` = 5b22b108 的去掉 `lock` 前缀，`scratch_new` =
  5b22b108 的去掉 `lock` 再加不加锁的 `scratch_bytes`，仍然没有 `fail_after`。
- **丢掉的 native 覆盖：** native 以前也跑这 95 次抛出，只核对目标不变（native 不计释放，本来就不查泄漏）。现在这部分只在 checked、
  asan 里跑（同一份源码，`-DSBN4_CHECKED=1`）；native 编译出来的抛出路径（`fresh_guard`、Ball 写过自己块以后的 [0 ± ∞]）不再有门禁
  直接跑。别的门不用 `fail_after`。
- **顺带看到的：** R3 的那次读让 native 的 `scratch_new` 留在外面（一个副本，14 处 `call`）；去掉读以后它内联回 14 个调用点
  （5b22b108 也是内联的），而 4 limb 的 Integer 乘积因此慢了 3.4–4.7 %（§12.2 末）。所以乙给它加了 `[[gnu::noinline]]`：函数体就是
  上面证明的那个，调用点和 R3 一样。

### 12.2 乙：`Ball t; mul(t, a, b, p)`，k = 4，带半径

**原因。** 两个，都在 src/cxx。(1) `block_new` 用 `fetch_add(1, relaxed)` 计块，x86 上是 `lock incq`：加锁的读改写要等它前面的所有指令
退休、store 缓冲排空才执行。R3 的预备形式（`ball::mul_prepare`）在按 need 分配块**之前**就算好结果的半径（double-double 的乘加链），
于是这条链的延迟整段落在新值路径上；R3 以前 `mul_need` 不算半径（编译器删掉了），半径在分配之后的 `ball::mul` 里和乘法重叠。目标有
余量时不分配、没有锁，所以 proc 一列不受影响，精确输入没有长链也不受影响。证据（`lock_probe.txt`，默认布局，时钟没锁）：只去掉锁
（r3-nolock）这一行 37.5 → 34.4 ns（旧 35.6），旧库去掉锁 35.3（不变）；锁保留、先 `mul_need` 分配再 `mul_prepare`（r3-early，规划两次，
只是探针）新值比有余量多 2.7 ns（旧 4.1，R3 6.9）；perf：R3 新值 191.7 周期对旧 179.8，指令反而少（715 对 780），去掉锁 173.4。
(2) `run()` 先声明 `status st{}`、在两个分支里各赋值一次：内联的调用被生成两份，状态再用 8、4、2、1 字节、奇数偏移的 mov 拷进 `st`；
进程的栈对齐（ASLR，16 字节一档）四档里有一档，那条 8 字节读跨 64 字节缓存行、又紧跟在它要读的 store 之后，这样的进程里 k = 2 那一行
慢 15 %。IBS（`ibs_r3b_lock.txt`，d8ce9e54，栈偏移 48）：`DcMisAcc` 的样本落在 `movq 0x9(%rsp)`（8 个）、`vmovups %xmm0,0xa(%rsp)`
（8 个，`ok_status()` 的清零）、`vmovups 0xc8(%rsp)`（3 个，预备计划的 `rad`）；其他三档 0–4 个。关 ASLR 逐档移栈（`lock_probe.txt` 第 3 节，
k = 2）：R3 在 2 档 38.5、其余 32.2–32.6；只去掉锁 2 档 34.9–35.2、其余 30.3–30.5；只改 `run()`（r3-direct）各档 31.4–31.6（平，但锁还在）；
最终版 29.7–30.1；旧库 29.5–30.1。

**修正（9942a430，都在 src/cxx）：** 计数（blocks、scratch、scratch_bytes、freed）改成 relaxed 的 load 加 store，不用加锁指令：单线程
精确（门禁都是单线程），多个线程同时分配可能少计（block.hpp、integer.cpp 的注释写明）；`run()` 的第一次调用只有一处、返回的状态直接
初始化 `st`（Ball 的 `cxx::mul` 0x74e → 0x58f 字节，内联的调用只剩一份）；`scratch_new` 不内联（见 §12.1 末）。值不变（§12.3）。

**对 5b22b108（新 / 旧，每次运行 5 轮配对比的中位数）：**

| 行 | R3（§4） | 只去掉锁 d8ce9e54 | 最终版 |
|---|---|---|---|
| mul k4 radius fresh（ball_ab） | 1.064 / 1.065 | 0.993 / 0.989 | **0.960 / 0.973** |
| mul k4 radius fresh（r3b_ab） | | 1.063 / 0.987 | **0.974 / 0.970 / 0.949** |
| mul k2 radius fresh（ball_ab） | 1.027 / 1.034 | 1.051 / 1.036（标 SLOWER，t 10.9） | 1.009 / 1.011 |
| mul k2 radius fresh（r3b_ab） | | 1.040 / 1.016 | 1.007 / 0.999 / 0.984 |
| 全部用例（ball_ab / r3b_ab） | | | 0.932 / 0.929；0.817 / 0.807 / 0.810 |

- 最终版五次运行（ball_ab 两次、r3b_ab 三次；第三次 r3b_ab 用 21ade909，前四次用 65692125，两者的 ball.cpp.o 相同）**没有一行标 SLOWER**，
  也没有一行在两次里都过 3 %。偏离 ≥ 3 % 的只有 ball1 的 `div k4 radius layer` 1.061、`needcall` 1.050、`exp k16 radius layer` 1.033
  （t ≤ 1.7；层本身没动，ball2 里 0.94–0.99）。全表：`r3b_ball_table.md`（ball_ab 两次）、`r3b_table.md`（r3b_ab 三次）；只去掉锁的：
  `r3b_lock_ball_table.md`、`r3b_lock_table.md`。
- 邻近的行（k 1、2、4、16，精确和半径，fresh / newval / proc / oper）：fresh 一列 mul 0.78–1.01、div 0.83–0.99；newval（简报说的
  `Ball x = a * b`；R3 的 k = 4 半径在 `lock_probe.txt` 里 38.7 对旧 41.9 ns，本来就不慢）mul 0.60–0.86、div 0.77–0.95；proc mul 0.82–0.94（R3 0.86–1.00：`run()` 的状态不再拷贝）；
  oper 0.49–0.91。
- **只看乙的效果**（R3 → 最终版，r3b_ab，`ab/r3b_fix`）：这一行 0.888，k = 2 0.918，k = 1 0.950，全部 0.966，没有一行变慢；只去掉锁
  （`ab/r3b_lock_fix`）这一行 0.906。

**Integer（pilot_ab，2026-11-06 的语句，1 .. 128 limb），损失有没有搬家：**

- 第一版（65692125，`scratch_new` 内联）对 R3（`ab/r3b_inl_pilotfix1`、`2`）：`c = a * b`、`mul(c, a, b)` 在 n = 4（有无作用域）
  1.033–1.071，两次都标 SLOWER（12.0 → 12.4 ns）。逐步拆开（`ab/r3b_attr_*`，各一次）：R3 → 甲 1.034–1.047（标），甲 → 去锁
  0.997–1.001，去锁 → `run()` 0.995–1.000，R3 → 甲 + `scratch_new` 不内联 0.999–1.001。是甲让 `scratch_new` 内联到了 Integer 的
  `mul` 里（见 §12.1）。
- 最终版对 R3（`ab/r3b_pilotfix1`、`2`）：没有一行标；全部 0.989 / 1.002；n = 4 的乘积 1.013–1.020（两次，3 % 线以下）。
- 最终版对 5b22b108（`ab/r3b_pilot1` .. `4`）：没有一行标；全部 1.003 / 1.001 / 0.996 / 0.996。第二次里 n = 16 的乘积 1.15–1.30（t 2.4，
  没标：新臂 5 个布局里 3 个 50–57 ns、2 个 44 ns），第三、四次 1.003–1.017，没有留下来。§1.2 里 R3 对旧的家族比（`c = a * b` 0.986 /
  0.985 等）和今天的（1.009–1.012）差 1–2 %，两边今天对 R3 的直接比较是 1.00 左右：会话之间的漂移。

### 12.3 结果逐位相同

`probe.sh`（ident.cpp：Integer、Ball 的过程式、运算符、别名、临时量；没有作用域、1 GiB、2 MiB 作用域），旧 = a2f39fcb（归档 3c7ea9f1），
新 = 9942a430：**11508 行，0 行不同**，两边输出的 sha256 都是 c12b9723…，和 §6 相同（`r3b_ident.txt`）。

### 12.4 门禁

`tools/build.py check` 在 9942a430 上（`r3b_check.txt`）：native、checked、asan **各 97 个门全过**。cxx_boundary_gate：native 207 个用例、
抛出用例跳过（0.16 s）；checked 207 个用例 + 95 次抛出（0.16 s）；asan 同上（0.36 s）。ball_elem_gate native 3.92 s（上限 5 s，和 R3 一样）。

### 12.5 文件和命令

- 新的脚本：`r3b_ab.cpp`（计时程序）、`native_alloc.py`（§12.1 的证明：`flock … taskset -c 2-5 python3 -B native_alloc.py REV`）、
  `lock_probe.py`（§12.2 的变体、perf、栈扫描：`flock … taskset -c 2-5 python3 -B lock_probe.py OLD_TREE OLD.a R3_TREE R3.a OUT`）；
  `summarize.py` 加了 `r3b` 模式。
- 输出：`native_alloc_bfe18b26.txt`、`native_alloc_9942a430.txt`、`lock_probe.txt`、`lock_probe_raw.json`、`ibs_r3b_lock.txt`、
  `r3b_ident.txt`、`r3b_ball_table.md`、`r3b_table.md`、`r3b_lock_ball_table.md`、`r3b_lock_table.md`；`ab/r3b_*`（最终版：ball1、ball2、
  mul1 .. mul3、fix、pilot1 .. pilot4、pilotfix1、2）、`ab/r3b_lock_*`（只去掉锁）、`ab/r3b_inl_*`（`scratch_new` 内联时的 pilot）、
  `ab/r3b_attr_*`（Integer 4 limb 乘积的逐步拆分）。
- A/B 命令同 §4，例如
  ```
  flock … taskset -c 2-5 python3 -B ab_run.py link build/ab/r3b_mul1 r3b_ab.cpp OLD_TREE OLD.a /home/dev/bigint/libsbn_v4 NEW.a
  python3 -B ab_run.py time build/ab/r3b_mul1 --cpus 3 --reps 7
  python3 -B summarize.py r3b ab/r3b_mul1 ab/r3b_mul2 ab/r3b_mul3 > r3b_table.md
  ```

### 12.6 留给监督 / 主人

- **计数不再是原子加：** 多线程同时分配可能少计。另一种做法是像 `fail_after` 一样只在 checked 构建里有计数（native 就没有进程状态，
  但 native 的门禁不再核对分配次数）。这次没这样做，因为会丢掉 native 的 cxx_integer_gate、cxx_ball_gate、cxx_boundary_gate 的计数核对。
- **`ball::prepared` 的布局：** `plan::rad`（16 B 的 `mag`）在偏移 8，C++ 层整块读它时 16 字节的读在四档栈对齐之一跨缓存行（IBS 看到
  3 个样本；最终版的栈扫描里看不出影响）。布局是 ball 层的（契约 05 "无填充"），没动。
- **`status` 的拷贝：** 1 字节的 code、1 字节填充、1 字节的 subject……让编译器拷贝时用奇数偏移。`status st{}; … st = f(…)` 的写法在
  src/cxx 以外没有查。
