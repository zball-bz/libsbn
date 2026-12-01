# 源码布局

状态：2026-11-03 起草并迁移（第 5 节的进度表）。L4 做了一半：`plan/fp.cpp` 2026-11-11 拆成 `plan/fp_*.cpp` 七个翻译单元（重构
R5），短除数内核进 `core/fp`、目录 `plan/fp/` 还没做（随 R4）。L8b（生成器搬进 `tools/<领域>/`）推迟。大文件拆成部分的规则：第 2.6 节。

主人 2026-11-03：
- "整理一下binary splitting的代码，让它的架构更合理；并且我们可以将低层（叶层）的抽象抽出，因为里面有AVX512的部分，所以理应也backend化。（不过这个东西支持AVX2之类显然比乘法要简单多了，逻辑几乎没变只是宽度和一些调教上需要有调整）"
- "是不是最好先给integer factorization建个subdirectory? 或者让我们将所有的number theoretic的kernel放在一个子subdirectory中？"
- "fp的入口和代码存放，我瞄了一眼感觉也有点困惑"
- "除此之外，特别是architecture-dependent的实现请帮我factor出来；然后你写清楚这份布局文档，之后做refactor。"

这份文档定下目标结构和规则，然后列出每处的迁移。迁移只改位置、名字和依赖方向，不改算法、调优和数值结果。

## 1. 现在的问题

**目标相关的代码到处都是。** 2026-11-03 盘点 `src/`：
- 约 70 个文件、6.5 万行含汇编、intrinsics、带指令的内联汇编或 ISA 专有内建函数，分布在 14 个目录里。
- 只有 `core/x86_64` 和 `fp/x86_64` 是按目标起名的目录。
- 其余混在可移植代码里：
  - u52、NTT48、radix 叶子整个家族都是 AVX-512；
  - gcd、bdiv、素数筛、约分、叶批、路线查表是在可移植文件里夹着几个 AVX-512 函数；
  - `odd.hpp`、`geometry.hpp` 里各有一句 `divq`；
  - team 里有 `mwaitx`、`pause`；
  - `fold.cpp`、`engine.cpp` 里用 `_addcarry_u64`。
- 要加一个目标（例如 AVX2），没法知道要补哪些东西。

**fp 让人困惑**（详见 4.2）：
- 两套同名入口在同一个命名空间里；
- 选路径的边界有四套；
- 内核不在 `core/` 下；
- 文件按技术代号命名，一个运算散在 3–5 个文件里；
- 生成的和手写的混在一起；
- `plan/fp.cpp` 一个文件 1897 行。

**层的方向有反的：**
- `plan/div.cpp`、`plan/sqrt.cpp`、`plan/radix_format.cpp` 包含 `api/fp.hpp`；`plan/fp.cpp` 包含 `api/mul.hpp`、`api/mulmid.hpp`。规划层反过来依赖接口层。
- NTT48 的内核放在 `plan/ntt48/`，PQ16、u52 的内核放在 `core/`。

**binary splitting：** `series/engine.cpp` 一个文件 2856 行，装着下面这些东西，叶层里还有 AVX-512：
- 值的运算、乘积槽位；
- 一次变换上的融合合并；
- 三种叶批、差分生成器；
- 约分的模拟、串行子树、fork 树、代价估计、有限链。

**数论代码挂在筛法名下：** 字的数论（模乘、Miller–Rabin、模开方、多项式求根）在 `sieve/word.hpp` 里；`series/cancel.cpp` 又各写了一份判素和模逆。违反契约 03 的"一种函数一份实现"。

## 2. 规则

### 2.1 层与依赖

自下而上：

| 层 | 目录 | 内容 |
|---|---|---|
| 基础 | `common/` | 状态、帧、检查、机器原语的可移植接口（`machine.hpp`） |
| 运行时 | `cpu/`、`team/`、`region/` | CPU 检查、团队、内存区域 |
| 内核 | `core/` | S、M、L 三级内核（契约 03），按家族分子目录；内核执行的计划值类型和内核放在一起 |
| 规划 | `plan/` | 规则、查询、计划值、内核之上的方法（Newton 等）、调优器 |
| 接口 | `api/` | 对外的头文件，每个运算一个 |
| 领域库 | `nt/`、`series/` | 数论、binary splitting |
| ball | `ball/` | 公开的实数：半径类型 `mag`、ball 运算（契约 04；2026-11-06 起） |
| 特殊函数、作业 | `special/`、`partitions/` | Bernoulli 数、Γ 族、ζ（`design/special-gamma.md`，2026-11-09 起）；p(n)。与 `ball` 同级（等级 8） |

依赖只能向下：
- `core` 不包含 `plan`、`api`、`nt`、`series`；
- `plan` 不包含 `api`、`series`；
- `nt` 只用 `common` 和 `core`；
- `series` 可以用 `nt`、`plan` 和 `api`；
- `api` 只被 `api`、`series`、`ball`、测试和基准包含；
- `ball` 在最上层，可以用以下各层（`tools/check_layout.py` 的等级 8）。

"一次调用"的分派（例如 `sbn4::mul` 里的小尺寸跳表、S 级尾调用）放在 `plan/` 的内联函数里，`api/` 只做一层内联转发。这样规划层自己要做乘积时，调的是规划层的函数，机器码与现在相同。

### 2.2 目标相关的代码

**目标** = 一组 ISA 加一个机器档案。现在唯一的目标是 `znver5`：
- `x86_64` 加 `avx512`；
- 机器档案 `znver5`（测出来的表）。

**ISA 目录**：

| 目录 | 允许的指令 |
|---|---|
| `x86_64/` | x86-64 加 BMI2、ADX、LZCNT（SSE2、VEX 编码的标量浮点可以）；不许 zmm、k 掩码、EVEX 专有指令 |
| `avx512/` | 构建组 `native` 的全集：AVX-512 F/CD/BW/DQ/VL，加 IFMA、VBMI、VBMI2、VPOPCNTDQ、VPCLMULQDQ |
| 以后 `avx2/` 等 | 新目标时再加 |

**规则：**
- 汇编文件（`.s`、`.S`）、intrinsics（`<immintrin.h>`）、带指令的内联汇编、ISA 专有内建函数（`_addcarry_u64`、`_mm_pause`、`__rdtsc` 等）、`[[gnu::target]]`，只许出现在 ISA 目录里。
- 可移植代码用：
  - 可移植的内建函数：`unsigned __int128`、`__builtin_ctzll`、`__builtin_popcountll`；
  - `common/machine.hpp` 的原语（pause、周期计数、浮点控制字、带进位加减、128/64 位除法）；
  - 家族的后端接口。
- 不含指令的编译器屏障 `asm("" : "+r"(x))` 不算目标相关，统一写成 `SBN4_OPAQUE(x)`（`common/machine.hpp`）。
- 可移植源码由编译器自动向量化成 AVX-512 的，算可移植。但按某个宽度排布的引擎（PQ16 的 8 道 double）算那个 ISA 的，整个放进 ISA 目录（4.4）。

**家族和后端：**
- 有目标相关部分的家族，目录下放：
  - `backend.hpp`：目标无关的声明，包括内核签名和宽度这类常数（例如差分生成器的道数 8、约分向量的 64 字节）；
  - 按目标选出的实现，在 `x86_64/`、`avx512/` 子目录里。
- 可移植部分只包含 `backend.hpp`。
- 宽度和调教参数是后端的常数，可移植代码不写死。将来 AVX2 的叶层只要换宽度和几个内核，主人说的"逻辑几乎没变"就落在这里。
- 后端放成头文件，由同一个翻译单元包含，所以这次搬家机器码不变。

**整个家族都依赖 AVX-512 的**（u52、NTT48、radix 叶子、fp 的 IFMA 引擎）：
- 可移植部分留在 `<家族>/`：接口、参数、几何、界、计划值类型；
- 内核整体放进 `<家族>/avx512/`。
- 没有这个后端的目标上，规划规则不选它（契约 03："规划规则按目标各有一份"）。

**构建表：**
- `config/sources.json` 每一项加 `"isa"`：`any`、`x86_64` 或 `avx512`。
- `config/toolchain.json` 的构建组写明目标的 ISA 集合和机器档案。
- 构建只编译目标 ISA 集合内的文件。

### 2.3 生成的代码和测出来的表

| 种类 | 放哪 | 例子 |
|---|---|---|
| 生成的代码 | 所属目录下的 `gen/` | `core/x86_64/gen/`、`core/fp/avx512/gen/` |
| 按机器档案测出来的规划表 | `src/gen/<档案>/` | `src/gen/znver5/tuning_default.hpp`、NTT48 规则、路线、PQ16 包络 |
| 由规格生成的数据 | `src/gen/` | `entries.hpp` |
| 生成器和它的全部输入 | `tools/<领域>/`，统一叫 `gen_<产物>.py` | `tools/fp/gen_inv_entry.py`，输入 `tools/fp/inputs/` |

构建前的 `--check` 和现在一样。

### 2.4 入口与命名

- 对外的名字只有 `api/` 里的一份。内部的同名实现放在别的命名空间：S 级 fp 内核叫 `sbn4::core::fp::mul`，接口仍是 `sbn4::fp::mul(exec, ...)`。
- `api/` 不用 `using` 把 `plan::` 的名字导进自己的命名空间：同一个函数只有一个名字。
- 文件按"运算_角色"命名（`inv_entry`、`inv_ifma`、`inv_chain`、`sqrt_block`），不用 qv、km、rsp、kit 这类代号。代号和算法的对应写在家族的头文件里。
- 每个运算的尺寸分级（哪个 k 走哪个文件）写在家族头文件开头的一张表里，不只写在汇编文件头。

### 2.5 检查

- **`tools/check_layout.py`**（`build.py check` 时运行，小于 1 s）：
  - 第 2.2 节的指令规则：ISA 目录外没有汇编和 intrinsics；`x86_64/` 里没有 zmm、k 掩码和 EVEX 专有指令；
  - 第 2.1 节的包含方向；
  - `sources.json` 的 `isa` 和目录一致。
- **`tools/same_code.py`**：比较两个库归档的机器码。
  - 每个对象文件按函数一个段（`-ffunction-sections`），比较全部 `.text.*` 段内容的多重集合。名字、路径、调试信息不算，重定位不在字节里。
  - 纯搬家的一步必须完全相同；不相同的函数逐个列出。
- 机器码有变化的一步（拆翻译单元改变了内联、换了内建函数），按受影响的运算做计时 A/B，见第 5 节。

### 2.6 大文件拆成部分

（2026-11-11 重构 R5 定下，`bench/runs/2026-11-11_split`。）
- **部分文件 `.inc`** 是恰好一个翻译单元的一部分：
  - 只在一处被包含：在它所属的文件里，就在原来那段代码的位置；
  - 名字是 `<文件>_<部分>.inc`，和所属文件在同一目录（`plan/mul.cpp` 的 `plan/mul_route.inc`）；
  - 开头一段注释写明所属的文件、在哪个命名空间里被包含、前后各是哪一部分（从 GNU MP 移植的部分先放原样的版权声明，紧跟着
    这段注释）。
  
  它不是头文件，不自己包含依赖，只用所属文件和前面的部分定义的东西。词法记号流和拆之前一样，所以 `same_code.py` 必须报相同。
  R5 这样拆的：`special/gamma.cpp`、`plan/gcd.cpp`、`series/harmonic.cpp`、`plan/ftrig.cpp`、`partitions/pn.cpp`、`plan/mul.cpp`（第 3 节）。
- **成为自己的翻译单元：** 一个部分要单独编译，必须同时有
  - 一个内部头文件，放各单元共用的东西：各单元内联编译的小函数，一处定义、别处调用的函数的声明；
  - 一次计时的 A/B（第 5 节），机器码不同的函数逐个列出大小。
  
  R5 只有 `plan/fp.cpp` 这样拆了（内部头文件 `plan/fp_parts.hpp`）：28 个函数的机器码变了，A/B 两次都没有一行过 3 %。另外六个
  文件试切或数过耦合以后留在一个单元里：一刀就会改热路径的代码（乘积的路线、HGCD 的递归），见 R5 记录的第 2 节。
- **现行禁令与演进方向（2026-11-30 更新）**：`.inc` 文本包含仅作为上述历史文件的遗留形式，**禁止在新代码或新重构中继续新增 `.inc` 片段**；拆分大文件一律采用独立 `.cpp` 翻译单元 + 内部头文件（热路径小函数放头文件 `inline`，配合 `bh` A/B 验证），现有 `.inc` 随模块重构逐步收敛。
- **规划中的新领域层**：后续新增的一元模多项式库 `poly/` 与通用分解库 `factor/`（见 `docs/design/factor.md`）位于 `plan/` 之上；同时 `core/mont/` 与 `nt/` 的定宽模环将逐步统一，避免跨层重复实现。
- **头文件**按段拆的时候（`plan/fexp_parts.hpp` 的四个部分头文件），每个部分包含前一个，旧路径按序包含全部：包含者看到的
  声明和顺序不变。
- 早于这条规则、不合它的两处：`team/x86_64/wait.inc`（team.cpp 在 ISA 目录里的部分，第 2.2 节，名字没有所属文件的前缀）和
  `core/u52/avx512/addsub_nc.inc`（从 v3 移植的宏模板，`interp.hpp` 用不同的宏包含它三次）。

## 3. 目标结构

```
src/
  common/                 check、frame、status、machine.hpp（机器原语的接口，含 SBN4_OPAQUE）
    x86_64/               machine.hpp：pause、rdtsc、MXCSR、addc/subb（ADX）、divq、has_monitorx（cpuid）
  cpu/                    cpu.hpp（目标需要的特性）
    x86_64/               cpu.cpp（cpuid；构建组 baseline）
  region/
  team/                   team.hpp、team.cpp（可移植部分）
    x86_64/               wait.inc（MONITORX/MWAITX 的空闲等待；team.cpp 在固定位置包含）
  core/
    word.hpp、div_word.hpp、div_school、div_short、bdiv、basecase.cpp
    x86_64/               标量汇编（不变）
      gen/                mulfull.hpp、mulhigh_l0.hpp（← src/gen/）
    u52/                  u52.hpp（← core/u52.hpp）、mparam.hpp、PORTS.json
      avx512/             其余全部（lane、mul、mul_small、mulhigh、mulmid*、canon、cvt、interp、addsub_nc.inc、u52.cpp）
                          + bdiv.cpp（bdiv 的 u52 链，← core/bdiv.cpp）
    pq16/                 pq16.hpp（← core/）、cost_model、kernels、numeric_domain、roots、root_bank、segcarry
      avx512/             pq16.cpp（← core/）、engine、ct、variable、mt
    gcd/                  head、jacobi、odd、rows.hpp、small.hpp
      avx512/             rows.cpp、small.cpp
    radix/                geometry、decimal、word_base、leaf.hpp（接口）、leaf_constants、leaf_limb、leaf_parse
      avx512/             leaf.cpp、leaf_bits、leaf_decimal、leaf_emit、leaf_serial、leaf_tree、decimal_tiny、decimal_words
      gen/                radix_recip10.hpp（← src/gen/）
    ntt48/                ← plan/ntt48/：geom、geometry_policy、coefficient_bound、build_contract、instances、
                          root_bank、PORTS.json，计划值类型 plan.hpp（← plan/ntt48.hpp 的 ntt48_limits、ntt48_plan）
      avx512/             arith、codec、col、emit、engine、flat、fuse、instance、rows、tables、tile、np4..np10.cpp
    fp/                   ← src/fp/
      format.hpp          fx、fxr、上限（命名空间 sbn4::fp，契约 04 的值类型）
      kernel.hpp          S 级内核 sbn4::core::fp::{add, sub, mul, sqr, div, inv, sqrt, rsqrt}、need/exact、
                          栈界（来自 gen/entries.hpp）、每个运算的分级表
      short.hpp/.cpp      短除数内核（← plan/fp_inv.cpp 的 fp_inv_short、plan/fp_km.cpp 的 fp_div_short）
      x86_64/             recip_1024.s（← recip_u1024.s）
        gen/              mul.S
      avx512/             addsub.S、div_km.cpp、inv_ifma.cpp（← inv_qv.cpp）、inv_sched.hpp、rsqrt_entry.S（← rsqrt.S）、
                          rsqrt_ifma.S（← rsqrt_qv.S）、sqrt_km.cpp、sqrt_block.cpp（← sqrt_qv.cpp）、
                          sqrt_block_digits.hpp（← sqrt_qv_blocks.hpp）、sqrt_fix.cpp（← sqrt.cpp）
        gen/              div_entry.S、inv_entry.S、inv_chain.S（← inv_engine.S）、ifma_kit.S（← qv_kit.S）、
                          rsqrt_mid.S（← rsqrt_rsp.S）、rsqrt_chain.S（← rsqrt_engine.S）、sqrt_entry.S
  plan/
    exec、slot、linear、fold、mul、mulmid、div、sqrt、residue、gcd、bdiv、radix*、spectrum、ntt48（查询）、tune、tuning
    gcd.cpp 和按序包含的同一翻译单元的部分（2026-11-11，R5）：gcd_recursion、gcd_engine（HGCD）、gcd_ext、gcd_jacobi.inc；
                          mul.cpp 和它的部分 mul_route（route_mul）、mul_ntt48（L 级）、mul_blocked.inc（分块的积）
    fexp、flog、ftrig、fhyp、fpow（fp 的初等函数）；fexp_parts.hpp（它们共用的部件，2026-11-11 拆成按序包含的 fexp_parts_run、
                          fexp_parts_bsplit、fexp_parts_tree、fexp_parts_chunks 四个头文件，自己留实数环的调用）；ftrig.cpp 和按序
                          包含的同一翻译单元的部分（R5）：ftrig_ring、ftrig_atan、ftrig_burst、ftrig_sct、ftrig_basis、ftrig_inverse.inc
    fp/                   ← plan/fp.cpp 按运算拆：route.cpp（查询、描述、一次调用）、mul.cpp、inv.cpp（Newton 阶梯）、
                          rsqrt.cpp（Newton、Halley）、km.cpp（div、sqrt 的 Karp–Markstein）、root.cpp（km_root、short_root）
                          2026-11-11（L4，R5）先在 plan/ 下拆成七个翻译单元：fp.cpp（路线 fp_route_method、路线表条目的
                          检查 fp_entry_runs、描述 fp_describe）、fp_mul、fp_inv（inv 的 Newton 阶梯、各阶梯共用的一级、
                          fp_inv_short）、fp_rsqrt（Newton、Halley）、fp_km（div、sqrt 的 Karp–Markstein，fp_div_short）、
                          fp_root（km_root、short_root）、fp_cbrt，共用内部头文件 fp_parts.hpp（第 2.6 节）；目录随 R4
    avx512/               route_lookup.hpp（← tuning.hpp 的向量查键）
  api/                    每个运算一个头文件；只做转发
  gen/                    entries.hpp
    znver5/               tuning_default、route_mul、pq16_envelope、pq16_fold、pq16_rest、ntt48_rule、ntt48_team_rule、
                          ntt48_loaded_rule
  nt/                     ← src/sieve/：word.hpp/.cpp、prime_sieve、poly_sieve、buckets；新的 factor.hpp/.cpp
    avx512/               presieve.hpp（← prime_sieve.cpp 的向量预筛）
    gen/                  sieve_wheel.hpp（← src/gen/）
  series/
    term.hpp、facts、catalog、merge.hpp（合并程序）、ops.hpp、plan、constant、chain.cpp、engine.hpp（引擎接口）
    engine/               internal.hpp、values.cpp、product.cpp、merge.cpp、serial.cpp、tree.cpp、account.cpp、limited.cpp
    leaf/                 values.hpp/.cpp、exact.hpp/.cpp、words.cpp、batch.cpp、diff.hpp/.cpp、backend.hpp
      avx512/             diff.hpp（8 道差分步进）
    cancel/               cancel.hpp/.cpp（查询、行、精确除法；判素和模逆用 nt）
      avx512/             vectors.cpp（指数向量的链、合并、展开）
    harmonic.cpp          和按序包含的同一翻译单元的部分（2026-11-11，R5）：harmonic_pair、harmonic_lcm、harmonic_leaf、
                          harmonic_merge、harmonic_fork、harmonic_chain.inc
  special/                bernoulli；gamma.cpp（数、运行的尺寸、反射、分派）和按序包含的同一翻译单元的部分（2026-11-11，R5）：
                          gamma_context、gamma_factorial、gamma_stirling、gamma_table、gamma_low、gamma_int.inc
  partitions/             cospi、hrr 之外：pn.cpp（数、整数、运行、查询）和按序包含的同一翻译单元的部分（R5）：pn_shared、pn_big、
                          pn_small.inc
tools/
  build.py、check_layout.py、same_code.py
  core/、fp/、plan/、nt/  各自的生成器（gen_*.py）和输入
```

## 4. 各处的迁移

### 4.1 nt（数论）

- `src/sieve/*` → `src/nt/`，命名空间 `sieve` → `nt`。
- 要改的地方：
  - 11 个文件的 include；
  - `config/sources.json` 的 3 条路径；
  - `tools/generate_sieve_wheel.py` 的输出路径和命名空间（→ `tools/nt/gen_sieve_wheel.py`，产物 `nt/gen/sieve_wheel.hpp`）；
  - `docs/design/sieve.md` 的路径。
- `prime_sieve.cpp` 的 AVX-512 预筛循环 → `nt/avx512/presieve.hpp`，同一翻译单元包含。
- `series/cancel.cpp` 自己的 `odd_prime`、`inverse_mod` 删掉，改调 `nt::is_prime`、`nt::invmod`。这一步机器码会变，按约分的运算计时。
- 新的 `nt/factor`：
  - 字以内的分解（试除、Miller–Rabin、带 Montgomery 的 Pollard–Brent ρ，到 128 位）；
  - B-光滑判定。
  
  这是 log(n) 生成器的第一步，不在这次搬家里。

### 4.2 fp

**入口：**
- S 级内核从 `sbn4::fp` 移到 `sbn4::core::fp`。`sbn4::fp` 里只剩接口（`api/fp.hpp`）和值类型（`core/fp/format.hpp`）。
- `api/fp.hpp` 去掉 `using plan::fp_*`。plan 的查询、执行函数只叫 `sbn4::plan::fp_*`。
- 选路径的规则集中写在 `api/fp.hpp` 开头的一张表里：
  - 内联到 `plan::fp_inline_max`；
  - 以上按路线表；
  - 短操作数按长度另走。
- 每个运算的 S 级内部分级写在 `core/fp/kernel.hpp` 的表里：

  | 运算 | 分级（limb） |
  |---|---|
  | inv | 标量 ≤ 17；IFMA 18–512 |
  | div | 标量 ≤ 21；Karp–Markstein 22 起 |
  | sqrt | 学校法 ≤ 54；Karp–Markstein 55–62；块根 63–512 |
  | rsqrt | ≤ 6 自己算；7–10 中段；11–512 IFMA |

**存放：**
- 按第 3 节的树搬，并按 ISA 分开。实测（扫寄存器和 EVEX 专有指令）：
  - 只有 `mul.S`、`recip_u1024.s` 是纯 x86-64 加 BMI2/ADX；
  - `addsub.S`、`div.S`、`inv.S` 用 zmm 或 k 掩码；
  - `rsqrt.S`、`sqrt.S`、`rsqrt_rsp.S` 用 EVEX 标量浮点（vrsqrt14sd 等）；
  - 其余是 IFMA。
  
  所以除那两个外都进 `avx512/`。
- 生成的 8 个进各自的 `gen/`；改名见第 3 节。
- 生成器 → `tools/fp/`。三个输入目录 `tools/fp_inv`、`tools/fp_qv`、`tools/fp_rsqrt` 并进 `tools/fp/inputs/`。
- `kernel.hpp` 拆成 `format.hpp`（值类型）和 `kernel.hpp`（S 级）。栈界的公式进 `spec/entries.json`，由 `gen_entries.py` 生成，头文件不再手写（契约 03"界作为数据"）。
- `plan/fp.cpp` 按运算拆成 `plan/fp/*.cpp`。拆开后跨文件的调用（div 的 Karp–Markstein 用 inv 的路线）可能改变内联，所以这一步要比较机器码，变了的话计时。
  - 2026-11-11（重构 R5）先在 `plan/` 下拆成 `plan/fp_*.cpp`（第 3 节）。28 个函数的机器码变了：`fp_route_method` 不再内联进阶梯和
    查询（`high_method` 243 → 42 B），跨文件的调用丢了编译器对被调函数的了解，一处定义、别处调用的函数也没有了内部链接时的
    特化（`km_spec_plan` 686 → 1002 B）。
  - 计时：七个运算 k 201–8000 的一次调用、查询加执行、单独的查询，共 103 行，测了两次，没有一行两次都过 3 %，按族
    0.980–1.005（`bench/runs/2026-11-11_split` 第 3、4 节）。目录 `plan/fp/` 和改名随 R4。
- `recip_u1024`（只给 sqrt 的块根用的 16 limb 倒数）和 inv 在同一级里是两份倒数。这次只搬家改名，在 `kernel.hpp` 里标出这一处待定，合并与否另行测量后定。

### 4.3 series（binary splitting）

**目标：** `engine.cpp` 按职责拆开；叶层成为独立的一层，有自己的后端；约分的向量运算也有后端。

| 新文件 | 内容（来自 engine.cpp 的段） |
|---|---|
| `engine/internal.hpp` | ctx、need 缓存、房间（leaf_room 之外）、层和约分游标的类型、值的小运算（trim、add_short、sub_short、strip_into，内联）、`positive_hyper`（内联），以及各文件之间调用的函数声明 |
| `engine/values.cpp` | add、copy、shifted_copy、store_result、top_bit、window_from |
| `engine/product.cpp` | 乘积槽位：operand_room、网格、sample_need、site、slots_of、product |
| `engine/merge.cpp` | operand_value、add_into、merge_fused（一次变换上的合并）、共享操作数（shared_of、merge_shared）、merge、one_merge、series_merge* |
| `engine/serial.cpp` | 串行子树：层（level_room、store_room、slots_at、batch_rooms、words_fit、levels_of）、约分的模拟和除（simulate、divide_by）、snode、serial_root（开差分表） |
| `engine/tree.cpp` | fork 树（split_point、fork_plan、best_ns、fork_part、top、tree、tree_body）、series_exact*、series_positive_hyper、series_auto_leaf、series_tree_ns |
| `engine/account.cpp` | 代价估计（line_at、product_ns、pass_ns、merge_ns、serial_ns、series_product_ns） |
| `engine/limited.cpp` | resident 后端、chain、series_truncate、series_limited*、series_value_* |
| `leaf/values.hpp` | product_word、leaf_words（每项都调，内联） |
| `leaf/values.cpp` | constant_limbs、twos_of、leaf_value、leaf_room、word_mac、series_words_fit |
| `leaf/words.cpp` | word_batch（正项 hyper 的字路径） |
| `leaf/exact.hpp`、`exact.cpp` | sint、wint、times_u128、part_plan、exact_out、word_group（头文件）；exact_constant、part_plan_of、exact_part、exact_batch |
| `leaf/diff.hpp`、`diff.cpp` | 差分生成器：常数和类型、tc_*、diff_lane、diff_out、diff_word（头文件）；系数、起表、diff_start、diff_open |
| `leaf/backend.hpp` | 叶层内核的接口；diff_fill1（一道，可移植） |
| `leaf/avx512/diff.hpp` | diff_step8（8 道） |
| `leaf/batch.cpp` | batch（逐项走通用合并，`words` 0、1） |
| `cancel/cancel.hpp`、`cancel.cpp` | 约分的查询、行、精确除法（判素和模逆用 nt） |
| `cancel/avx512/vectors.cpp` | cancel_chain、cancel_merge、cancel_any、cancel_expand（指数向量；目标提供的四个入口） |

- 标量的一道填充（diff_fill1）和补码运算（tc_*）改调 `machine::addc`、`machine::subb`（L2），算可移植。
- 拆成几个翻译单元后，叶批不再内联进 snode（每批一次调用，不是每项）；merge、product 本来就是大函数。
- 第一次拆完，单核 3·10^7 慢了 0.2–1 %：跨文件后没再内联的小函数（strip_into、add_into、operand_value、diff_out、series_positive_hyper）。改成内联或放到调用它的文件里之后，π 1.001、log 2 0.998、ζ(3) 0.999、Catalan 0.997、e 1.004（0.344 对 0.3427 s，6 对；剩下的落在代码布局的分辨率以下）。

### 4.4 core 的家族

- **u52**：`core/u52.hpp` → `core/u52/u52.hpp`（接口），`core/u52.cpp` 和其余头文件进 `core/u52/avx512/`，`mparam.hpp`、`PORTS.json` 留在 `core/u52/`。`core/bdiv.cpp` 里的 u52 链和 `bdiv_q_u52`、`bdiv_q_u52_many` 进 `core/u52/avx512/bdiv.cpp`，`bdiv.cpp` 留下 `bdiv_q_school`（L5）。
- **PQ16**：`core/pq16.hpp` → `core/pq16/pq16.hpp`（接口）。引擎按 8 道 double 排布（512 位），intrinsics 只在几处，但换到 AVX2 要改的是道宽和排布，不只是这几处；所以按整个家族处理：`pq16.cpp`、`engine.hpp`、`ct.hpp`、`variable.hpp`、`mt.hpp` 进 `core/pq16/avx512/`，代价模型、根、`kernels.hpp`、`numeric_domain.hpp`、`segcarry.hpp` 留在 `core/pq16/`（L5）。
- **gcd**：`rows.cpp`、`small.cpp`（向量和它们的标量尾巴）整个进 `gcd/avx512/`，接口 `rows.hpp`、`small.hpp` 留下。`odd.hpp` 的 `divq` 已改用 `machine::div_2by1`（L2）。
- **radix**：叶子一族和 `decimal_tiny`、`decimal_words` 进 `radix/avx512/`；`geometry.hpp` 的 `divq` 同上；`radix_recip10.hpp` 进 `radix/gen/`。
- **标量汇编**：`core/x86_64/` 不变；`src/gen/mulhigh_l0.hpp`（生成的内联汇编）进 `core/x86_64/gen/`。

### 4.5 NTT48

- `plan/ntt48/*` → `core/ntt48/`。
- 内核用到的计划值类型（ntt48_limits、ntt48_plan、ntt48_frame_takes、几个上限常数）从 `plan/ntt48.hpp` 移到 `core/ntt48/plan.hpp`，`plan/ntt48.hpp` 包含它。命名空间暂时不变（`sbn4::plan`），所以机器码和调用处不变。
- 内核本来就在 `sbn4::ntt48` 里。
- `engine.hpp`、`emit.hpp` 里的 `cr_tsc`（cpuid/rdtsc 计时）是调试遗留：没有调用就删，有调用就进 `avx512/`。

### 4.6 运行时

- `team.hpp` 的 `_mm_pause`、`team.cpp` 的 rdtsc、MXCSR 改用 `machine::` 原语；monitorx/mwaitx 的 `wait_region`（`[[gnu::target("mwaitx")]]`）整个进 `team/x86_64/wait.inc`；cpuid 查 MONITORX 成为 `machine::has_monitorx`。
- `cpu.cpp` 进 `cpu/x86_64/`（构建组 baseline 不变）。
- `basecase.cpp`、`u52.cpp`、`inv_qv.cpp` 里的 `asm("" : "+r"(x))` 改成 `SBN4_OPAQUE(x)`。

### 4.7 plan

- **一次调用的分派**：`api/mul.hpp`（sbn4::mul、sqr 的小尺寸跳表和 S 级尾调用）、`api/mulmid.hpp`、`api/fp.hpp` 的内联函数体，移进 `plan/` 对应头文件，叫 `plan::mul_call`、`plan::sqr_call`、`plan::mulmid_call`、`plan::fp_*_call`。`api/` 只转发。
  - `plan/div.cpp`、`plan/sqrt.cpp`、`plan/radix_format.cpp`、`plan/fp.cpp` 改调 `plan::*_call`，不再包含 `api/`。
  - 内联后机器码相同，用 `same_code.py` 确认。
- **路线查表**：`tuning.hpp` 的 AVX-512 查键（`_mm512_cmplt_epu64_mask`，在每次乘法的一次调用路径上）进 `plan/avx512/route_lookup.hpp`。
- **ADX**：`fold.cpp`、`engine.cpp` 的 `_subborrow_u64`、`_addcarry_u64` 改调 `machine::subb`、`machine::addc`（L2）。

### 4.8 生成器和测出来的表

- 测出来的表 → `src/gen/znver5/`：`tuning_default`、`route_mul`、`pq16_envelope`、`pq16_fold`、`pq16_rest`、`ntt48_rule`、`ntt48_team_rule`、`ntt48_loaded_rule`。
- 生成器按领域进 `tools/core/`、`tools/fp/`、`tools/plan/`、`tools/nt/`，改名 `gen_*.py`。`config/sources.json` 的 generators 列表跟着改。
- `--check` 不变：产物与生成器一致。

### 4.9 文档、规格、构建表

- `docs/design`、`docs/proofs`、`docs/contracts` 里的路径按一张旧→新对照表替换（`tools/layout_map.json`，每步追加）。
- `bench/runs/` 下的历史记录不改：它们记的是当时的路径。
- `spec/entries.json` 的入口名跟着命名空间改（例如 `"sbn4::fp::mul"` 的 S 级入口 → `"sbn4::core::fp::mul"`）。
- `config/sources.json` 每项加 `isa`，构建按目标过滤。
- `tests/`、`bench/ops/` 的 include 跟着改。基准驱动重编后代码相同，bh 的记录不受影响。

## 5. 顺序与验证

每一步一个提交，提交前：
- 编 native 库并跑全部 native 门；
- 搬过的区域再跑 checked、asan、tsan；
- `same_code.py` 对比上一步的库。

| 步 | 内容 | 机器码 | 计时 | 状态 |
|---|---|---|---|---|
| L0 | `check_layout.py`、`same_code.py`、`layout_move.py`（`layout_map.json` 记每次搬家） | — | — | 完成 |
| L1 | nt（4.1，不含 factor）；`plan/exec.hpp` → `team/exec.hpp`（nt 不再向上包含） | 预筛的一个函数变了；约分去重只变查询 | 素数筛 A/B：计数持平，生成快约 1 % | 完成 |
| L2a | 检查宏的位置成为一个字符串（`SBN4_WHERE`），行号不再进指令 | 261 个函数少一条立即数，其余到对齐填充都相同 | — | 完成 |
| L2 | 机器原语（`common/machine.hpp`）、team 的 MWAITX 等待、cpu、路线查表（4.6、4.7 后两条） | 只有 worker_main 两个栈槽对调 | — | 完成 |
| L3a | fp 按 ISA 搬进 `core/fp/`、改名、`gen/` 子目录 | 相同 | — | 完成 |
| L3b | `format.hpp`、S 级 `sbn4::core::fp`、`api/fp.hpp` 的规则表、规格的名字 | 相同 | — | 完成 |
| L4 | plan/fp 拆分、短除数内核进 core/fp | 拆分：28 个 fp 函数变了（跨单元的调用不再内联） | 拆分：fp 七个运算 k 201–8000，103 行两次，没有一行两次都过 3 %（`bench/runs/2026-11-11_split`） | 拆分完成（2026-11-11，R5：`plan/fp_*.cpp`）；短除数内核进 core/fp、目录 `plan/fp/` 未做（随 R4） |
| L5 | core 的家族（4.4） | 相同 | — | 完成 |
| L6 | NTT48（4.5） | 相同 | — | 完成 |
| L7 | plan 的一次调用分派（4.7） | 相同 | — | 完成 |
| L8a | 测出来的表进 `src/gen/znver5/` | 相同 | — | 完成 |
| L8b | 生成器进 `tools/<领域>/`、统一改名 | 不涉及库 | — | 推迟：生成器之间互相按路径调用、改 `sys.path`、从自己的位置算仓库根，产物里写着自己的名字，搬家的风险大于收益 |
| L9 | series（4.3） | 变 | 3·10^7 单核五个常数 0.997–1.004，10^9 W16 ζ(3)、π 在噪声内（`bench/runs/2026-11-03_layout`） | 完成 |
| L10 | `build.py` 每次编库都跑 `check_layout.py --strict`；`sources.json` 的 `isa`，构建组的 ISA 集合和机器档案（`config/toolchain.json`），构建只编目标集合内的文件 | 相同 | — | 完成 |

**验收：** 机器码相同的步不计时；变了的步按上表计时，不得变慢（超过运行间噪声要查原因）。

## 6. 不做的

- 不写 AVX2 或任何新目标的实现，只把位置和接口留好。
- 不改算法、调优表的内容和数值结果。
- 不改 `bench/runs/` 的历史记录，不改 bh 的记录。
- 不合并到 main，不 push：合并是主人的决定。这个分支从 bsplit 出发，筛法和 binary splitting 还没进 main。
