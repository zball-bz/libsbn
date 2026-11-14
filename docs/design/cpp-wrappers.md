# C++ 包装的设计思路：调研汇总

2026-10-19。对应契约 08（C++ 接口层）。主人要求：值类型的内存、临时量、别名、上下文都是接口层的问题，先看各种 GMP C++ 包装怎么做；核心层不考虑这些。

§1–§11 是 2026-10-19 的调研、建议和主人的决定；§12 是实现到 2026-11-11（重构 R3）的现状：Integer 没有作用域时怎么规划，失败时块的归属，ball 层的预备形式，Ball 的求值。

三份调研报告（逐个包装回答同一组 10 个问题，带源码行号和链接）：
- W1：gmpxx、Boost.Multiprecision 的 `number<>`、mpreal。scratchpad `v4/wrappers/W1_gmpxx_boost_mpreal.md`
- W2：mp++、flintxx、CGAL 的 Gmpz/Gmpq/Mpzf、NTL 的 ZZ，附 SymEngine、Givaro。scratchpad `v4/wrappers/W2_mppp_flintxx_cgal_ntl.md`
- W3：其他语言中能搬到 C++ 的做法：rug、Julia 的 BigInt/BigFloat、MutableArithmetics.jl、gmpy2、Zarith、ghc-bignum。scratchpad `v4/wrappers/W3_other_languages.md`

标记：[源码] 读过代码；[文档] 来自文档、邮件列表或 issue；[估计] 推断。下面引用的数字都写明了出处和条件，条件不同的数字不能直接相比。

## 1. 结论

1. **"句柄指向自描述块"已经有人这样做，而且做得好。** NTL 的 ZZ 是一个指针，指向 {容量|标志, 带符号长度, limb}，空指针表示零；Zarith 是一个字（立即数或指向块的指针）；Julia 的 BigFloat 和正在审的 BigInt 改写都是单块。[源码]
2. **"从不 realloc"也早有人这样做。** GMP 的 `mpz_mul` 在目标装不下且有别名时就是"新分配、从旧块读、算完释放"（mul.c 的 free_me）；Julia 的 BigInt 改写（PR #62817，未合并）的 `_dest`/`_finish!` 也是同样的规则。[源码]
3. **小运算的成本主要是分配。** 每个包装都用某种办法回收内存，而且都是线程本地的：mp++、gmpy2、FLINT 用按尺寸分档的空闲链表，NTL 用线程本地的 scratch 寄存器。**没有一个包装把用户的具名值放进后进先出的值栈。** Boost 的 cpp_int 只在单个算法内部用 bump 区域，GMP 用 alloca，都不让值逃出去。[源码]
4. **通用表达式模板收益小、问题多，几乎都被放弃了。** flintxx 在 FLINT 3 中被移除；GMP 2006 年删掉了 gmpxx 的三元融合，因为它在读完输入前就写了目标，曾产生错误结果；Boost 自己的表里收益只有 1.0–1.25 倍，对廉价类型反而变慢。mp++、NTL、CGAL、SymEngine、mpreal 都选择即时求值。[源码/文档]
5. **线程本地状态只能是平凡的裸指针，而且不能每个运算都读。** CGAL 源码注释：GCC 下带构造函数的 TLS 很贵，裸指针免费；NTL 为此从 `thread_local` 对象换成 `__thread` 裸指针；Boost 每个运算都装一次精度守卫，带来了 #551 等问题。[源码/文档]

## 2. 值的表示

| 包装 | 对象大小 | 小值 | 零/默认构造 |
|---|---|---|---|
| gmpxx `mpz_class` | 16 B（mpz_t） | 无 | GMP 6.2 起指向一个共享的静态哑 limb，不分配 [源码，已核对 mpz/init.c:35-41] |
| Boost `gmp_int` | 16 B | 无（cpp_int 有 2 个内联 limb） | 分配 |
| mp++ `integer<S>` | 8+8S B | S 个内联 limb，满了自动转动态 | 静态零 |
| NTL `ZZ` | 8 B 指针 → {alloc\|flags; size; limbs} | 无 | 空指针 = 零 |
| FLINT `fmpz` / flintxx | 8 B | 62 位立即数，否则带标记的指针 | 立即数 0 |
| CGAL `Gmpz` | 8 B 指针 → 带引用计数的 rep → mpz | 无 | 分配 |
| CGAL `Mpzf` | 约 88 B | 8 个内联 limb；容量放在 `data_[-1]`，块自描述 | 内联 |
| Zarith | 1 个字 | 63 位立即数 | 立即数 |
| Julia BigFloat（2024 起） | 8 B 引用 → 单块 {prec, sign, exp, d, limbs} | 无 | — |

要点：
- **反面例子是 CGAL 的两层结构**（引用计数的 rep，再指向 mpz）：做不出有用的 move，每个运算都新建 rep；把引用计数改成原子操作后，一个基准从约 1.8 s 变成约 2.4 s（数据有噪声）。[文档]
- **块里不要有指向自己内部的指针。** Julia 的 BigFloat 改成单块后，`mpfr_swap` 成了未定义行为，MutableArithmetics 因此出错；rug 的 SmallInteger 因为要修补自指针被判定不安全，后来废弃。我们的核心接口是"指针加长度"，块里本来就不需要数据指针，这个坑自然避开。[文档]

## 3. 结果内存与分配

**规则层面：**
- 目标装得下、且没有不允许的别名，就原地算；否则按 need 分配新块，算完再换上、释放旧块。Julia PR #62817 正是这条规则，在 1–10 limb 上快 1.4–2.5 倍，在 1000 limb 的加法上慢 1.16 倍（它的条件下，GC 内存，非 malloc）。[文档]
- 尺寸精确还是带余量：GMP 精确；cpp_int 每次 ×4；NTL 至少 1.5 倍再加 1 limb，用 realloc。精确尺寸在增长型循环里分配次数多，所以需要回收机制配合。[源码]

**回收机制：**

| 包装 | 做法 | 收益（原文条件） |
|---|---|---|
| mp++ | `constinit thread_local` 缓存，只收 1–10 limb 的块，每档最多 100 个，释放时走 GMP 的分配钩子 | 未单独报 |
| gmpy2 / python-gmp | 线程本地空闲链表，对象连同 limb 缓冲一起回收，≤64 limb，每类 100 个 | python-gmp 的 Collatz 基准几何平均快 1.41 倍（CPython 3.14） |
| FLINT fmpz | 线程本地空闲链表，页头记录所属线程，跨线程释放用原子计数；>64 limb 的块释放时缩回 2 limb | 未报 |
| NTL | 线程本地 scratch 寄存器，作用域结束时 >128 limb 的就释放（注释里否定了"从不释放"和"总是释放"两种做法） | 未报 |
| CGAL Mpzf | 写了三种池，全部编译关闭；改为在对象里内联 8 limb | 换掉 Gmpq 后 Delaunay 构造快 6 倍以上 |
| Glisse 2012 的 gmpxx 实验 | 500 万次 `a=a+b-a*b` | 原版 1.10 s，原地求值 0.77 s，对象池 0.26 s，小值优化 0.11 s |

要点：
- 以上缓存全都是线程本地的。gmpy2 的缓存出过 bug：回收的对象没有完全重置头部（#650）。[文档]
- FLINT 把大块缩回去，结果是大临时量每个语句都要重新分配。要分档，不要缩块。[源码]
- MutableArithmetics 把"查询 scratch、复用 scratch"提升到值的层次：`buffer_for` 加 `buffered_operate!`。n=200 的 BigInt 矩阵乘向量，分配次数从 197732 降到 3，时间从 5.9 ms 降到 1.0 ms（Julia，原文条件）。这正是我们核心层的"查询加 scratch"在值层的样子。[文档]
- 不要挂进程全局的分配钩子：GMP 的 `mp_set_memory_functions` 只能在没有活对象时改；Julia 挂了以后影响同进程里其他用 GMP 的库。分配失败应该抛 `bad_alloc`，不 abort（gmpy2、Zarith、Julia 都为 GMP 的 abort 吃过苦）。[文档]

## 4. 表达式怎么求值

| 做法 | 例子 | 问题 |
|---|---|---|
| 通用表达式模板 | gmpxx、Boost et_on、flintxx | `auto` 悬垂；模板推导失败；编译慢、报错长；GMP 的三元融合曾算错；flintxx 连 `c = a*b + d` 都不融合，最终被移除；Boost #541 关闭为无法修复 |
| 即时求值 + 右值复用 | mp++ `real`、Boost et_off、rug 的"拥有的操作数" | 无悬垂；`x = std::move(x)*t + c` 全程复用一块；两个都是右值时留容量大的那块（rug） |
| 过程式三元接口 | `mul(r,a,b)`、`addmul`（mp++、NTL、Givaro `axpyin`、Boost `multiply`） | 每个包装最后都有这一层，性能用户都用它 |
| 固定菜单的一层融合代理 | rug：`d + a*b`、`d - a*b`、`a*b ± c*d`，浮点的 fma/fmma | Rust 靠借用检查器避免悬垂；C++ 只能靠 `[[clang::lifetimebound]]`、只接受右值的转换，并把代理类型藏在 detail 里 |

Boost 文档里的数字（时间比，越小越好）[文档]：
- 50 位 mpfr 的 Horner：number 1.0（2996 次分配），mpfr_class 1.1，mpreal 1.6。
- 50 位 Bessel（GCC 10.3、GMP 6.2）：mpf 不开表达式模板 1.0，开了 1.036。
- 128 位 Miller-Rabin：mpz_int 不开 1.0，开 1.051。
- 包装 double：开表达式模板 2.093，不开 1.0。

另外两条：
- gmpxx 和 Boost 对 `c = a*b + c` 都是拷贝一份 c，而不是调用 addmul。[源码]
- mpreal 的运算符返回 `const` 值，挡住了 move，作者承认是失误但一直没改。[文档]

## 5. 别名

- **检测都在接口层做：** 比较指针。NTL 的 mul 遇到别名时先算进 scratch，再拷回；add 和 sub 原地做。[源码]
- **"新块"路径天然处理别名：** 目标和输入别名、内核又不允许重叠时，直接走新块路径，不需要另外的拷贝。
- **多输出运算最容易出错：** Julia PR #62817 的 `tdiv_qr!(q, r, q, b)` 先清了 q 的头部才读被除数，把余数弄丢了。[文档]
- **用不变式证明不别名：** mp++ 的 `real` 里，如果目标精度比所有操作数都高，它就不可能是操作数，可以直接重置。[源码]

## 6. move 与容器

- move 必须 noexcept，被移走的对象必须是合法的零，并且不分配：
  - gmpxx 的 mpz 靠哑 limb 做到了。
  - mpq 和 mpf 的 move 会分配，GMP 自己的测试断言它们不是 noexcept，于是 `vector` 扩容时整体深拷贝。
  - Boost 和 mpreal 把被移走的对象留成空指针，出过段错误和断言失败（Boost Trac #8667、#9497，mpreal #5）。[源码/文档]
- move 赋值可以是 swap（gmpxx、mp++），也可以先释放目标的块（NTL）。拷贝赋值在目标够大时保留目标的块（NTL、rug 的 `clone_from`）。[源码]

## 7. 上下文（精度、舍入）

| 包装 | 当前精度放在哪里 | 混合精度规则 |
|---|---|---|
| gmpxx mpf | 进程全局 | 临时量取目标的精度 |
| Boost | 函数内的 `static thread_local`，首次使用时从全局复制；每个运算装一个内部守卫改写它 | 选项枚举，默认取相关操作数的最大值 |
| mpreal | MPFR 的线程本地默认值，每个运算都读舍入方式 | 取操作数最大值；赋值会悄悄改目标精度 |
| mp++ | 0.20 起删掉了全局默认精度，只有每个值自己的精度 | 取最大值；三元函数改写目标精度 |
| rug | 无上下文 | 构造时必须给精度；赋值时目标说了算 |
| Julia | ScopedValue（2024 起），否则全局 | 结果一律取当前精度，不看操作数 |
| gmpy2 | contextvar，每个运算都读，连整数运算也读 | 取上下文精度 |
| NTL ZZ_p | 当前模数：线程本地裸指针加 RAII 守卫 | — |

要点：
- Julia 测过 ScopedValue 的查找成本：作用域外约 3 ns，作用域内约 10 ns（400 万次查找）。[文档]
- mpreal 的作者说用户来信大多数是关于精度控制的。[文档]
- NTL 记录的守卫陷阱：`ZZ_pPush push();` 声明的是一个函数，`ZZ_pPush(p);` 构造的临时对象立刻就析构了。守卫类型要标 `[[nodiscard]]`，并设计成难以写错。[文档]

## 8. 对我们候选想法的判断

| 候选 | 证据 | 判断 |
|---|---|---|
| 8 B 句柄指向自描述块 | NTL、Zarith、Julia、ghc-bignum 都这样做；CGAL 的两层结构是反例 | 采用 |
| 从不 realloc，按 need 分配新块 | GMP mpz_mul、Julia #62817 | 采用；但小值要靠回收机制，否则每个语句一次 malloc |
| 线程本地值栈 + 自动分发 | 没有任何包装把具名值放进值栈；有区域的都只在算法内部用，或者禁止逃逸（NTL 冻结块 move 时深拷贝） | 不推荐。分档空闲链表同样只读一次线程本地指针，却没有作用域、逃逸规则和搬移问题 |
| 代理/表达式模板 | 通用表达式模板几乎都被放弃 | 不做通用的；先做右值复用和过程式接口，固定菜单的融合代理等测量后再说 |

## 9. 建议：接口层第一版

1. **表示：**
   - `Integer` 是 8 B 句柄，指向 `{ns; cap|kind; limbs[]}`；零指向静态块。
   - 默认构造和 move 都是 noexcept、不分配；被移走的对象是零。
2. **结果内存：** 从不 realloc。装得下且没有不允许的别名就原地算，否则新块。新块按 need 分配；右值临时量要不要多留 1 limb，靠测量决定。
3. **小块回收：**
   - 先直接用 malloc（glibc 2.43 的 tcache 本身就是线程本地的分档链表）。
   - 再测一个有上限的线程本地分档缓存（mp++ 的做法），赢得明显才加。
   - 如果加，缓存的线程本地变量必须是 `constinit` 裸指针，提供显式的清空函数，并在契约里写明它占用的内存上限。
4. **求值：**
   - 即时求值的运算符，带右值重载，复用即将销毁的操作数的块；两个都是右值时留容量大的。
   - 过程式接口和运算符同等地位：`mul(r,a,b)`、`sqr`、`addmul`、`submul`、`divrem(q,r,a,b)` 等。
   - 不做通用表达式模板。
5. **值层的 scratch：** 提供 `scratch_for<op>(尺寸)` 和带 scratch 的过程式调用，让循环里的大运算复用 scratch，也就是把计划层原样露给值层用户。
6. **别名：** 在接口层比较指针，不允许重叠时走新块路径。多输出运算单独写门禁。
7. **失败：** 分配失败抛 `std::bad_alloc`。不挂进程全局的分配钩子。
8. **上下文（给 Ball 用，细节在 04/08 定）：**
   - 精度属于每个值，不设可变的全局默认值。
   - 混合精度只定一条规则，并写进契约。
   - 如果确实需要"当前上下文"，就用 `constinit thread_local` 裸指针加 `[[nodiscard]]` 守卫，每个语句最多读一次，不能每个运算都读。
9. **检查：** 从第一天起就有分配次数的门禁（mp++ 的 track_malloc 做法），覆盖运算符、右值链、过程式接口和容器扩容。

## 10. 待主人定

1. **放弃值栈：** 小值改用"先用 malloc，再测量一个有上限的线程本地分档缓存"。
2. **不做通用表达式模板：** 运算符即时求值并带右值复用，过程式接口和运算符同等地位；融合代理以后看测量。
3. **小值立即数：** 主人上次认为没有意义。调研里有反向的证据，列在这里供参考，不改变决定：
   - Zarith 内联小整数路径约 2 ns，调用加分配的路径约 30 ns；
   - Glisse 的实验里小值优化 0.11 s，而对象池是 0.26 s；
   - mp++ 文档说 FLINT 的带符号立即数在 1 limb 带符号除法上胜过 mp++ 的内联 limb。
   我们的验收目标是大数，这些数字说的是小数场景。只要表示保持私有，以后需要时还能加。
4. **表示是否公开：**
   - 方案 D 原来的一个好处是内存格式、外存格式和 C ABI 共用块布局。Julia 的教训是：表示一旦公开就改不动了（"can't truly consider the bigint representation to be public"）。
   - 倾向：第一版保持私有。C ABI 只给不透明句柄加"指针加长度"的视图；外存格式等做外存时再定。

## 11. 主人的决定（2026-10-19）

1. **值栈：** v3 就是值栈（内部的 Frame），整体运行得还可以。要用分配器的话不能用 glibc 的，先把需求列清楚。需求图见 `allocation-needs.md`。
2. **不做通用表达式模板：** 同意。表达式模板偏奇技淫巧，编译器也很难优化。
3. **小值立即数：** 不需要。我们的块里数据紧跟头部，没有分立的指针，访问只有一次间接，本身就相当于立即数。剩下的差别只是小值也要分配一个块，这归到分配需求里一起考虑（需求 R3）。
4. **外存：** 走单独的路径，因为很多优化完全不相通。内存格式不必和外存格式统一。

## 12. 现状：C++ 层和库的边界（2026-11-11，重构 R3）

记录、测法和数字：`../../bench/runs/2026-11-11_cxx_boundary/README.md`。

### 12.1 Integer 没有作用域时的计划

- **以前：** 先在空帧上调一次一次调用；不够时按状态里的报价（预算阶梯最小一级的报价）从堆上拿 scratch，再调一次。乘积和平方从
  约 140000 limb 起因此跑的是最小一级的计划（NTT48 Bailey 8 个素数，作用域里是 Flat 6–8 个素数），慢 1.6–2.4 倍；除法、开方、
  gcd、文本转换的报价和内存无关，计划相同，只是多规划一次、要帧的形状多一次失败的调用。
- **现在（`cxx/scope.hpp` 的 `run_planned`）：** 没有作用域时，运算先用自己的判断看这个形状要不要帧：
  - 不要帧（乘积：S 层，即 8 × 8 以内的表和 `mul_inline_s`，平方到 `route_sqr_u52_max`；除法：`div_method_for` 给 word、school、
    hensel；开方：到 `sqrt_small_max` limb；gcd：两边都小于 `gcd_hgcd_min` 或一边至多两 limb；文本：2 的幂的进制、format 到 11 limb
    （十进制）或 20 limb、parse 到 128 位）：在空帧上调一次调用，和以前一样，不分配；
  - 要帧：用运算自己的查询规划一次，不设内存上限、只用调用者自己（第一选择，也就是作用域里内存够时跑的计划），按它的 frame_bytes
    从堆上分配一次，执行它。没有先失败的调用，计划只做一次。
- 文本转换的不要帧范围是计划层私有的常数（plan/radix.cpp 的 words 方法、plan/radix_parse.cpp 的一块），C++ 层照抄了数值
  （`integer.cpp` 的 `text_frameless_*`）。没照抄时（每次都先查询）1 limb 的 to_string 从 43 ns 变成 71 ns。`cxx_boundary_gate`
  在 checked 构建里核对每个形状：运算自己的查询恰好在要帧时做一次，不要帧时一次也不做。
- 有作用域时不变：在作用域的 exec 上调一次调用；区域不够时仍按报价走堆（`run`）。
- ball 层的调用（Ball 的运算）没有作用域时仍是"空帧，不够再按报价"：fp 层的一次调用只报最小一级的报价。一般的做法（报价同时带
  最小和第一选择）留给以后的一包。

### 12.2 失败

- 资源失败都抛 `std::bad_alloc`（契约 08 "失败"）：状态（code insufficient 或 unsupported，subject，value 即上限编号，needed，
  limit）在 `resource_failed` 里丢掉。
- 以前 `target()`（Ball 是 `prepare()`）新分配的结果块，在随后的调用抛异常时泄漏（Integer 的 mul、divrem、div、rem、sqrt、gcd、
  from_string，divrem 第二块分配失败时第一块也漏；Ball 的每个带 exec 的运算和 `constant`）。现在新块由 `fresh_guard` 管着，提交
  时才交出去。
- 门禁用的计数（`cxx::counters()`）：`scratch_bytes`（堆 scratch 的字节）、`freed`（释放的块，只在 checked 构建里计，含 ASan；
  native 的释放路径不加指令）、`fail_after`（门禁让第 n 次块或 scratch 分配抛 `bad_alloc`；R3b 起只在 checked 构建里有，含
  ASan：native 没有这个成员，分配路径不读它，门禁的抛出用例在 native 里跳过）。
- **Ball 的一个例外：** ball 层跑两次 fp 函数的那些（`fn_call`、`atan2`、`pow`、`root` 的 `run_estimated`：第一次的结果说明估计
  偏高时，在更细的 leps 上再跑一次）可能在第一次成功写了 z 以后，第二次报 insufficient。ball/elem.hpp 写的是"状态时 out 和 z
  不动"，这里不成立（报告里列为问题，没有改 ball 层）。目标块就是 Ball 自己的块、调用又抛了异常时，C++ 层把它设成 [0 ± ∞]
  （合法的 ball，包含一切值），精度不变；基本运算只调一次 fp 运算，失败时 z 不动，目标保持原值。

### 12.3 ball 层的预备形式

- `ball::X_prepare(...)` 一次算好 `X_need` 和 `X` 都要算的东西，`X(..., prepared)` 执行它：
  - 加、减、乘、平方、除、倒数、开方：`ball::prepared`（`detail::plan`：leps、结果半径、做法；`need`）；
  - 初等函数、atan2、pow、root：`ball::fn_prepared`（定义域或情形、double 估计 tb 和 rtop、钳过的精度、need；atan2 还带传播
    的半径）；
  - 常数：`constant_prepare(c, p, limits, plan)` 给出 series 的计划（62.5 KB，调用者的），need 是 `plan.limbs`，帧是
    `plan.frame_bytes`；`constant_value(e, z, plan)` 不失败。
- 和 `X_need` + `X` 逐位相同：ball_gate、ball_elem_gate 在原来的网格上每个用例都用预备形式再算一次、比较 need 和结果。
- 原来的 `fn_need`、`fn_call`、`atan2*`、`pow*`、`root*` 现在由同一对 always_inline 的半段（计划、执行）拼成，一份源码；签名和
  结果不变，机器码变了。半段有了两个入口以后，编译器把 atan2、pow、root 的 `run_estimated` 留成不内联的副本（atan2 慢 3–11 %、
  pow 2–4 %），所以它们用 always_inline 的 `run_estimated_inline`，和以前一样内联；之后层的原有调用和以前一样快（README §4.3）。
- C++ 层的包装都用预备形式，need 和执行只规划一次；`cmp` 也是（以前 `cmp_need` 和 `cmp` 各算一次差的计划）。

### 12.4 Ball 的求值（照 Integer）

- 两个左值的 `a + b`、`a - b`、`a * b`、`a / b` 返回一层的代理 `ball_expr<op>`（只记着 a、b）。`c = a op b` 就是过程式的
  `op(c, a, b, p)`，p 是运算符的精度（`operator_precision` 没变：两边精度的较小者，精确的不算）；c 的块装得下、又不是操作数时
  不分配。构造 `Ball x = a op b` 按 need 分配一次。
- 代理不嵌套：作为操作数时先变成值（右值），再走右值重载。和 mpz_class 一样，`auto x = a + b` 是代理，a、b 要活到它被用掉。
  成员要从值上取：`Ball(a * b).precision()`（以前 `(a * b).precision()` 能写）。
- 复合赋值 `a op= b` 是 `op(a, a, b, p)`。即将销毁的操作数：结果放进那个对象（`std::move(t) + b`）；取负 `-std::move(x)` 原地，
  不分配。
- **别名的代价：** ball 层要求 z 和输入不重叠（ball/ball.hpp），所以目标是操作数时（`a op= b`、`a = a op b`、即将销毁的操作数）
  总要按 need 新分配一块、释放旧块。Integer 的加减能原地写，Ball 不能；没有放宽 ball 层的契约。代价（锁频，k = 1–16）：`x = a; x op= b` 比 `r = a op b`（r 有余量）多 4–12 ns，例如乘法 k = 1 精确 25.5 对 18.2 ns、除法 k = 1 带半径 52.7 对 43.8 ns，其中 x = a 的拷贝约 1 ns，其余是一次 mimalloc 分配加释放和新块的冷缓存。
- 门：cxx_ball_gate（代理、复合、别名、临时量、右值，和过程式逐位相同，分配次数），cxx_axioms_gate（环的公理经运算符，精确和
  p 2、64、300、1000）。
