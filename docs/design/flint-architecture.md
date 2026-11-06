# FLINT 3.7-dev 的架构：调研（2026-11-06）

主人："请调研一下FLINT的architecture；然后给我们的工作定一个roadmap"。路线图见 `../roadmap.md`。

依据：本地源码 `$F` = `/home/dev/bigint/libsbn_v3/experiments/.work/flint37_gmpzen3_2026-10-07/flint-3.7.0-dev-657a283`（`src/`、`doc/source/*.rst`）。只读，没有构建或运行其中任何东西。三路只读调研（基础设施、数值栈、通用环与广度）汇总而成；关键数字抽查过：fft_small 的线程上限（`src/fft_small/mpn_mul.c:1251-1292`）、没有运行时 CPU 分派（`src/` 里没有 cpuid、ifunc、target_clones）、arb exp 的算法选择随线程数变（`src/arb/exp_arf.c:112,116`）、`arb_zeta` 走 `acb_zeta`（`src/arb/zeta.c:16`）。

这是 3.7 的开发快照：mp_real、decimal、dfloat、gr_dft、变换表示都比 `doc/source/history.rst` 的 3.6.0 新。

## 1. 规模与分层

- 151 个模块，库约 895k 行（约 5600 个 .c，基本一函数一文件），测试约 465k 行（3980 个 `t-*.c`）。
- 各族的库代码量：

| 族 | 模块 | 库（行） |
|---|---|---|
| 多元多项式 | 15 | 186k |
| 整数、数论、mpn/FFT 内核 | 25 | 125k |
| 通用环 gr* | 10 | 124k |
| 一元多项式（含 fq 模板） | 20 | 92k |
| 球算术 mag/arf/arb/acb 及其 poly/mat/calc | 13 | 91k |
| 新浮点后端（mp_real 38.5k、decimal 17k、nfloat 11k、dfloat 8k） | 4 | 75k |
| 特殊函数（hypgeom、dirichlet、theta、modular、elliptic） | 6 | 68k |
| 数域与精确（nf、qqbar、ca、fexpr） | 12 | 46k |
| 矩阵 | 12 | 44k |
| 模算术与有限域 | 18 | 21k |
| p-adic | 5 | 16k |

- 分层只体现在 `Makefile.in` 的模块顺序里，不强制：`ulong_extras` 引用 `nmod_poly.h`，`mpn_extras` 引用 fmpz/gr，`mag/atan.c` 引用 `arb.h`。最后是一个整体的 libflint，不能只发一个小核心。
- 头文件一模块一个，`<mod>_types.h` 断环；内联函数 `static inline`，另由 `<mod>/inlines.c` 生成外部副本给 FFI。

## 2. 构建、CPU、阈值

- autotools 加手写 `Makefile.in`，另有 CMake（主要给 MSVC）。模块要在三处手工登记。
- **CPU 特性只在编译期**（`-march`、asm 路径、参数头）。没有运行时分派。fft_small 只在有 AVX2 或 NEON 时构建；通用 x86-64 构建没有汇编也没有 fft_small，大乘法退回到 32000 limb 起的旧 Schönhage–Strassen。
- 阈值：13 个按微架构的 `flint-mparam.h`，各 46–49 个 `#define`。`tune/` 程序打印 `#define`，人工贴进去；zen4 的文件注明有几项"直接取自 zen3"。不少截断点硬编码在 .c 里（`mpn_extras/mul.c:25` 的 Karatsuba 230 limb）。

## 3. 整数与乘法

- fmpz 是一个带标签的字：|x| ≤ 2⁶²−1 就地存，否则是指向 mpz 的指针（`flint.h:466-484`）。大值存在每线程的 mpz 池里（超过 64 limb 的释放时收缩）。GMP 和 MPFR 是硬依赖。
- `flint_mpn_mul`：n ≤ 16 走 17×17 的手写汇编基本情形表；平衡乘积到 230 limb 用自己的 Karatsuba；zen 上 240 limb 起交给 fft_small，GMP 只剩 231–239 一小段。
- **fft_small**：double 上的 50 位素数 NTT（4–8 个素数），256 项一块、radix-4 蝶形、截断 FFT 和输出窗口（mulhigh、mulmid 也用它）。AVX2（`vec8d` 是两个 ymm），没有 AVX-512 或 IFMA。
  - 40000 limb 以下走两素数路径 np2，单线程。
  - 线程：an+bn < 2048 不并行，到 32768 是 4–7 个，以上 8 个；要求素数个数整除线程数，上限 8（`conv_engine.c:35`）。三段 fork-join：打包、每素数一个 FFT、CRT。
  - 每线程一个上下文，存旋转因子表和持久的 scratch（按 17/16 增长）。

## 4. 内存与进程状态

- 分配走可替换的函数指针；分配失败调用 `flint_throw`，即中止。`TMP_ALLOC` 在 8192 字节内用 alloca。
- **调用之间保留的每线程状态**：mpz 池、fft_small 上下文、arb 的常数缓存（`ARB_DEF_CACHED_CONSTANT`，按 prec+32 位重算，不按几何增长）、素数对数缓存、mp_real 的表、Bernoulli 数、Gauss–Legendre 节点、radix 的幂缓存。都登记到 `flint_cleanup`。
- 每个线程各算一份，不在线程之间只读共享。我们 2026-11-06 测过：清空缓存后 FLINT 的 sin 在 1024 limb 从 4.7M 周期变成 45.3M。

## 5. 线程

- 一个全局线程池，默认 1 个线程，`flint_set_num_threads` 打开；工作线程用条件变量休眠（不自旋）。线程预算按线程记，唤醒时交给工作线程，嵌套并行不会超额；请求线程时拿当前空闲的。
- 工具：`flint_parallel_do`、`flint_parallel_binary_splitting`。43 个模块用了线程（多元多项式、fmpz_mat、arb 的 binary splitting 最多）。
- arb 的 exp/sin_cos/atan 的 binary splitting 按估计规模限 1/2/4/8 线程；mp_real 按节点分预算，节点超过 4 倍工作精度后改为并行合并的乘积。
- **结果随线程数变**：arb exp 在 1 个线程时 prec < 20000 用矩形分裂，多线程时 < 10000（`exp_arf.c:112,116`），算法不同，结果的低位也不同。

## 6. 错误约定

- `flint_throw` 打印并中止，约 1222 处。arb 不报错，返回宽球。
- gr 用可以按位或的状态码：`GR_SUCCESS` 0、`GR_DOMAIN` 1（数学上无定义）、`GR_UNABLE` 2（不知道：输入不精确、没实现、太大）。谓词三值（TRUE、FALSE、UNKNOWN）。

## 7. 数值栈

- **mag**：30 位尾数，fmpz 指数，只向上舍入，允许松几个 ulp。**arf**：二进制浮点，正确舍入，最多 2 limb 内联。**arb** = arf 中点 + mag 半径，`prec` 只是中点的最低工作精度，结果不正确舍入、也不保证精度。**acb**：矩形（见 `ball-radius.md` §5）。**acf**：两个 arf。**arb_fpwrap**：给 double 的 Ziv 循环（64 位起翻倍到 8192）。
- 初等函数的模式：中点求值，再按导数加半径（`arb/exp.c:141-163`）。内核是带整数 ulp 误差计数的定点 mpn 代码。
- arb 的分档：512 位和 4608 位两级静态表；exp 2240 位到 4·10⁶ 位用 13 个素数的多素数约化；log、atan 在 2800、3400 位以上用 Newton；sin_cos 2600 位起用高斯素数约化。
- **mp_real**（新）：基数 2⁶⁴、limb 粒度，两层：ball（半径是末位 limb 上的一个单 limb ulp 计数）和带 `err` 输出参数的定点内核（每个函数写明最大 ulp 误差，最接近我们的 2^leps 契约）。分档：逐位 BKM 约化到 600 limb，32 个素数的多素数约化到 65536 limb，以上无表 bit burst；log、atan 是 exp、sin/cos 上的一步 Newton–Taylor；冷启动时约 20k limb 起 AGM 求 log。n ≤ 7 limb 按长度生成直线内核。常数缓存存精确的下取整，利用嵌套性质，增长按 max(n+5, 1.5N)。
- arb 的常数由 mp_real 计算，但 arb 的初等函数还没用 mp_real 的内核：同一库里两套初等函数（mp_real 约 51k 行，arb 约 35k 行）。
- **nfloat**：n+2 limb 的扁平浮点（1–66 limb），可放栈上，走 gr；超越函数绕道 arf 和 arb 的 Ziv 循环，慢。**dfloat**：约 200 位以内的 double 展开球，带证明的初等函数。

## 8. 特殊函数

- 算法基本事先选定（按精度、项数、参数位数），内部重试很少；`rel_accuracy_bits` 主要用来把工作精度限在输入精度上。
- 实复双向：
  - `acb_hypgeom_gamma` 遇到实输入转 `arb_hypgeom_gamma`（`acb_hypgeom/gamma.c:157-170`）；实 Γ 有有理点、整数点专用路径。
  - 反过来，约 30 个 `arb_hypgeom_*`（Bessel、1F1、U、2F1、pFq、不完全 Γ/β、正交多项式等）提升到 acb 计算再检查是实数（`arb_hypgeom/wrappers.c`），`arb_zeta` 直接调 `acb_zeta`。
- ζ（`acb_dirichlet/zeta.c:56-110`）：整数点用 Bernoulli、Euler 乘积或 Borwein；|Im s| ≥ 24·prec^1.5 用 Riemann–Siegel；Re s < 0 用函数方程；其余 Euler–Maclaurin。
- Γ：3456 位以内用 536 个系数的 Taylor 表；否则 Stirling 加 Bernoulli 数，x < −5 用反射。

## 9. 通用环 gr

- `gr_ctx`：48 字节内联数据、环标签、元素大小、方法表指针。元素是不带类型的 `void*`，环不存在元素里，每个运算都要传上下文。
- 方法表约 583 个槽（算术、约 200 个特殊函数、约 90 个向量方法、约 30 个多项式方法、13 个矩阵方法），先填"未实现"，再叠 344 个通用默认，再叠各环自己的覆盖（acb 258、arb 237、fmpz 142 个）。63 种环。
- 每个元素运算一次间接调用；性能靠覆盖批量方法（点积、mullow、矩阵乘）。通用算法按环的属性（是否精确、是否域、是否有限）选择，有的还靠比较函数指针来判断某环是否有快速乘法。
- 新代码以 gr 为准（mpn_mod、nfloat、padic_radix、radix、decimal、dfloat）；老模块与 gr 双向调用，并存，没有完成迁移。mp_real 不走 gr。
- `gr/test_ring.c`：99 条环公理测试，67 个测试文件对各环复用。

## 10. 测试与文档

- 每个模块一个测试程序，按名字跑子集，可分进程；种子固定，结果确定；迭代次数乘一个倍数（CI 里 0.1–10）。
- 每个模块一个 `.rst`（174 个），由脚本对照头文件检查原型。

## 11. 对我们的意义

**借鉴：**
- 三值结果：状态码（成功、无定义、不知道）和三值谓词。球算术和精确谓词都需要（契约 02 已有分层失败，ball 层"不知道"用 +∞ 半径表达）。
- 定点内核写明最大误差，供调用方静态定守护位（我们 fp 契约的做法，mp_real 也走到了这里）。
- 实复一份骨架、实输入转实数版、实轴特例单独走（FLINT 写成两份 C 代码，我们用模板）。
- 批量运算（点积、mullow、矩阵乘）作为特化的单位，其余在其上通用构建。
- 对所有数类型复用的公理测试。
- 精确谓词的分级升级：结构检查、加倍精度数值、精确代数、"不知道"。
- 常数缓存的下取整嵌套和 1.5 倍增长（我们若做调用者持有的常数缓存可直接用）。
- 复球 DFT 绕开区间传播：定点中点加先验界，输入半径最后界一次。

**不借鉴：**
- 每线程 TLS 缓存（每个线程重算，首次调用慢 5–10 倍）。我们的规则是无进程状态，表由调用者持有（exp、trig 的基）。
- 编译期唯一的 CPU 选择和人工贴的阈值。我们的阈值是实测生成的数据（契约 05）。
- `void*` 方法表和函数指针身份判断。C++ 用模板和显式 traits，类型擦除只在 C ABI 边界。
- 宏模板（fq 系列）、并存的多套实现、扁平的大方法枚举。
- 分配失败就中止。我们的资源在开工前查询，开工后不因资源失败（契约 02）。
- 算法选择随线程数变而导致结果随线程数变。我们只保证同一宽度确定。

**我们的机会（FLINT 的空白）：**
- 中段乘法的并行：FLINT 在 240–40000 limb 单线程，以上最多 8 线程；我们的乘法在中段就上 team，宽度到 16。
- 特殊函数本身不并行；我们的超越函数 MT 优化后 W16 比 W1 快 3.9–6.9 倍。
- 首次调用的开销（mpz 池、fmpz 指数检查、TLS 缓存冷启动）。
- AVX-512/IFMA：fft_small 只用 AVX2。
- 内存：分配失败中止，没有预算查询；没有外存。
