# 在线评测上的最快浮点 FFT 大数乘法：设计思路调研（saffah_* 以外）

日期：2026-10-21。目的：为 libsbn v4 的双精度 FFT 引擎收集思路，只借鉴思路，不抄代码，借用时注明出处。下文"已知"指 saffah 134820 已覆盖的内容：四步 1024×512、padding/1 KB 错位、带 3 根的 radix-4、coarse×fine 根表、对角旋转因子递推、a+ib 打包加 −i(z²−conj z²)/4 折叠、行融合、首列零输入跳过、末 3 层 lane 内计算、AVX2 十进制 I/O。

## 0. 访问情况

- duck.ac：题面、排行榜、提交代码均公开可读。
- UOJ #34：题面可读；`/submissions`、`/submission/*` 和 `/problem/34/statistics` 都 302 跳到 `/login`，所以**没能看到 UOJ 的代码**。
- LOJ #108 与 UOJ #34 约束相同（n,m ≤ 1e5，系数 ≤ 9）。通过公开 API（`api.loj.ac/api/submission/querySubmissionStatistics`、`getSubmissionDetail`）拿到了"最快"排行和代码。
- Library Checker：通过公开 REST API（`v3.api.judge.yosupo.jp/submissions?order=%2Btime`）拿到排行和代码。
- Codeforces 博客可读（mirror 超时）。nor-blog 的 "Implementing FFT" 返回 404。OI-wiki 的 FFT 页面没有"三次变两次"一节。洛谷记录需要登录，没有尝试。

## 1. 榜单与谱系

**duck.ac 1004**（两个 10⁶ 位十进制数相乘），https://duck.ac/problem/1004/board

| 名次 | 提交 | 用时 | 谱系 / 方法 |
|---|---|---|---|
| 1–5 | saffah_* | 4.95–5.31 ms | 已研究 |
| 6 | TSKY [126712](https://duck.ac/submission/126712) | 5.473 ms | HintFFT（With-Sky，MIT），沿用 saffah 的评测入口和数组错位（注释称 1 KB，代码实际垫 832 B） |
| 7 | jiegec [47945](https://duck.ac/submission/47945) | 6.547 ms | HintFFT，注明 AI 生成 |
| 10 | _n_n_ [28210](https://duck.ac/submission/28210) | 11.46 ms | HyperInt 早期版本，**快速 Hartley 变换（FHT）** |
| 12 | QedDust413 [19860](https://duck.ac/submission/19860) | 20.96 ms | 标量，无位逆序，按 lowbit 构造根表 |
| 13 | Misaka [17515](https://duck.ac/submission/17515) | 35.9 ms | 标量 DIF/DIT，逆变换用正变换加下标反转 |
| 15 | zhangbo1000 [21841](https://duck.ac/submission/21841) | 51.8 ms | 编译期 split-radix，"三次变两次" |
| 17 | hly1204 [12359](https://duck.ac/submission/12359) | 110.6 ms | 按层连续存放的根表 eps[l+k] |

**duck.ac 1002**（多项式乘法，n=m=10⁶，系数 < 10）：saffah 以外排在前面的 iMMIQ [48187](https://duck.ac/submission/48187)（18.2 ms）、Qwerty1232、jiegec、TSKY 全是 NTT。iMMIQ 用单个素数 81788929 = 39·2²¹+1，因为它大于 81·10⁶。1005（除法）榜上只有 saffah。

**Library Checker multiplication_of_big_integers**（按 +time 排序）：

| 提交 | 用户 | 用时 | 方法 |
|---|---|---|---|
| 389886 | 匿名 | 25 ms | masonxiong/yuygfgg 的 Integer.h，AZZRCN 优化 |
| 406182 | Rohan_Kapri | 26 ms | 同一谱系 |
| 192927 | andyli | 38 ms | QedDust 式 radix-4 |
| 349237 | sjyqwq | 40 ms | 递归 split-radix |
| 337459 | adamant | 40 ms | cp-algo |
| 156447 | QedDust413 | 87 ms | |

**convolution_mod_1000000007**：Aiyiyi 22 ms（三模 NTT），adamant [405312](https://judge.yosupo.jp/submission/405312) 29 ms（复数 FFT），匿名 [368722](https://judge.yosupo.jp/submission/368722) 41 ms（复数 FFT）。

**LOJ #108**：前 10 名（抽查了其中 9 个）都是 NTT，用时 80–191 ms，主要花在 I/O 上。最快的浮点方案是 Ooura fftsg（szzhouxiding，第 11 名，203 ms）和 Shiina_Mashiro 的 right-angle 实现（第 13 名，242 ms），参考价值不大。

## 2. 各实现的结构（只记新东西）

**HintFFT（TSKY/jiegec）**
- 递归 radix-4 DIF 正变换，DIT 逆变换，全程不做位逆序。
- 长层用两级根表：4 KB（TSKY）或 8 KB（jiegec）的 C64X4 低表，乘以广播出来的高表，每个根现乘一次。中层每层只存 ω，ω² 和 ω³ 用两次复乘现算。
- 长度 ≤ 1024 时改用迭代，旋转因子按位逆序块索引，每块一个常数三元组。最后两层用 4×4 寄存器转置（RRRR/IIII）在寄存器之间完成，不在 lane 内做。
- 第一层把 RIRI→RRII 置换和"上半为零"（`c2=c0, c3=c1`）融合进去；最后一层把 RRII→RIRI 和 double→int64 融合进去。没有 AVX-512 时，double→int64 用"加 0.5、取尾数、按指数右移"实现。
- 实输入按奇偶打包成复数。点乘阶段用 3 次复乘加 1 次根乘法，同时完成两个实谱的拆分、相乘和逆向预处理（`dot_rfft`），QedDust 系要 5 次复乘。点乘所需的位逆序根由一个 O(log N) 的栈按 ctz 现场生成（`BinRevTableC64X4HP`），不存整表。
- 所有表都在编译期用 constexpr 加 long double 多项式 sin/cos 生成。
- 代码注释引用了 saffah 的实测：页对齐时蝶形 29.4 周期，错开 1 KB 后 19.4 周期。

**_n_n_ 的 FHT**：纯实数运算，模板递归 radix-2，根表由半长表推出（偶数项复用，奇数项旋转一次）。卷积在 Hartley 域完成，要把 k 和 N−k 配对。同一作者后来的复数 FFT 版本用时 5.5 ms，FHT 版本 11.5 ms，说明 FHT 这条路被放弃了。

**QedDust413 系**（andyli、Yuezheng 也复用）
- 无位逆序 DIF/DIT。根表用 `w[i]=w[i&(i-1)]·w[i&-i]` 构造：每块一个根，与层号无关，整表长 N/2，所有层共用。
- 实 FFT 后处理在位逆序下配对：区间 [2^j, 2^{j+1}) 内 i 和 3·2^j−1−i 配对，所需旋转因子 ±w[i>>1] 直接取自同一张表。

**masonxiong Integer.h（LC 第一）**
- 递归 DFS radix-2，叶子规模以下改成平坦循环。注释说明：位逆序表满足 tw[b]=ω^{rev(b)}，与层号无关。
- 根表用 √N×√N 两张表的乘积展开。
- 用 2 MB 大页：缺页次数从 7400 降到 1800，VM 下总时间 −23.7%（作者注释）。
- 不平衡乘法：短操作数只做一次 DIF 并缓存，长操作数按短操作数长度分块复用。同谱系的 moptm 变体（[385969](https://judge.yosupo.jp/submission/385969)，57 ms）在注释里给出：1M×100k 从 0.99× 降到 0.90×，阈值为 sml ≥ 16384 且比例 ≥ 6。
- 平方有专用点乘。

**sjyqwq（LC 40 ms）**：递归 split-radix（n/2 + n/4 + n/4），每层存 w 和 w³ 两张表。可选 OpenMP，把三个子调用按 2:1:1 分给线程。逆变换用正变换加 reverse(a+1, a+n)。

**匿名 368722 和 adamant cp-algo（mod 1e9+7）**
- 变换定义为模 x^n − i（imaginary-cyclic），用迭代 DFS：在叶子 i 处执行所有满足 t ≤ ctz(n+i) 的层，不需要递归。
- 变换在 SIMD 宽度处提前停止，点乘改为模 x⁴−w（368722）或 x¹⁶−rt（adamant：先做一层 radix-4，再按 lane 做 4 系数 Karatsuba）的小多项式乘法。
- 根按 coarse×fine 现乘。
- adamant 还对长块用 shear（lifting）旋转：先算 x=re−t·im，再算 y=im+s·x，最后 re'=x−t·y，其中 s=sinθ，t=tan(θ/2)。每次旋转 3 个 FMA，标准复乘要 4 个运算。
- n=2²⁴ 时先做一个 radix-64 越缓存遍（拆成两个分块 radix-8），再对每个 2¹⁸ 的块依次完成两个正变换、点乘和逆变换（`cache_product`）。
- 仅适用于模 p：把余数提升到虚二次环，坐标约 √p，一次复卷积代替三次实卷积，并用随机舍入噪声去相关。

**iMMIQ（NTT，结构可借鉴）**
- 在 512 元块内做 DFS 融合（正、点乘、逆）。
- 叶子做模 x⁸−w 的 schoolbook 乘法。
- 两个数组共用同一组根广播（`transform_fixed_pair`）。
- 第一层利用上半为零，用 non-temporal store 写出。
- 输出缓冲 c 复用为 scratch。
- 根表由汇编宏在 .rodata 生成，原因是 constexpr 展开超过了编译器内存。

## 3. 文章

- adamant，*Complex FFT is not as bad as you think*，https://codeforces.com/blog/entry/142860（约 17 个月前）。这是最系统的一篇：
  - 误差界：|z'−z| ≤ |x||y|·k·2e−15，k=⌈log₄n⌉。
  - 均衡随机输入下 L∞ 误差几乎只按 log n 增长；全正输入没有这种效果。
  - 大页：一个 2¹⁹ 复向量的分配加初始化从 3 ms 降到 0.7 ms。
  - poly-mod 根序列满足 r_{4k+1}=−r_{4k}、r_{4k+2}=i·r_{4k}、r_{4k+3}=−i·r_{4k}，再跳过最后 2 层，根表从 2n 缩到 n/8，小到可以编译期生成。
  - 顶层用 x^{2n}−k^{2n} 拆成两支：内存省约 35%，时间多约 10%。
  - imaginary-cyclic 比 2-in-1 的逆变换部分少约 25%（模 p 情形，需要 3 次逆变换）。
  - 提前终止只在最后 2 层值得做。
  - DFS 顺序在 2¹⁹ 无效果，在 2²⁴ 有效果。
  - AVX2 上的 lround：x + 3·2⁵¹ 后按整数相减。
- pajenegod，https://codeforces.com/blog/entry/117947（poly-mod FFT）和 https://codeforces.com/blog/entry/106983（imaginary cyclic convolution）：
  - x^n−c 按 (x^{n/2}−√c)(x^{n/2}+√c) 递归。
  - **n = a·2^b，a 为奇数时，叶子做 O(a²) 朴素乘法**，作者称因少填充而"最多快 2 倍"。
  - 不在原地计算时天然不需要位逆序。
  - 叶子 n ≤ 64 时用朴素乘法会明显变快（这条针对 NTT）。
- Qwerty1232，https://codeforces.com/blog/entry/142063（NTT 提速 10 倍）：
  - radix-4 让遍历内存的次数减半。
  - Step F：用 ctz 驱动的 DFS 顺序。
  - 超大数组上，在 1024 块上做 radix-64 对 L3 有帮助。
  - 2²⁰ 循环卷积约 7 ms。
- KACTL FFT/FFTMod（CC0），以及 Lindholm 的精度笔记 https://github.com/simonlindholm/fft-precision：
  - 2-in-1 的最坏界 nKM² < 3.8e14，实践中可到 1e16。
  - 根表应用 long double 按倍增方式生成（rt[i]=R[i/2]·x）。直接对每个根调用 polar(double) 时，最坏误差约差 5 倍，平均约差 2.6 倍。
  - "拆系数"用 2 次正变换加 2 次逆变换，求出 3 个子积。
- adamant 的旧文 https://codeforces.com/blog/entry/48417 #16：2-in-1，也就是"三次变两次"。
- 中文资料：毛啸《再探快速傅里叶变换》（拆系数 4 次 DFT），网上没找到原文；只有 KACTL 的 fftmod 是同一方法的公开实现。

## 4. 区别于已知清单的思路

| # | 思路 | 收益（实测或声称） | 任意长度（3/5/7·2^k）是否适用 |
|---|---|---|---|
| 1 | **模 x^n−i 的 right-angle 卷积**：a_j + i·a_{j+n} 打包，得到模 x^{2n}+1 的乘积；旋转（twist）并入根序列 | 与 2-in-1 加折叠相同，都是约 1.5 个 L 点变换，但**不需要 k↔N−k 配对** | **适用**，是混合基的关键：在数字逆序下配对 k↔N−k 很别扭 |
| 2 | poly-mod 表述：逆变换就是倒着撤销正变换，天然没有位逆序 | 实现简单，对缓存友好 | 适用，radix-r 时按 x^{n/r} 在 r 个根处求值 |
| 3 | 奇数叶子：n=a·2^b，叶子做模 x^a−c 的朴素积 | 作者称最多快 2 倍（少填充） | 适用；a=3 时可省掉 radix-3 内核，a=5、7 时乘法较多，需要实测 |
| 4 | 在 SIMD 宽度处提前终止，叶子做模 x⁴/x¹⁶−w 的小多项式积（Karatsuba） | 省去 lane 内的末层；adamant 说能省一遍操作数和一遍结果 | 适用（与上层基数无关） |
| 5 | 短尾修正：乘积长度超出容量 ≤ t（32）时，尾部 O(t²) 朴素算出后减掉 | 在刚过 2 的幂的长度上，变换长度减半 | 适用，可降低对可用长度粒度的要求 |
| 6 | 顶层 x^{2n}−k^{2n} 两支 | 内存 −35%，时间 +10% | 适用 |
| 7 | poly-mod 根表对称压缩到 n/8 并在编译期生成；表放进 .rodata（iMMIQ/TSKY） | fresh call 没有建表开销，只有缺页 | radix-r 有类似的 ζ_r 倍数关系 |
| 8 | 位逆序根的 lowbit 构造，或用 O(log N) 栈现场生成；一张表与层号无关，实 FFT 后处理也复用这张表 | 表小，点乘不需要第二张表 | 2 的幂专用；混合基需要数字逆序计数器 |
| 9 | shear/lifting 旋转（3 个 FMA，存 sinθ 和 tan θ/2） | 每次旋转从 4 个运算降到 3 个，但依赖链变成 3 级 | 适用；精度和 θ 的范围需要验证（奇数块的输出置换推测是为了让 tan 有界） |
| 10 | ctz 驱动的迭代 DFS 顺序；越缓存时做 radix-64/radix-8×8 分块遍 | 大 n 有效（Qwerty、adamant） | 适用（用混合基计数器） |
| 11 | 两个操作数共用同一组根广播的正变换；块内融合正、点乘、逆 | 少一半根加载 | 适用 |
| 12 | 2 MB 大页加 MADV_POPULATE_WRITE | 3→0.7 ms（2¹⁹）；整体 −23.7% | 适用（建议调用方或 workspace 分配器采用） |
| 13 | 不平衡乘法：短操作数谱只算一次并缓存，长操作数分块 | 1M×100k 时 0.99×→0.90× | 适用 |
| 14 | 首末层融合格式转换：RIRI↔RRII，double→int64 用 3·2⁵¹ magic | 省掉单独的转换遍 | 适用 |
| 15 | long double 倍增生成根；输入取均衡数字 | 根误差约降 2.6–5 倍；均衡输入让 \|x\| 减半，误差统计更好 | 适用。adamant 的随机化（a_i·k^i）只对模 p 有效，大整数的确定性最坏输入（例如全是 9）不能靠随机化 |

不建议的方向：FHT（同一作者实测比复数 FFT 慢约 2 倍）；把纯 split-radix 当主干（flop 最少，但这些实现里 radix-4 的 SIMD 和访存更好）；二次环、拆系数（只对模 p 有意义，对大整数相当于减小每点比特数）。

## 5. 对 libsbn v4 的几点建议

这一节是调研者的判断，不是来源中的结论。

1. 混合基长度下，主干采用 **x^n−i 的 poly-mod 表述**（思路 1、2）：把 twist 合进根序列，点乘不配对；正逆变换不做位逆序，都按数字逆序。
2. 末层改为"提前终止 + 叶子小多项式积"（思路 4），与现有 lane 内末 3 层方案做同轮 A/B。
3. 长度选择组合两种手段：短尾修正（思路 5）和奇数叶子（思路 3），后者给 3·2^k 一条免写 radix-3 内核的备选。
4. 根表采用 n/8 对称压缩加编译期或 .rodata 生成（思路 7），直接降低 fresh call 的建表成本。shear 旋转（思路 9）只值得做一次短实验。

许可：HintFFT 和 HyperInt-mini 是 MIT；KACTL 是 CC0；cp-algorithms-aux（adamant 的 cp-algo）是 **CC-BY-SA-4.0**，只能借思路并注明出处，不能复制代码；duck.ac 和 LC 上的提交没有声明许可。
