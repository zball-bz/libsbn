# 双精度 FFT 大整数乘法引擎调研：gwnum、Mlucas、y-cruncher 及其他（供 pq16new 参考）

2026-10-21。目标：libsbn v4 新 FFT 引擎，Zen 5 AVX-512，复数长度先做 2^9..2^18，混合基数 M·2^k（M ∈ {3,5,7}）。

标注：
- **【事实】**：来源原文写明，或我读源码注释后确认的内容。
- **【推断】**：我的推理。
- **【实测】**：libsbn_v4 `bench/runs` 下已有的收据。

许可：
- Prime95/gwnum：Mersenne Research 许可，含 GIMPS 奖金条款。
- Mlucas、gpuowl：GPL-3。
- genefer22：MIT。

源码只用来理解，本文只记思路，不含任何第三方代码。

## 0. 结论先行

1. **旋转因子用比值形式，把复乘并进蝶形的 FMA。**
   - gwnum、Mlucas（AVX-512 默认）、gpuowl 三家都这样做。存的是 (sin, cos/sin)、(cos, sin/cos) 或 tan 加余弦比；表的大小和普通形式一样，每个根仍是两个 double。
   - 效果：一个带非平凡旋转因子的 radix-2 蝶形从 8 条运算降到 6 条（−25%），而且全部是 FMA。
   - 这和我们实测的 y-cruncher 画像吻合：浮点运算少 23–30%，FMA 约为乘法的 3 倍。
2. **用共轭对（DJB）根。** radix-8 块的 7 个输出根只需存 4 组值（±1、±2、±3、4）。这正好绕开 `2026-10-21_pq16tw` 里"存 7 个根、表大 75%、访存变慢"被否决的原因。
3. **两趟结构（four-step）。**
   - 块内的旋转因子对所有块相同，是常驻 L2 的小表；只有跨趟旋转因子每个点不同，用"固定表 × 延迟组"或双表乘积在运行时生成。
   - L2 放不下的长度，一次乘法共扫 4 趟：A 第一趟、B 第一趟、合并的第二趟（正变换、逐点、逆变换）、逆变换第一趟加进位。不是每一级扫一次。
4. **布局。**
   - 每 128 字节放 8 个实部和 8 个虚部。
   - 第一趟按列向量化：一个 lane 是一列。这样块内旋转因子是广播标量。
   - 整块拷进连续的 scratch 区再算。
   - 每 4 KB 插 64 字节（gwnum），或每 8 KB 插 64 字节（Mlucas）。填充从第一天起就写进索引函数。
5. **进位。**
   - 每个 lane 一条独立的进位链；块尾的进位存进一张表，稍后加到下一块的前几个字（gwnum 的 partial normalization，gpuowl 的 stairway）。
   - 逆权重和缩放放进舍入前的 FMA；舍入用 3·2^51 魔数。
6. **精度。**
   - GIMPS 的位宽（1K 双精度 21.9 位，512K 双精度 19.4 位）是在"数据像随机数，并且运行时检查舍入误差（ROE）"的前提下得到的。
   - 对最坏输入安全的库，长度每翻一倍要少用约 0.5 位，GIMPS 的数据只掉约 0.3 位。y-cruncher 就是前者：比 gwnum 少 1.7–3.7 位（第 5 节）。

## 1. Prime95 / gwnum（George Woltman）

来源：Prime95 30.19b21 源码包（https://www.mersenne.org/download/ ，`p95v3019b21.source.zip`），读的是 `gwnum/tutorial.txt`、`gwnum.c`、`gwtables.c`、`gwdbldbl.cpp`、`zr4dwpnpass1sc.mac`、`zr4dwpnpass2.mac`、`zr8.mac`、`zr64.mac`、`znormal.mac`、`zmult.mac`、`mult.asm`。

### 1.1 两趟结构，每趟做几层

**【事实】tutorial.txt 的说法：**
- 小 FFT 是 single-pass：数据留在 L2，读一次、写一次。
- 大 FFT 分两趟，"pass 1 … gets about half of the FFT done"。
- 一次平方要 3 次读写：
  1. 前一半正变换；
  2. 后一半正变换、逐点平方、前一半逆变换；
  3. 后一半逆变换和归一化。
- 选项 `GWMUL_STARTNEXTFFT` 把下一次乘法的前一半正变换并进归一化那一趟，平方降到 2 次读写。不用它时，时间是用它时的 1.22 倍。

**【事实】AVX-512 实现：**
- FFT 长度 = PASS1_SIZE（实数个数）× PASS2_SIZE（复数个数）。
  - PASS1_SIZE 有 128、192、640、768、896、960、1024、1152、1280、1344、1536、1920、2048、2304、3072。
  - PASS2_SIZE 的宏从 64 到 9216，例如 1600 = 25·64、2240 = 35·64、3136 = 49·64、3584 = 56·64。
- 源码注释："All memory examples are for 10 complex levels done in pass 2"。即第一趟约 6–10.6 层，第二趟约 10–13 层。
- 第二趟的 L2 预算 = 2 × 块数据（当前块加下一块）+ 固定 sin/cos 表（约为块数据的一半）。例子：
  - 4096 点：数据 64 KB、表 34 KB，至少要 162 KB 的 L2；
  - 8192 点：至少 321 KB。
- 第一趟 128 实数、clm = 1 时，工作集约 30 KB，放得进 L1。
- `mult.asm` 的 AVX-512 表：
  - 注释写明 "Target a 1MB L2 cache size"；
  - Ryzen 上，"one-pass"（第一趟只是 2 个实数的包装，加一个标准的第二趟）一直用到 48K 个双精度（384 KB）；
  - 两趟实现从 40K 起参加竞争；
  - 同一长度有多种实现，由 gwbench 按 CPU 实测挑选。

**【推断】换到我们的长度：**
- 2^9–2^14 复数点（不超过 256 KB）：一趟，全部在 L2。
- 2^15–2^18（0.5–4 MB）：两趟。第一趟 2^5–2^6 点，在 L1；第二趟 2^12–2^13 点，在 L2。

### 1.2 基数和寄存器

**【事实】**
- 第一趟是 "primarily radix-8 DJB r4dwpn FFT"。例如 128 实数的第一趟：4 层 sixteen_reals 加 3 层 eight_complex。
- 第二趟外层用 radix-16、8、5、7：
  - 1600 点：两次 radix-5，再做 25 个 64 点；
  - 3584 点：radix-7、radix-8，再做 56 个 64 点。
- 第二趟最内层是 radix-64，原注释："eight-complex forward FFT, swizzle, eight-complex-with-square, swizzle, eight-complex inverse FFT. No floating point operations are saved, but we do eliminate 32 loads and 32 stores"。正变换、逐点、逆变换都在 32 个 zmm 寄存器里做完。
- 构件宏覆盖 radix 3、4、5、6、7、8、9、10、11、12、16、64。

**【事实】DJB 构件（`zr8.mac`）：**
- 8 点块在 DFT 之后乘 7 个根。
- 输出 (2,8)、(3,7)、(4,6) 两两共用同一个正弦（源码里叫 sine28、sine37、sine46），所以 7 个根只存 4 组。
- radix-8 的常数 √½ 预先乘进正弦："To reduce roundoff error, sine28 and sine46 are premultiplied by SQRTHALF"。
- radix-7 把正弦乘 0.975，每个构件省 2 个时钟。

### 1.3 旋转因子表

**【事实】`gwdbldbl.cpp`：**
- 所有 sin/cos 先用 QD 的 double-double 算，再舍入成 double。
- 多数表项存成 (sine, cosine/sine)。这样一次复乘 = s·[(a·cot − b) + i(b·cot + a)]：两条 FMA，外加一个乘 s，这个乘法可以并进下一步。
- 有一个专门的 `dderr` 例程，用来挑舍入误差最小的排列方式。

**【事实】`gwtables.c`：**
- 第一趟的前几层用只依赖 j 的固定小表；和组有关的部分推迟到第一趟最后一层，作为 8 或 12 个 "delay groups" 的表项（原文："We reduce our memory usage by using a fixed sin/cos table in the first FFT levels"）。
- 第二趟的表所有块共用，"same as for a traditional radix-4 FFT"。
- 负循环（2^N+1）的 roots-of-−1 预乘因子和列权重合并成一个表项；2/N 并进逆列乘数。
- IBDWT 的权重拆成"列乘数 × 组乘数"，另有 fudge 标志；big/little 标志表按 8:1 压缩。

### 1.4 数据布局与填充

**【事实】**
- 数据以 128 字节的 "double cache line" 存放：8 个实部加 8 个虚部。
- 第一趟每次处理 clm（1、2、4 或 8）× 8 列。先把这些列拷进连续的 scratch 区，在那里做逆变换、归一化、正变换，再拷回。
- AVX-512 的填充：
  - 第二趟大小为 3072、3584、3840、4096、5120、5376、6144 或 ≥ 7168 时，每 4 KB 插 64 字节，第二趟块之间再错开 −64 字节；
  - 注释说明是实测选的："+64 was bad for 7680,clm=2 since 1951 cache lines mod 64 = 31 causing 4KB overlaps"。
- 进位表、scratch 区和归一化表连续分配，原注释是 "for better distribution of data in the caches"。

### 1.5 进位与归一化

**【事实】** 归一化在第一趟里完成，顺序是：
1. 做完逆变换的最后几层；
2. 乘逆权重（原注释："apply the inverse group multiplier here … for free via FMA"）；
3. 舍入：用 3·2^51 魔数。注释比较了四种舍入方法，选了 vrndscale 版，因为 32 个寄存器足以藏住它的延迟；
4. 算进位；
5. 乘权重；
6. 做正变换的前几层。

**【事实】** 进位的处理：
- zmm0–7 存 8 组进位，是并行的多条链。
- 块尾的进位写进进位数组，"to be processed later"：由 `zgw_carries` 加到下一块的前 4–6 个字上（"carries spread over 4/6 words"）。
- 因此每个字都要留出容纳进位的位数；选 FFT 长度时会检查这一点。
- 同时顺便记录最大舍入误差（maxerr）。

### 1.6 精度模型与零填充

**【事实】`gwnum.c` 的输出位数模型（平衡表示）：** 2·(b−1) + 0.6·log2 N 位，模数为 k·b^n+c 时再加 log2 k + 1.7·log2 c。其余经验修正：
- 无理权重的平均误差约为有理权重的 2 倍，相当于输出多 1 位；
- 零填充（上半为零）每字可多用约 0.3 位；
- 任意模数走通用约化，FFT 要能容纳 2·位数 + 128 位。

**【事实】tutorial.txt 的提醒：**
- 选长度的前提是"数据像随机数"。
- 病态数据可以让舍入误差超过 0.5，例如 Fermat PRP 的前 20–30 次平方；这时要改用 `gwmul3_carefully`。
- 舍入误差超过 0.4 左右就应该换更长的 FFT。

**【事实】AVX-512 Mersenne 上限（`mult.asm` 中的 PRCSTRT，每个双精度的位数）：**

| 双精度个数 | 1K | 2K | 8K | 16K | 32K | 64K | 128K | 512K | 1M |
|---|---|---|---|---|---|---|---|---|---|
| 位数 | 21.92 | 21.57 | 21.01 | 20.69 | 20.51 | 20.20 | 19.96 | 19.36 | 19.10 |

## 2. Mlucas（Ernst Mayer）

来源：https://github.com/primesearch/Mlucas （`src/mers_mod_square.c`、`Mdata.h`、`platform.h`、`get_fft_radices.c`、`radix16_dif_dit_pass.c`）和 README https://www.mersenneforum.org/mayer/README.html 。

**长度和基数（【事实】）：**
- 长度为 k·2^n，k ∈ {1, 3, 5, …, 15}。
- 基数组合存在 `mlucas.cfg` 里（例：512M 用 1024, 16, 16, 32, 32），由自测时间选出。

**每次迭代的结构（【事实】）：**
1. 正变换的第 2 到第 S−1 趟；
2. 正变换最后一趟、实/复 wrapper、逐点平方、逆变换第一趟，一起做；
3. 逆变换的中间几趟；
4. 逆变换最后一趟、逆 DWT 权重、进位（带 ROE 检查）、正 DWT 权重、正变换第一趟，"in a single pass through the data"。

第 1–3 步按长度为 n/radix0 的连续块各自独立完成（`mers_process_chunk`）。实信号的 wrapper 要把镜像的两块配对，所以一次处理两块。实际效果也是两趟。

**填充（【事实】）：**
- 每 2^DAT_BITS = 1024 个双精度（8 KB）后插 2^PAD_BITS 个；AVX-512 下是 8 个，即 64 字节。
- 原注释称之为 "cache-and-bank-conflict-avoiding array padding"。
- SIMD 布局 RE_IM_STRIDE = 8，和 gwnum 一样是 8 个实部加 8 个虚部。

**旋转因子（【事实】）：**
- 两张表 rt0 和 rt1，各约 √N 大，用 128 位的 qfloat 计算；用时做一次复乘得到实际的根。
- AVX-512 的 radix-16 DIF 默认用 "Tangent-DIF"：存 tan = s/c 和余弦比（c3/c1、c5/c1、c6/c2、c7/c3 等），在向量里批量求倒数得到。原注释："FMA-based version replaces sine terms with tangents"。
- radix-1024 的进位循环专门处理 tan 在 π/2 处的奇点。

**进位步（【事实】）：**
- DWT 权重按递推链生成，链长可选 long、medium、short、hiacc。
- ROE ≥ 0.4375 时自动换更短的链，或者换更长的 FFT。

**位宽启发式（【事实】）：**
- 公式：Wbits = ½·(53 − c − ½·(log2 N + log2 log2 N) − 1.5·log2 ln ln N)。用 FMA 时 c = 0.4，否则 0.6，所以 FMA 约多给 0.1 位。
- 数值：1K 22.26、4K 21.59、16K 20.96、64K 20.35、256K 19.76、512K 19.46 位/双精度。和 gwnum 的表相差不到 0.3 位。

## 3. y-cruncher（Alexander Yee）

### 3.1 公开资料

来源：https://numberworld.org/y-cruncher/internals/multiplication.html 和 https://numberworld.org/y-cruncher/version_history.html 。

**【事实】结构：**
- 复数到复数的 FFT，加 right-angle convolution；radix-4 和 split-radix；长度 2^k、3·2^k、5·2^k。
- 用 SIMD 和 FMA；需要预先算好的旋转因子表。

**【事实】适用范围和代价：**
- "handles medium sized products from a few hundred digits up to what fits in CPU cache"。
- "The memory cost is actually super-linear"：长度越大，每点能装的位数越少。
- FFT 受带宽限制；NTT 受计算限制，内存只要 FFT 的一部分。

**【事实】精度策略：**
- "empirically correct for worst case"：先找最坏输入，再留余量。
- 可证明的误差界要把长度加倍。
- 结果用模 2^61−1 校验。
- 页面明确指出，Prime95 那种平衡表示加随机抵消的做法，对构造出来的输入会失效。

**【事实】版本：**
- v0.8.5（2024-07）加入 FFTv4："a new floating-point FFT implementation … improves performance by a few %"。
- 压力测试里 SFTv4 是 "Small In-Cache FFTv4"（见本机 `Command Lines.txt`）。

### 3.2 我们的实测

收据：`2026-10-20_yc_fftsize`、`2026-10-20_yc_precision`、`2026-10-21_yc_mul`。

**代码构成：**

| 部分 | 大小 | 说明 |
|---|---|---|
| 大变换内核 | 435 KB | 256 个函数 |
| 小变换内核 | 98 KB | 47 个函数 |
| 整数与 FFT 数字的转换 | 152 KB | 独立的一趟 |
| FFTv4 合计 | 756 KB | |

- 内核大多约 3 KB，每个含 120–144 条 FMA。
- 根表在运行时建，11.2 MiB。

**运行情况：**
- n = 4096 limb 时，时间 54% 在小变换内核，28% 在大变换内核，15% 在设置和驱动。
- 形状表的字段是（基数 1/3/5/7，每点位数，log2，是否平衡）。基数 7 也在其中，所以公开页面列的长度已经过时。
- 同一种位宽，它能用到的最长长度约为我们的一半；最坏误差约 0.1。
- 每个操作数超过约 7616 limb 就改走 NTT/整数代码；在 7512 → 7845 处有 ×1.63 的台阶。

### 3.3 推断

- **"大变换 / 小变换"和 gwnum 的两趟是同一个思路。** 小变换是 L1/L2 里完整的子 FFT，SFTv4 压的就是这一部分；大变换是带跨块旋转因子的外层趟。
- **转换单独成一趟。** 这样 152 KB 就覆盖所有位宽，代价是多一趟访存；数据在 L2 里时这一趟几乎不花时间。
- **运算少 23–30% 最可能来自"比值形式旋转因子 + 共轭对根"。** 三家开源实现都这样做。FMA 约为乘法 3 倍，也正是"tan 形式复乘是 2 条 FMA，再加少量乘 c 的缩放"的样子。
- **改走 NTT 的原因：**
  - 对最坏输入安全时，长度每翻一倍要少用 0.5 位；乘积约 15k 个字时，每个双精度只能装 16–17 位，约 2 位/字节。
  - 3 素数的 63 位 NTT 约 3.5 位/字节，而且 Zen 5 有 IFMA。
  - 所以 NTT 在访存和运算两方面都占优。

## 4. 其他实现

### gpuowl / PRPLL（Mihai Preda，https://github.com/preda/gpuowl ，GPU，但设计和我们最接近）

**【事实】结构：**
- 三维分解：WIDTH × MIDDLE × HEIGHT。
- carryFused 内核一次完成 "fftW, carryA, carryB, fftPremul"，用 "stairway forwarding" 把进位从一个工作组传给下一个。
- tailSquare/tailMul 一次完成 HEIGHT 方向的 FFT、逐点乘和逆 FFT。

**【事实】旋转因子（`TrigBufCache.cpp`）：**
- 存成 (cos, sin/cos)，并用余弦比 c3/c1、c5/c1 等。
- 小角度存 "fancy" cos−1，以提高精度。
- 从 long double 舍入时，尽量让 c² + s² = 1 成立。
- 尾部旋转因子有三种取法（`TAIL_TRIGS`）：全部读表、部分读表加一次复乘、全部现场计算。按 GPU 的双精度吞吐和带宽选择。
- big/little 标志由每字位数的小数部分现场算出，不读表。

**【事实】小 DFT 运算数（`FFT.md`）：**

| 点数 | FMA | 加法 |
|---|---|---|
| 3 | 6 | 6 |
| 5 | 12 | 24 |
| 7 | 10 | 62 |
| 8 | 4 | 52 |
| 16 | 28 | 124 |

可以作为我们 DFT 核运算计数的下限参照。

### Glucas（https://glucas.sourceforge.net/glucas/Glucas-internals.html）

**【事实】**
- 正变换最后一步、逐点平方、逆变换第一步由同一个例程完成。
- 逆变换最后一步、逆 DWT、归一化、减 2、DWT、正变换第一步全部在 `ynorm_*` 里完成。
- 每字 19–20 位，平衡表示。

### genefer22（Yves Gallot，https://github.com/galloty/genefer22 ，`src/transformCPUf64.h`）

**【事实】**
- CPU 双精度变换分 pass 1（n_io 个复数，随 N 取 64、256、1024 或 4096）和 pass 2/3。
- 每行 n_io 个复数后留一段 gap，AVX-512 下是 128 字节。
- 以 radix-4 为主，必要时用 radix-8；做负循环卷积（b^(2^n)+1）。

### FLINT fft_small（Dan Schultz，https://fredrikj.net/blog/2023/04/flint-furnished-with-faster-fft/）

**【事实】**
- 这不是浮点 FFT：它是 NTT，素数不超过 50 位，模运算用双精度 SIMD FMA 做，多个素数之间用 CRT 合并。
- 需要 AVX2 或 NEON。
- 用于约 1 万位以上的整数乘法和 Arb。

**【推断】** 它是"用浮点单元做精确 NTT"的路线，正好覆盖 y-cruncher 改走 NTT 的那个区间。

### 没有自己双精度 FFT 的库

- **【事实】** GMP-ECM 的 `Fgw.c` 直接调用 gwnum；Arb 从 FLINT 3 起用 fft_small。
- **【推断】** MPFR 走 GMP 的 mpn 乘法。
- CUDALucas 依赖 cuFFT。可借鉴的大概只有分两步的归一化，这一点没有核对源码，置信度低。

## 5. 每个双精度能装多少位

| 双精度个数（复数点） | gwnum（Mersenne，随机数据） | Mlucas 公式（FMA） | y-cruncher FFTv4（最坏输入安全，我们解出的表） | 差（gwnum − yc） |
|---|---|---|---|---|
| 1536（768） | 21.73 | 22.06 | 平衡 20 位（基数 3） | 1.7 |
| 5120（2560） | 21.17 | 21.49 | 平衡 19 位（基数 5） | 2.2 |
| 16384（8192） | 20.69 | 20.96 | 平衡 18 位 | 2.7 |
| 65536（32768） | 20.20 | 20.35 | 平衡 17 位 | 3.2 |
| 约 256K（131072） | 19.71 | 19.76 | 平衡 16 位 | 3.7 |

**【推断】**
- 差距随长度增长，大约每翻一倍多 0.5 位。
- 原因：随机数据下输出系数按随机游走增长，gwnum 的模型是 0.6·log2 N；最坏输入下系数同相相加，按 1.0·log2 N 增长。
- 我们的乘积是有理权重加零填充。按 gwnum 的经验修正，随机模型下还能比上表多约 0.5 + 0.3 位；对最坏输入安全的库用不上这部分。
- 我们 PQ16 每种位宽能用到 y-cruncher 约 2 倍的长度，相当于多约 0.5 位。

## 6. 对 pq16new 的建议

### 6.1 比值形式旋转因子 + 共轭对根 + 常数预乘

- **收益：**
  - 非平凡旋转因子那几级的运算少约 25%。
  - radix-8 每组只存 4 组根值，就能得到 7 个输出根；√½ 可以并进表里。表不比现在大。
- **风险：**
  - tan 在 π/2 附近发散：要按八分圆在 tan 和 cot 之间选，乘 ±i 不花代价。
  - 缩放因子 c 要沿路径累乘，需要余弦比表，代码更复杂。
  - 舍入特性改变，要重扫包络。
- **验证：** 先用 `r8map` 式的恒等式核对，再跑现有的包络扫描。

### 6.2 两趟结构 + 块间共用的小表 + 跨趟根现场生成

- **收益：**
  - 根表从现在的 MB 级（6.1 MB 静态表）降到几十到几百 KB。第二趟的表约为块数据的一半；第一趟用固定表加延迟组。
  - L2 放不下的长度，每次乘法 4 趟，不再是每级一趟。
- **风险：**
  - 现场生成跨趟根，每点多一次复乘，约多 2–3% 的浮点运算。
  - 双表乘积约有 1 ulp 的误差，要算进包络。

### 6.3 布局

**做法：**
- 每 128 字节放 8 个实部和 8 个虚部。
- 第一趟按列向量化：lane 是列，块内旋转因子用广播。
- 整块拷进连续的 scratch 区。
- 每 4 KB 加 64 字节填充，块与块之间再错开。
- 根表与 scratch 的页内偏移固定。我们已经踩过 4K 混叠。

**收益：** 消掉 2 的幂步长造成的缓存组冲突。pq16tw 里"先按组再按块"慢 1.5–2 倍，就是这个原因。

**风险：** 索引计算变复杂；解码和编码都要知道填充的位置。

### 6.4 融合编码与变换

**做法：**
- 第一趟正变换的前端直接读 limb，在这里解码并乘权重和预乘因子。
- 第一趟逆变换的末端做舍入、进位和编码。
- 第二趟里正变换、逐点、逆变换都不离开寄存器或 L1，也就是 gwnum 的 radix-64 做法。

**反例：** y-cruncher 把转换做成独立的一趟。

**建议：**
- L2 放得下的长度，用独立的转换趟：代码小，也容易测。
- L2 放不下的长度，在第一趟里融合。
- 两种做法用同一次运行里的 A/B 来决定。

### 6.5 进位

**做法：**
- 每个 lane 一条进位链。
- 块尾的进位存进一张表，再补到下一块的前 2–4 个字。

**收益：** 去掉串行的进位链，也为以后多线程做好准备。

**风险：** 每个字要留出进位扩散的头部空间，而且这部分必须写进包络。

### 6.6 运行时校验

**做法：** 二选一，或者都做。
- 舍入时顺便取 max|x − round(x)|，gwnum 和 Mlucas 都这么做；
- 像 y-cruncher 那样做模 2^61−1 校验。

**收益：** 准入阈值可以放宽，或者在边界长度上多用 1 位。

**风险：** 必须有回退路径：校验失败时，用更长的形状重算。

### 6.7 精度细节

- 根用 double-double 生成，并挑舍入误差最小的排列。
- 小角度存 cos−1。
- 用平衡数字。
- 用 FMA，约多 0.1 位。

### 6.8 基数和内核

- **第二趟：** 外层先做 radix-3/5/7，再做 radix-16/8；最内层是 64 点的寄存器核，一次做完正变换、逐点和逆变换。
- **第一趟：** 用 radix-16/8。
- **注意：**
  - pq16tw 已经发现，64 点叶子被浮点调度器卡住：依赖链太长。
  - gwnum 也承认 radix-64 "no FP ops saved"，寄存器核的收益只来自少访存。
  - 所以寄存器核要配合"两组交错"或"缩短依赖链"一起设计。

## 7. 参考文献

- Prime95 源码：https://www.mersenne.org/download/ （p95v3019b21.source.zip，gwnum 目录）
- Mlucas：https://github.com/primesearch/Mlucas ；README：https://www.mersenneforum.org/mayer/README.html
- y-cruncher：https://numberworld.org/y-cruncher/internals/multiplication.html ；https://numberworld.org/y-cruncher/version_history.html
- gpuowl：https://github.com/preda/gpuowl （FFT.md、src/cl/carryfused.cl、src/TrigBufCache.cpp）
- Glucas：https://glucas.sourceforge.net/glucas/Glucas-internals.html
- genefer22：https://github.com/galloty/genefer22
- FLINT fft_small：https://fredrikj.net/blog/2023/04/flint-furnished-with-faster-fft/
- djbfft（exponent −1 split-radix）：https://cr.yp.to/djbfft.html ；Bernstein, "The tangent FFT"：https://cr.yp.to/arith/tangentfft-20070919.pdf
- Crandall & Fagin, "Discrete weighted transforms and large-integer arithmetic", Math. Comp. 62 (1994)
- Percival, "Rapid multiplication modulo the sum and difference of highly composite numbers", Math. Comp. 72 (2003)
- Linzer & Feig, "Implementation of efficient FFT algorithms on fused multiply-add architectures", IEEE Trans. Signal Processing 41 (1993)
- 本仓库收据：libsbn_v4 `bench/runs/2026-10-20_yc_precision`、`2026-10-20_yc_fftsize`、`2026-10-21_yc_mul`、`2026-10-21_pq16tw`
