# pq16new 文献调研：v4 双精度复数 FFT 引擎的设计依据

日期 2026-10-21。标记：**[已确立]** = 有出处（URL 见文末编号）；**[推断]** = 我根据出处和今天的测量推出来的，需要实测。未粘贴任何第三方代码。

## 0. 结论速览（按预期收益排序）

1. **四步布局 + 竖向 SIMD 的 column FFT（DFT_R ⊗ I_8）**。八条 lane 是八个相邻列，所有 lane 共用同一个 twiddle：用 `{1to8}` broadcast 内存操作数，不占寄存器，表也只有 O(R+C) 项。这正好对着今天的诊断：大 stage 受内存和表带宽限制，7 个根加 8 个数据向量会 spill。[推断，依据 1,2,22]
2. **对角 twiddle 不再存表**。改用锚点（两级 coarse×fine）加深度 ≤ 8 的短递推，或者 Bailey 的 "dynamic block"。精度代价约 0.03–0.2 bit/digit。[推断，依据 1,2,11]
3. **核按管线端口平衡，不按总 flop 数**。Zen 5 每周期 2×FADD + 2×FMA。当前 radix-2^3 的 FADD:FMA 正好 1:1；真 radix-8 把省下的操作全省在 FMA 管线上，FADD 反而增加，所以理论上慢约 8%，和今天测到的慢 2–7% 一致。应该用 FMA 形式的 butterfly 吸收加法。[推断，依据 26,16,18]
4. **plus ring 和全积改用 right-angle（negacyclic）卷积**。在四步布局里，twist 的列因子可以并进对角，零成本，也不需要 mirror 配对。[已确立的原理 14,11；四步合并是推断]
5. **padding 和平面偏移**：Zen 5 的 L1D 有 64 set，L2 有 1024 set；pad p 取奇数条 cache line，或 p=2 配合 2 条 line 宽的 slice；p 不要取 4 的倍数。另外考虑 TLB（96 项）。[推断，依据 25]
6. **误差账要显式包含 twiddle 项 β**。按 Percival 的最坏界，16-bit digit 在 2^18 复点下不能"证明"安全；余量必须用 unlucky 输入来测，不能只用随机输入。[已确立 11；对我们的含义是推断]

## 1. 四步/六步 FFT 与缓存

**[已确立]**
- Bailey 1990 [1] 的四步法：先做 n2 个 n1 点 FFT，乘对角 e^{±2πi jk/n}，转置，再做 n1 个 n2 点 FFT。只需对外存做 3 次遍历，而且第 2 步可以在第 1 步的数据块还在内存/缓存里时就做完。六步法多两次转置，他称之为 "typically the chief bottlenecks"。Bailey 还主张实部、虚部分开存储。
- 同一篇 [1] 的 dynamic block 方案：U(j+ra,k+sb)=U(j,k)·U(j,sb)·U(ra,k)·U(ra,sb)。表总量只有 8√n，内层循环多一次复乘，在 Cray 上运行时间增加约 5%，"accuracy … is excellent"。
- Johnson–Frigo [2]：radix-√n 的一步分解（即四步）是 cache-optimal 的，Θ(n log_Z n)。FFTW 只在 n≳2^20 时才用一次。power-of-two stride 在相联度有限的缓存里会冲突，FFTW 的对策是拷到小 buffer、loop interchange 等，对 2^13<n<2^20 最要紧。FFTW 的 `dftw-genericbuf` 把 buffer 行距取 r+16 个复数 [4]（源码里没写原因）。
- F24 论文 [15] 用 padding 避免大 power-of-two stride 造成的 cache thrashing。它指出 forward 用 DIF、inverse 用 DIT 就不需要 bit reversal，否则 bit reversal 要占 10–20% 的时间。
- Takahashi [23]：multicolumn FFT 中单列 FFT 一旦超过 cache，性能会明显下降，这是 block six-step/nine-step 的出发点。

**[推断] 对我们意味着什么**
- 今天的大 stage 表约为 N/4×4×16 B = 16N 字节，和数据本身（split 格式 16N B）一样大，所以工作集翻了一倍。四步之后，column/row 表只有 (R+C) 量级、几 KB，对角改为生成，工作集减半，L2 驻留区间往上移一档。plan 生成从 O(N) 降到 O(√N)，fresh-call 计时会直接受益。
- **转置可以全部省掉**：卷积不关心频谱顺序。forward 按转置顺序输出 [k_r][k_c]，pointwise 照此执行，inverse 也按同一顺序读入；中间那次转置由原地的 strided column FFT 代替。duck.ac 的做法就是这样。
- **对角放在哪里**：建议融合在 column pass 写回之前。column pass 受内存限制，FP 有空闲；row pass 在 L1 内，FP 更紧。
- **N=2^18 的形状**：R=C=512 时，一个 8 列的 column block 是 512 行 × 128 B = 64 KB，超过 48 KB 的 L1，所以 column FFT 内部要在 L2 中分两段。另一种取法是 R=64、C=4096：column block 只有 8 KB，留在 L1，只触及 64 个页（小于 96 项的 L1 DTLB）；长度 4096 的 row FFT（64 KB）放在 L2 里再做一次 64×64 四步。两种取法对 L3 都是读写各 2 次，只能实测决定。
- **每次乘法的数据遍历**：a 的 column pass、b 的 column pass、一次融合 pass（row FFT、pointwise、inverse row FFT 合在一起，按行对进行），最后 inverse column pass 加 carry emit。合计约 4 次全量遍历。

**Padding（Zen 5，[推断]，缓存参数来自 [25]：L1D 48 KB 12-way，L2 1 MB 16-way）**
- L1D 有 64 个 set（地址位 11:6），每 way 4 KB；L2 有 1024 个 set（位 15:6），每 way 64 KB。
- 设行距 S=64·(L+p) 字节，L 为行数据占的 line 数（64 的倍数时最坏），p 为每行 pad 的 line 数。第 r 行的 L1 起始 set = r·p mod 64。若每行访问 w 条相邻 line（split 格式取 8 列时 w=1；AoSoA 或取 16 列时 w=2），需要 gcd(p,64) ≤ w，slice 才能铺满 64 个 set。B 行的块每个 set 占 B·w/64 条 line，必须 ≤12，还要给表和栈留余量。
  - 例：w=2、B=256 时每 set 8 条，可以。
  - 反例：p=2 但 w=1（16-double 的 pad 却只取 8 列）时只用到 32 个偶数 set，L1 的有效容量减半。
- L2：L=64、p=1 时 65r mod 1024 对所有 r<1024 互不相同，可以。p=2 时只落在 512 个偶数 set 上，靠 w=2 补满。避免 p≡0 (mod 4)。
- 实/虚分平面存放时，两个平面的基址错开 1 KB（16 个 set，mod 4 KB），这样同一列的 re/im 不会落在同一 set。Intel 上这样也能避开 4K aliasing：MOB 只比较地址低 12 位，相差 4 KB 整数倍的 load/store 会被误判为相关，load 要重发，约 5 cycles [27]。**Zen 5 上我没有找到这方面的公开文档或测量**，要用我们的 pmu 扫描 p 和平面偏移来确认。
- 可选布局 **AoSoA**：每 128 B 放 [8 re][8 im]。只有一个数组，w=2，正好配合相邻行预取，页数和 TLB 项都减半。
- TLB：Zen 5 的 L1 DTLB 96 项、L2 DTLB 4096 项 [25]。行距 ≥4 KB 时，column pass 每一行都是一个新页；R=512（split 格式两个平面共 1024 页）意味着几乎每次访问都 L1 DTLB miss。2 MB 页可以消除这个问题，但 storage 属于 caller，plan 只能建议对齐或 madvise；另一个办法是取 R≤64。

收益：表流量和工作集减半，column pass 零 shuffle。风险：column block 和 TLB 的组合要按 N 逐一调；padding 会改变 storage 查询的结果。

## 2. Twiddle 生成：表大小与精度

**[已确立]**
- Johnson–Frigo [2]：FFT 误差界最坏 O(log n)、平均 O(√log n)，前提是 twiddle 精确。大多数递推的误差按 O(√n)、O(n) 甚至 O(n²) 增长：反复乘 e^{iθ} 是 O(n)；用 −2sin²(θ/2) 计算 e^{iθ}−1 的改进递推（Singleton）仍是 O(√n)；对数增长的递推要存储并更新 Θ(log n) 个值（Buneman 1987，Tasche–Zeuner 2002 [8]）。FFTW 用两张 Θ(√n) 的表，"usually fewer than 3" 次复乘得到任意 ω^k。
- FFTW `trig.c` [3]：W0 表 2^twshft 项，W1 表 n/2^twshft 项，分别用索引的低位和高位查，1 次复乘组合。计算用 `trigreal`，有 long double 或 __float128 时就用它。调用 cos/sin 之前先用整数把角度精确约化到 1/8 圈以内。
- PocketFFT [7]：同样是两张约 √(n/2) 的表，T=double 时在 double 下组合，也做八分圆约化。每个 pass 存 w^{j·l1·i}（j<ip）的全表。
- FFTW accuracy 页 [6]："Inaccurate twiddle factors are the most likely reason for the inaccuracy of an FFT routine"。页面列出了多个因 O(√N)/O(N) 递推而精度差的库。
- FFTW genfft 的 twiddle policy [5]：除 load-all 外，log2 只加载 w^{2^k}，其余用 w^{x+y}=w^x·w^y 算出；log3 类似。也就是"少加载、多计算"的 codelet 变体。
- Van Loan 1992 §1.4（凭记忆，未在线核实）：direct call 误差 O(u)；repeated multiplication 为 O(ju)；subvector scaling、logarithmic recursion、recursive bisection 为 O(u log j)。

**[推断] 误差预算换算**（基于 Percival Thm 5.1 的一阶展开 [11]，见 §5）

每一级的贡献约为 ε（加法）+ c_mul + β。c_mul 不用 FMA 时是 √5ε [12]，用 FMA 的朴素算法是 2ε [13]；β 是 twiddle 的绝对误差，正确舍入时为 ε/√2。因此用 FMA 时每级约 3.7ε。N=2^18 共 18 级，下表只把其中一级（四步对角）换成生成的 twiddle。误差正比于 W²，所以每 digit 的损失 = ½·log2(1+增量)：

| 对角生成方式 | β_diag | 界的增量 | 每 digit 损失 |
|---|---|---|---|
| 正确舍入的表 | 0.7ε | 0 | 0 |
| 两级 coarse×fine，FMA 复乘 | ≈3.4ε | +4% | 0.03 bit |
| 锚点 + 递推，深度 d=4 | ≈14ε | +20% | 0.13 bit |
| d=8 | ≈25ε | +37% | 0.22 bit |
| d=16 | ≈47ε | +69% | 0.38 bit |
| d=32 | ≈90ε | +134% | 0.61 bit |

表中递推每步按最坏情况线性累加 ≈2ε+β_ratio；rms 大约按 √d 增长。反过来，如果 18 级**全部**用两级 twiddle，界会增加约 73%（约 0.4 bit）。

**建议**
- column/row 子 FFT 的每个 pass 用正确舍入的小表，用 long double 或 double-double 生成。可以像 duck 那样存 w、w²、w³，也可以只存 w、用 FMA 现算 w² 和 w³（log2 风格）；这部分多出来的复乘落在 FMA 管线上，见 §3。
- 对角：每 8m 列设一个标量锚点（两级查表，e=c0·k mod N，对任意 N 都适用，包括 M·2^k）；lane 向量乘以 ratio，链深 m≤4–8，绝不要让一条链贯穿整行（512 列/8 = 64 步）。ratio 也用高精度算好再舍入。Singleton 的 sin² 形式只对小角度有用，对角的 ratio 角度大，不需要。

## 3. Radix 与 kernel 结构

**Zen 5 [已确立，26/25]**
- 每周期 2×512-bit FADD 加 2×512-bit FMA/FMUL。
- 原来 1-cycle 的 SIMD 指令现在都是 2 cycle；FADD 只有在接收前一个 FADD 转发时才是 2 cycle，否则 3 cycle。因此需要 ≥8 路 ILP。
- 跨 128-bit 的 shuffle 每周期 2 条，简单 shuffle 4 条。
- 每周期 2 load + 1 store，load 加 store 实测最多 2.5 IPC。
- gather 仍然弱；向量寄存器文件 384 项。

**按管线分开的操作数 [推断，我的推导]**：split 格式，一条向量指令计 1，单位是"每复向量每级"。

| kernel | FADD | FMA/MUL | 合计 | twiddle zmm 加载 |
|---|---|---|---|---|
| radix-2（1 次复乘） | 2.0 | 2.0 | 4.0 | 1.0 |
| radix-2^3（当前 r8，12 次复乘） | 2.0 | 2.0 | 4.0 | 0.33 |
| radix-4（3 次复乘） | 2.0 | 1.5 | 3.5 | 0.75 |
| 真 radix-8（7 次复乘，DFT8 52 加 + 4 乘） | 2.17 | 1.33 | 3.5 | 0.58 |
| radix-2 Linzer–Feig（6 FMA）[16] | 0 | 3.0 | 3.0 | 1.0 |

Takahashi [23] 给出的内层循环计数：radix-2/4/8 的 load+store 为 8/16/32，FP/内存比为 1.25/2.1/3.1。

- **结论 [推断]**：如果 vaddpd 不能发到 FMA 管线（Yee 写的 "2 FADD + 2 FMA = 4 IPC" 暗示是这样，要用 pmu 验证），吞吐由 max(FADD, FMA)/2 决定。当前 radix-2^3 是 1.0 cycle/(cv·lvl)，真 radix-8 是 1.08，所以变慢了。把加法吸收进 FMA：x0±w·x1 写成每个输出分量 2 条 FMA，或用 Linzer–Feig/Goedecker 的乘加平衡核 [16,18]，让 FADD:FMA≈1:1，radix-8 的下限约 0.875，即在 FP 受限的叶子里最多省约 12%。
- Linzer–Feig 预计算的 cot θ 在 W^0 处奇异。2026 年的 dual-select 方法 [17] 对每个 twiddle 在 tan 和 cot 之间选一个，使 |ratio|≤1（N=1024 时最坏 ratio 从 163 降到 1）。采用的话，要把 ratio 表的误差记进 β。
- **竖向 SIMD [已确立 22]**：A⊗I_ν 可以直接向量化，I⊗A 需要 stride permutation。column FFT 恰好是前一种。
- **寄存器 [推断]**：split 格式的 radix-8 要 16 zmm 数据和约 8–12 个临时寄存器；twiddle 走 `{1to8}` 内存操作数。radix-16 光数据就要 32 zmm，一定会 spill。所以 column kernel 以 radix-8 为主，余数用 radix-4/2；M∈{3,5,7} 用乘加平衡的 radix-3/5/7（Goedecker [18] 声称 "perfect balance of multiplies and adds"）。
- **genfft [2]**：用一个与寄存器数无关的 cache-oblivious 调度来排指令（Frigo 1999），作者关闭了 GCC 的部分重排；把所有常数变成正数带来 10–15% 加速，因为避免了重复加载常数。
- **叶子受延迟限制 [推断]**：两个独立叶子交错执行（row pair 正好提供两个）。8×8 转置每个平面 8 条 unpack（4/cycle）加 16 条 shuffle_f64x2（2/cycle），约 10 cycle，而且和 FP 争管线，所以每 64 点最多做一次。
- **Conjugate-pair split radix [已确立 21]**：每个 size-4 子变换只要 1 个 twiddle，twiddle 加载减半。在 4096 以上（带宽受限时）比普通 split radix 快；小尺寸更慢，因为共轭复制拉长了依赖链。它的 op 数与 split radix 相同；(34/9)n lg n 的变体 [19,20] 在实际中几乎拿不到收益。**[推断]** 四步之后表已经在 L1，收益会消失，优先级低。
- **Stockham 与 in-place**：in-place 的 DIF/DIT 本来就不需要重排 [15]。Stockham 需要 ping-pong 缓冲，工作集翻倍，正是我们要避免的；只在需要流式拷贝时考虑。

## 4. 实数输入输出与环积

- **当前做法**：两个相邻 digit 组成一个复点，做半长复 FFT，pointwise 里按 mirror 对（k 与 −k）unpack。每次乘法 3 个半长变换，加 O(N) 的 unpack（每对 1 次复乘、约 6 次加，外加 N/4 个 twiddle）。**[推断]** 在四步布局里，−k 落在行 −k_r mod R，所以天然按行对 (r, R−r) 处理，行 0 和行 R/2 与自己配对。duck.ac 的 row-pair 融合很可能就是为了这个 unpack。
- **Right-angle（negacyclic）[已确立 14,11,28]**：长度 N 的实 negacyclic 卷积（mod x^N+1）等价于复数 mod y^{N/2}−i。令 z_j = x_j + i·x_{j+N/2}，乘 θ^j（θ=e^{iπ/N}），就变成长度 N/2 的普通复 cyclic 卷积，结果是 c_j + i·c_{j+N/2}。不需要 mirror 配对，pointwise 完全局部。
  - Percival 证明 right-angle 的误差界只多一个因子 (1+√5ε)^3(1+β)^3。对 2M 位 base-10^4 的乘法，它的误差反而比零填充的直接乘法小，因为长度减半，少了一级 FFT。
  - pajenegod 2022 在 Codeforces 重新发现了这个方法（"mod x^n−i"），号称约 2× 加速。
  - 它直接给出 plus ring（mod 2^{bN}+1）；对零填充的全积，它和 cyclic 一样可用。minus ring 仍需要半长加 unpack。
- **四步中的合并 [推断，我的推导]**：设 j=c+C·r，则 θ^j = ω_{2N}^c·ω_{2R}^r，可以分离。
  - ω_{2N}^c 在一列内是常数，可以提到 column FFT 之后，与对角合并成 ω_{2N}^{c(2k_r+1)}，成本为零。
  - ω_{2R}^r 是每行一个标量，在 decode 时做一次广播复乘即可（也可以让 column FFT 直接做 odd-frequency 变换）。
  - inverse 对称处理，并进 carry emit。
  - 所以四步里的 right-angle 应该比当前引擎实测的 0.955 还便宜。风险：M 维度若用 PFA，CRT 索引映射会破坏可分离性，要单独推导或改为多一次对角。
- **不推荐**：
  - "平方技巧" Im((a+ib)²)/2 = ab [29]：要 2 个全长变换，而不是 3 个半长变换，工作量多 33%，而且 a²−b² 与 ab 同量级，会挤占误差预算。
  - 把两个实输入打包进一个全长复 FFT：工作量不变，但长度和工作集都翻倍。

## 5. 误差界与每 digit 位数

**[已确立]**
- **Percival 2003 Thm 5.1 [11]**：|z'−z|∞ < |x|·|y|·((1+ε)^{3n}(1+√5ε)^{3n+1}(1+β)^{3n}−1)。根正确舍入时 β=ε/√2。
  - 例：两个 524288 次多项式、digit ∈[−5000,5000]，double 精度下"will always produce the correct answer"。
  - right-angle 可安全乘 2M 位 base-10^4 和 96M 位 base-10^3 的整数。
  - Mersenne 模乘：2^18 复点安全到 m<7M，2^20 到 26M；GIMPS 用的大约是 10M 和 40M，即全安全只多约 50% 运行时间。
  - Percival 的图 1：unlucky 输入的误差与界平行，间隙几乎不随 N 变；随机输入比 unlucky 低 1.6 到 8.7 bit（N=2^4..2^18）。
- **复乘误差**：朴素算法 √5ε，且是 sharp 的 [12]；用 FMA 的朴素算法 2ε，渐近最优 [13]。
- **Higham 2002 Thm 24.2**（凭记忆）：相对误差 ≤ log2n·η/(1−log2n·η)，η=μ+γ4(√2+μ)，μ 为 twiddle 误差。twiddle 误差与舍入误差线性相加。
- **启发式 [15]（F24）**：以 balanced digit 为前提的 random-walk 模型：2log2W + log2C + ½(log2N + log2log2N) + 1.5·log2(loglogN) < 53。实数长度 2^20 时预测约 19 bit，与实测一致；长度每翻倍约损失 0.25 bit/digit。
- **balanced 与否**：Crandall–Fagin 的经验是非 balanced 的平均误差 O(N^{3/2}logN)，balanced 为 O(NlogN)。Percival 指出最坏情况下两者同阶，所以 balanced 只改善平均误差，不改善最坏界。

**[推断] 对 pq16new**
- 按 F24 的公式，实数长度 2^19（2^18 复点，16-bit digit 两两成对）时 log2W < (53−1−11.6−2.1)/2 ≈ 19.2，平均意义上约有 3 bit/digit 的余量。
- 按 Percival 的最坏界：|x|²≤2^18·2·2^30=2^49，界 ≈ 2^49·54·3.94ε ≈ 13，远大于 0.5。可证明安全的 digit 大约只有 13.5–14 bit。所以不管 pq16 现在的安全论证是什么，新引擎都必须把 β 的分布记进去（§2.2），余量要用 Percival 式的 unlucky 输入（让频谱集中的输入）测，而不只用随机输入。
- 真 radix-8 中每个数据值每 3 级只经历一次 twiddle 舍入，radix-2^3 是每级一次，所以真 radix-8 精度略好。

## 6. 建议的实验顺序

1. 四步原型：forward 和 inverse 的 column/row pass。
   - 布局分别试 AoSoA 和 split+1 KB 偏移；p 扫描 {0,1,2,3} 条 line；R 取 64 和 512。
   - 尺寸覆盖 2^12..2^18 以及 M·2^k。
   - 用 PMU 记录 L1/L2 miss 和 DTLB miss。
2. 端口实测：vaddpd 能否发往 FMA 管线。之后对比 FMA 平衡版 radix-8 与 radix-2^3 的叶子吞吐。
3. 对角生成：正确舍入的表、两级、锚点加递推（d=4/8）三者对比，同时测速度和最大误差（unlucky 输入加随机输入）。
4. right-angle（twist 并进对角）对比半长加行对 unpack，plus ring 和全积分别测。
5. 所有计时都按 fresh-call 口径，包含 plan 和表的生成。

## 参考

1. D. H. Bailey, "FFTs in External or Hierarchical Memory", J. Supercomputing 4 (1990). https://www.davidhbailey.com/dhbpapers/fftq.pdf
2. S. G. Johnson, M. Frigo, "Implementing FFTs in Practice" (2008 book chapter, arXiv 2026). https://arxiv.org/abs/2602.23525
3. FFTW `kernel/trig.c`. https://github.com/FFTW/fftw3/blob/master/kernel/trig.c
4. FFTW `dft/dftw-genericbuf.c`. https://github.com/FFTW/fftw3/blob/master/dft/dftw-genericbuf.c
5. FFTW `genfft/twiddle.ml`. https://github.com/FFTW/fftw3/blob/master/genfft/twiddle.ml
6. FFTW accuracy comments. https://fftw.org/accuracy/comments.html
7. PocketFFT (C++ header). https://github.com/mreineck/pocketfft
8. M. Tasche, H. Zeuner, "Improved roundoff error analysis for precomputed twiddle factors", J. Comput. Anal. Appl. 4 (2002)（经 [2] 引用）；相关的最坏/平均情形分析 https://doi.org/10.1023/A:1021923430250
9. J. C. Schatzman, "Accuracy of the DFT and the FFT", SIAM J. Sci. Comput. 17 (1996). https://epubs.siam.org/doi/10.1137/S1064827593247023
10. O. Buneman, "Stable on-line creation of sines or cosines of successive angles", Proc. IEEE 75 (1987)（经 [2] 引用）。
11. C. Percival, "Rapid multiplication modulo the sum and difference of highly composite numbers", Math. Comp. 72 (2003). https://www.daemonology.net/papers/fft.pdf
12. R. Brent, C. Percival, P. Zimmermann, "Error bounds on complex floating-point multiplication", Math. Comp. 76 (2007). https://www.ams.org/mcom/2007-76-259/S0025-5718-07-01931-X/
13. C.-P. Jeannerod, P. Kornerup, N. Louvet, J.-M. Muller, "Error bounds on complex floating-point multiplication with an FMA", Math. Comp. 86 (2017). https://www.ams.org/journals/mcom/2017-86-304/S0025-5718-2016-03123-3
14. R. Crandall, B. Fagin, "Discrete weighted transforms and large-integer arithmetic", Math. Comp. 62 (1994). https://www.ams.org/mcom/1994-62-205/S0025-5718-1994-1185244-1/
15. R. Crandall, E. Mayer, J. Papadopoulos, "The twenty-fourth Fermat number is composite", Math. Comp. 72 (2003). https://www.reed.edu/physics/faculty/crandall/papers/F24.pdf
16. D. Linzer, E. Feig, "Modified FFTs for fused multiply-add architectures" (1993). https://research.ibm.com/publications/modified-ffts-for-fused-multiply-add-architectures
17. "Dual-Select FMA Butterfly for FFT" (arXiv 2026). https://arxiv.org/abs/2604.00567
18. S. Goedecker, "Fast radix 2, 3, 4, and 5 kernels … overlapping multiply-add instructions", SIAM J. Sci. Comput. 18 (1997). https://epubs.siam.org/doi/10.1137/S1064827595281940
19. S. G. Johnson, M. Frigo, "A modified split-radix FFT with fewer arithmetic operations" (IEEE TSP 2007). https://cr.yp.to/2005-501/johnson.pdf
20. D. J. Bernstein, "The tangent FFT" (AAECC 2007). https://cr.yp.to/papers.html#tangentfft
21. A. M. Blake, "Computing the fast Fourier transform on SIMD microprocessors", PhD thesis, Waikato (2012). https://researchcommons.waikato.ac.nz/handle/10289/6417
22. F. Franchetti, Y. Voronenko, M. Püschel, rewriting-based vectorization of signal transforms (VECPAR 2006). https://www.spiral.net/doc/papers/vecpar06.pdf
23. D. Takahashi, FFT lecture slides (CCS HPC seminar 2022). https://www2.ccs.tsukuba.ac.jp/workshop/HPCseminar/2022/material_e/2022-07-fft.pdf
24. M. Frigo, "A fast Fourier transform compiler", PLDI 1999（经 [2] 引用）。
25. AMD Zen 5, Hot Chips 2024. https://www.hc2024.hotchips.org/assets/program/conference/day2/24_HC2024.AMD.Cohen.Subramony.final.pdf
26. A. Yee, "Zen5's AVX512 Teardown" (2024). http://www.numberworld.org/blogs/2024_8_7_zen5_avx512_teardown/
27. Intel community thread on 4K aliasing（引用 Intel Optimization Manual 的 "4K Aliasing" 一节）. https://community.intel.com/t5/Software-Tuning-Performance/4K-aliasing/td-p/1322500
28. pajenegod, "Introducing the imaginary cyclic convolution" (Codeforces 2022). https://codeforces.com/blog/entry/106983
29. Codeforces 关于 1 次 FFT + 1 次 IFFT 平方技巧的讨论. https://codeforces.com/blog/entry/89153
30. N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002, Ch. 24（凭记忆）；C. Van Loan, *Computational Frameworks for the FFT*, SIAM 1992, §1.4（凭记忆）。
