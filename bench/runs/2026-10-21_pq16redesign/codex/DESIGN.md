# PQ16 重构设计：分块访存、codelet 与模板化 I/O

Codex 独立方案，2026-10-21。先给决策摘要，再依 BRIEF 第 3 节的八个问题展开。

## 一页摘要

**建议重构，但第一版不同时更换 FFT 数学分解、根的形式和全部 I/O 模板。优先保留现有浮点运算图，重排块的生命周期；默认使用 temporal store，PAD 保留为小成本布局选项，NT 作为需要端到端证据的候选。**

主人的“访存比较粗糙”在 L2 外层级、交错写流和两份谱的跨阶段复用上有证据；在 L1 内的 r8／叶子上，已有测量更支持依赖链、寄存器和前端问题。最大两份谱共 7 MiB，并非外存式的大带宽流；不能把“少一次 L2 访问”直接变成“向内存做 NT 写”。

建议两条独立主线：

- **访存：** M=1 从原来的 r4+r8 运算图构造 32 行，先用 16–32 KiB 条带缓冲把交错写变成长一些的连续写；随后以 PQ 闭合行对为单位，连续完成两操作数的剩余前向、PQ 和剩余逆向。第一版仍单独做逆外层 r8，保持最终四条进位前沿。只有这一版确实获益，才尝试末两级融合与 32 条前沿。
- **代码：** 不重复已失败的 runtime-B。先共享冷尾读，再从精确字节起点解码，消除 U=0..3 的相位模板，保留 B/S 编译期常量和寄存器内融合。输入侧的研究预算是约 430→240–320 kB，总 `.text` 约 687→500–580 kB；这些是待编译验证的目标，不是已测结果。

以下为**通过正确性和性能门槛后的同形状单线程整次乘法研究目标**，不是测量或置信区间；候选失败则维持旧路由，不能把区间下端当保证。平方和折回另测。

| 总长 an+bn | 主要预期 | 研究目标 |
|---|---|---:|
| 452–1k limb | 保留小路径；冷代码与前端 | 0–2% |
| 1k–4k | 解码／codelet 生存期，减少局部接口流量 | 0–3% |
| 4k–16k | 少外层访问、条带写和行对复用 | 1–5% |
| 16k–64k | 控制 L2 活跃集和 L3 往返 | 2–8% |
| 64k–147456 | 大 CT／折回的行对复用；证据最不足 | 3–10% |

**建议第一步：两个很小、互不捆绑的探针。** 一是在现有 M1/16u 的 `fin8` 上只比较“原交错写／条带写”，PAD=0/128、temporal/NT，覆盖 N=16384/65536/131072，并把下一消费者算进去；二是对 M1/19b 只抽离冷尾读取，检查热路径有无新增 spill。先验证是否真的解决瓶颈，再投入全引擎重写。已知 N=16384 的外层 r8 全部追平 L1，其整次乘法条件上限也只有约 **7.1%**，不应许诺两位数收益。

---

### 证据与单位

全文标记：**[实测]** 指读取的历史记录；**[源码]** 指本轮静态核查；**[推导]** 是有条件计数；**[建议]** 是尚未实现／测量的方案。

仓库是 `/home/dev/bigint/libsbn_v4`，分支 `pq16-next`。初读 HEAD 为 `95edc5e932d40ce5106cfea0cee2da8104af3aef`；续作时 HEAD 已为 `6eb7b09cb285351ad50f7f32c1376520a7d5ed2d`，本轮引用的源码及路由文件 SHA-256 核对未变。测量按其原记录身份引用，当前对象文件体积仅作静态参考，不把它当重新构建的证据。没有读取 `claude/`。

统一令 **N=nfull 为复数点数，n=N/M 为分支长，V=16N B 为单份谱**；B 则专指数字位宽，避免把“输入 limb 数 n”与分支长混用。kB/MB 为十进制，KiB/MiB 为二进制。例：N=16384 时 V=256 KiB；229376 时 V=3.5 MiB。

本轮没有编译、计时、运行库或 benchmark，也没有碰计时锁。仅用 `taskset -c 0,1 python3 -B` 做静态索引和有理数／流量计数。可复核产物为 [model.py](model.py) 与 [MODEL.json](MODEL.json)，后者保存 93 条 PQ16 乘法路由的静态阶段账、来源哈希、475136 个索引配对检查和 320 个解码索引等式。它们不模拟 CPU，不验证 FFT 数值误差。

## 1. 按尺寸段的遍数、访存顺序、分块、NT 和 PAD

### 1.1 先区分三种“遍”

**[源码／推导]** “一次主数组读写”“一次 L2↔L1 传输”“一次 DRAM 读写”不是同一件事。当前叶子、逐点乘与逆叶子即使先写后读，也可能命中 L1；反过来，名义上只写一次的 32 流输出可能产生很多 RFO。本文先给可从代码计数的主数组请求，再讨论缓存边界，绝不把它们直接相减来预测速度。

设 p 是输入／输出已融合级之外的中间 in-place 级数，ℓ 是叶子的主数组 pass 数：32／64 叶为 1，128 叶为 2。128 叶的附加访问发生在小叶块内，不是额外全谱 L2 扫描。当前 PQ→逆叶子的“融合”主要是保持 cache-hot，源码仍写 PQ 结果再让逆叶子读取。[engine.hpp:1205](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1205)、[engine.hpp:1792](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1792)

前后同分解时，扣除根、codec 暂存、特殊头部重复、spill、源读取 I 和结果写 O，完整乘法的主谱请求为：

```text
forward 一次：       R=(p+ℓ)V，W=(p+ℓ+1)V
PQ + inverse leaf： R=(2+ℓ)V，W=(1+ℓ)V
inverse 祖先级：    R=W=pV
最终 emit：         R=V，W=O
整个 MUL：          R=I+KV，W=O+KV，K=3(p+ℓ+1)
整个 SQR：          K=2(p+ℓ+1)
```

这是主数组 load/store 的 payload 账。实际指令请求还包括重叠 raw windows 和暂存，缓存流量还包括 line 粒度、预取和写分配。

### 1.2 当前代码真正怎样跑

M=1 输入／输出分别融合 r4@N；中间前向按表中顺序，逆向反序。叶子和 shape 源码见 [engine.hpp:336](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:336)，三级递归见 [engine.hpp:1268](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1268)。

| N，M=1 | V | 中间 r8 长度；叶子 | MUL 的 K | 主要调度尺度 |
|---:|---:|---|---:|---|
| 1024 | 16 KiB | 256；32 | 9 | core 可在 L1 |
| 4096 | 64 KiB | 1024；128 | 12 | 2048 点块内完成 |
| 8192 | 128 KiB | 2048、256；32 | 12 | 2048 点块内完成 |
| 16384 | 256 KiB | 4096、512；64 | 12 | 一层越过 L1，再下沉 |
| 32768 | 512 KiB | 8192、1024；128 | 15 | 一层越过 L1，再下沉 |
| 65536 | 1 MiB | 16384、2048、256；32 | 15 | 512 KiB 块内先做外层 |
| 131072 | 2 MiB | 32768、4096、512；64 | 15 | 每个 512 KiB 块连做两层 |

不能把末行描述成“全谱先扫描两次，再分 L2 块”：原代码已经在 L2 块内连续做两层。当前这批 M1 尺寸没有必须跨整个 2 MiB 谱的中间 r8 级。缓存来源只能描述为预期层级：块的首次取入可能来自 L2/L3；块内复用可在 L1/L2；实际命中要看根、其他谱、页面和前一阶段。

**M>1 的分支长决定中间调度，不能只按 N 查上述表。** CT 的前／后接口是 radix-M，分支内用 `odd_plan`：lg=11 是 r8、r8、leaf32；lg=12 是 r8、r4、r4、leaf32；lg=13 是 r8、r8、r4、leaf32；其余通常 r4 后接 classic shape。[engine.hpp:1336](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1336)、[ct.hpp:106](/home/dev/bigint/libsbn_v4/src/core/pq16/ct.hpp:106)

三个代表点：CT M3/N768 的 branch256 为 r4@256+leaf64，K=9，三支合计 12 KiB；CT M3/N12288 的 branch4096 为三层祖先+leaf32，K=15；CT M7/N229376 的 branch32768 为 r4@32768、r8@8192、r8@1024、leaf128，K=18，V=3.5 MiB。

**PFA 有一个容易漏掉的实际入口差异。** 当前 `pq16_mul_core→pq16_pfa_fwd_w` 即使传 nullptr/1，也走 classic `mem_r22+shape_of`；串行尾部却用 odd inverse。lg11–13 不能默认镜像。通式应写成 `Kmul=2(pf+ℓf)+(pi+ℓi)+3`；例如 PFA M3/N12288 为 K=15，不能因为前后不同就认定存在数值错误。[engine.hpp:1585](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1585)、[engine.hpp:2350](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:2350)

写入流数也要分级：M1 输入四条 quarter 流，CT 输入 M 条 branch 流；r4/r8 codelet 局部四／八条流；叶子连续；PQ 操作镜像两端。当前全路径不是统一的“32 条流”。32 流是合并最前五层后的特定问题。

### 1.3 第一版：条带写回 + PQ 闭合行对

**[建议]** 先做 M1、N≥16384，保留原 r4+r8 的浮点运算及根值。它们完成后是 R=32 行，每行 C=N/32 点。不是写一个把 32 个复数瓦片全部留在寄存器里的巨型 radix-32；仍由已有 r4/r8 codelet 在小暂存中组合。

生产端每次处理 W=32 或 64 个列位置，暂存 `32×W×16`，即 16／32 KiB；按行连续 flush 512 B／1 KiB，再前进到下一条带。目标是减少交错待决写和改善 RFO 摊销。现有 fin8 已有 8 KiB 暂存，新方案必须计**净新增**暂存和 L1 请求，不能假定条带缓冲免费。初版优先 W=32，为根、输入窗口和 spill 留出 L1 余量。

物理布局先保留 row-major 和可选 row padding：`row_base + column_tile_offset`。不要为了顺序写而悄悄改成 tile-major 后把下游跨 tile 行 FFT 的费用省略。按行 flush 仍需访问相距较远的行，能否减少足够多的 stall 是探针要回答的问题。

中间段以**完整的 PQ 配对行集合**为单元：读取 A/B 的两侧行，连续完成原计划的剩余前向、PQ、剩余逆向，再写回 A 的部分逆变换行。A可原地处理，B的两行先复制到**反复复用的局部工作槽**再变换；不能因为B语义上不再需要，就假定原地修改过的B不会脏写回。乘法的主要算术工作集为 `4C×16=64C B`（A两行＋B局部两行）；平方为 `32C B`。N=16384/32768/65536/131072 时分别是 32/64/128/256 KiB。

额外的B局部槽占 `32C B`，必须进入调用方frame报价；它与front条带缓冲在互斥阶段取最大值，而非不加区分地同时预留。复制时B源行（此阶段只读）还会占cache：N16384的32 KiB算术工作集加16 KiB源行已达48 KiB，尚未算根。可先复制并变换B，让源行变冷，再处理A；这只是改善驻留的顺序，不是L1命中证明。初末scratch写回、冲突、表和其他临时仍另计。

**必须复用原计划的 suffix，而非对 C 再调用一次完整 `shape_of(C)`。** 后者会选不同因子分解和叶子。PQ 使用全局频率、全局根索引及 `1/N`，不是局部 C 点乘法的 `1/C`。叶内 π 布局保留，只改变较粗的行／group 寻址。

第一版逆外层 r8 仍单独执行，最后 r4+emit 保留四条进位链。这个不对称选择少做一次复杂输出重构，并保留原正确性边界。若数据在行对阶段保持于所选 cache 内，宏观阶段边界的**理想谱账**是：

```text
两个 front32：       写 2V
闭合行对阶段：      读 2V，写 V
独立逆外层 r8：     读 V，写 V
r4 + emit：         读 V
合计谱边界：        R=W=4V；另加源输入和最终输出
```

这里的 4V 是选定宏观边界处的理想数据流，不是机器 load/store 总量，更不是已实现的 cache 流量；块内 codelet 的读写仍在。它要求B使用上述可复用局部槽；若直接在全谱B上做residual forward，脏行驱逐通常还会增加约V写，不能靠last-use声明消除。若再把逆 r8 融进 r4+emit，边界可降为 3V，但前沿变为 32。不能将 4V 与前表 KV 直接相除宣称提速。

**M3/5/7 首版保留已有 radix-M 输入／输出。** 在每个大分支内用相同 suffix 方案，跨分支按 PQ 闭包组合。对于lg≥14、先 r4+r8 的大 CT，等效 R=32M，C=n/32；保留首尾 M 边界时，两个输入 M 级、分支 front、行对、分支逆 front 和最后 M emit 的宏观理想账是 `R=W=6V`。其中逆branch的r8+r4也必须在局部暂存中完成为一次宏观读写；若仍分为两个阶段，则是 `7V/7V`。B局部槽及脏写回限制与M1相同。不要直接从 decoder 一次发出 32M 条全局写流。lg11–13 按它们已有 r8/r4 方案另列候选；小分支无需强行套 front32。

PFA 首版保留自己的 Good–Thomas 映射与根相位，先只在现有兼容分支组上改生命周期；不能用 CT 的 `b+M*k2` 公式替代 PFA 的 CRT 索引。新布局统一用显式逻辑索引映射描述。

### 1.4 四步法、六步法与转置的取舍

上述 R×C 可以看成保留现有因子分解的四步式执行：短维变换／根、长行变换、消费、镜像返回；输入解码承担一侧布局生成，输出编码承担另一侧收束。它的价值在于不用先增加独立全谱转置。

若要更一般的四步法，明确数学坐标 `j=j0+C*j1, k=r+R*q`：

```text
Y[r,j0] = Σ(j1=0..R−1) x[j0+C*j1] · W_R^(j1*r)
X[r+R*q] = Σ(j0=0..C−1) Y[r,j0] · W_N^(j0*r) · W_C^(j0*q)
```

这给出可计算的布局、根和配对关系；R 不必一次在寄存器完成。它若改变了现有 FMA／根组合，就属于新的数值方案，必须重新准入。不要一开始把 R、C、转置、radix 和根递推同时改掉。

六步法／Stockham 可作为大尺寸对照，不作全范围默认。一次额外 out-of-place 转置就是读 V、写 V；两次就是 4V，并可能需要另一份 V scratch。融合一个外层级每个前向也只省一次主谱读写 2V。若新增转置只换来“循环更整齐”，很容易先吃光收益。已有叶子的 8×8 转置是每分量 24 次 shuffle、复数共 48 次，不能与整谱转置混算。[engine.hpp:227](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:227)

### 1.5 NT 与 PAD 的明确政策

**[实测]** `2026-10-21_fuse` 中裸 32 流融合慢 2.4–7 倍；PAD 后合并阶段快 8–23%，但整个前向仅约 0–4%。N131072 的 L1←L3 填充反而增加。说明地址形状确实重要，但不能只用融合阶段计时验收。

**[建议]** 默认 temporal；NT 只出现在粗粒度 flush，必须完整 cacheline、对齐、无同一 line 的混合 temporal/NT 写，且下次消费足够远。叶子、块内暂存、即将做 PQ／inverse 的谱和会被 fold 修正的结果默认不用 NT。当前最大两谱7 MiB加共享根仍小于32 MiB L3，NT 可能将原本的 cache 复用变为更远层级往返；具体 Zen5 行为要测，不能假定“只绕 L1、仍留 L3”。

NT 可以避开写分配，但不自动消除源读取冲突、TLB 问题或所有写队列压力。现有 zmm store 已可覆盖完整64 B line，不能简单断言“32 流必需32个 write-combining buffer”。连续 burst、待决请求和 fence 才是要观察的对象。跨线程发布需 NT 完成及适当同步；同线程立即读回不能仅靠 compiler barrier，探针应包含保守的 store→load 屏障成本。Intel 文档支持 NT 的非写分配／弱顺序语义，但不替代对 Zen5 缓存实现的测量。[Intel Optimization Manual，§9.4](https://cdrdv2-public.intel.com/821612/248966-Optimization-Reference-Manual-V1-050.pdf)

PAD 保留 0/64/128 B 三个有限候选。32 行各128 B只有4 KiB，N16384时占谱1.56%，N131072时0.20%；这是小空间代价。只有块化后的全链路结果说明 PAD 无益才去掉。64 B 的 row 起点仍满足 zmm 对齐，但寻址必须从 row base 算，不能继续假定所有行共享连续 tile 号。保留现有 A/B 页内错位，也不要机械沿用到所有新 row 地址。[engine.hpp:426](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:426)

## 2. codelet：参数、寄存器、依赖与生成器

**[建议]** 算术 codelet 只模板化真正改变运算图的项目：radix=4/8及小叶类型、forward/inverse、完整／紧凑／特殊常数根。codec 的 B/S 只在输入与输出 adapter；NT、row stride、长度、任务号放在遍驱动或整块 store adapter，不乘到每个蝶形实例上。小范围融合用少数命名 codelet，不开放任意参数笛卡尔积。

当前 qcv=两个 zmm，单个 r8 八个输入占16 zmm，四个复根占8，合计24，尚需临时值；两组 r8 仅输入就占32，不能把“两组交错”当通用解。M7 当前 `v[4][7]` 的概念数据量更达到56 zmm，编译器必须分时或 spill。[engine.hpp:97](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:97)、[engine.hpp:198](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:198)、[variable.hpp:221](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:221)

但也不能以“绝不 spill”否决所有候选：双64叶的数据已占32寄存器，现实现接受一些 spill，仍实测前向79.6→70.5、逆向79.7→67.5周期；这部分收益已经在基线，不能重算。[engine.hpp:1111](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1111)

生成器的第一目标是**缩短值和根的生存期，避免复制，保留浮点语义**。例如 inverse 可先取 W2/W4 完成两个 ibf4，再取 W1/W1o；forward 的分裂结束后可释放后者。常规根的同时活跃量有机会由8降到4个 zmm。紧凑根仍按原 `q_rot81` 和平方组合生成，不能暗中改变精度。晚取根也会增加 load-use 等待，所以只是候选。[engine.hpp:212](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:212)、[engine.hpp:565](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:565)

**[实测]** `2026-10-21_ratio` 的同构 forward/inverse 是31.3/37.4周期，资源算术下界24；调度器满表示很多指令在等依赖，不是“应再把队列填满”。两组 r8、广度优先 C++ 顺序、现有软件流水均已失败；ratio roots 全改慢27%。不把这些原样列为新优化。

生成器可做：从现有浮点 DAG 创建合法拓扑序；输出分阶段 loads、uses、last-use 和 stores；计算 FMA/乘、加减、shuffle、最长依赖链、活跃寄存器上界、显式暂存字节；对少量候选出 C++ intrinsics。初版固定 FMA 关联、加减括号、根位模式、转换和舍入，不做任意代数化简。最终还要查看编译产物：C++ 顺序不是执行顺序，少几行代码也不是少几条指令。FFTW 的 genfft 已证明“小 FFT DAG→codelet”的路线可行；不需要引入它的运行时测量 planner。[FFTW codelet 生成器说明](https://www.fftw.org/fftw3_doc/Generating-your-own-code.html)

建议只生成 r4、r8、32×2／64／128叶以及有限 I/O 接口；独立方向共享数学来源、分别排程。更大 radix 由它们在显式小暂存中组合。一个生成器输出应同时附运算图身份、布局契约和资源账，避免“某个模板改动复制所有入口”。

## 3. PQ 配对、inverse 与输出进位

### 3.1 先修正 N 的歧义

**[源码／推导]** BRIEF 和旧注释的 `k 与 N/2−k` 不能在 N 表示复数点数时直接使用。当前自然频率的配对是 **k→(−k mod N)**。证据是头部 P8=[0,1,3,2,7,6,5,4] 经 bitreverse 对应取负，以及 CT 的 `k=b+M*k2`、`(b,k2)→(M−b,n−1−k2)`。若 N 指总实数字数=两倍复数点数，旧写法才相容。这是记号澄清，不是发现现有乘积算法错误。[engine.hpp:1711](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1711)、[engine.hpp:1794](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1794)、[ct.hpp:6](/home/dev/bigint/libsbn_v4/src/core/pq16/ct.hpp:6)

新布局定义双射 Π(k)，搭档地址就是 Π(−k mod N)。对于 R×C 的 CT 坐标 `k=r+R*q`：

```text
r' = (−r) mod R
q' = (−q − [r≠0]) mod C
```

因此两条 row 可以组成闭包；R32时有15个双行pair和两个self row：r=0内部取 `−q`，r=16内部取 `−q−1`。后者不能调用带DC头部特例的普通C点PQ，且应只访问每对一次，避免重读已覆盖的product。物理行号还须经过当前 DIF 的位反转／π 映射，不能把 r 当成现有数组 row 号。CT还要先组合全局余数 `a=b+M*r`，配对通常跨branch。静态计数已检查五组 N/R 共475136个频点的取负和 involution；这只证明坐标等式，真正 codelet/root/地址适配仍需门禁。

保留64点 group 内 π 排列和现有 lane reverse，优先只改 group 的基址。**根的global group编号与局部A/B地址分离**：M1沿用原 `pl->pq` 全局索引；CT沿用原branch相位规则。不能用C点局部表再补一个新浮点旋转却宣称同图同根。head、固定点和 leaf128 单独处理；leaf128 的两个 half 都完成 PQ 才能启动 inverse，任务不能拆开这项依赖。[engine.hpp:1758](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1758)、[engine.hpp:1784](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1784)

### 3.2 不必让 inverse 在时间线上镜像 forward

数学上必须实现同一全局变换的逆；沿用同一分解时，反转其因子次序、置换与根方向。调度上可以 forward 先分块、inverse 从消费者需求逆序组合。当前 PQ 与 inverse leaves 已结合，末级与输出已结合，且 PFA 分解前后有差别。新方案保留 suffix 的数学等价和全局缩放，允许先只重排独立行对。

另有一个比全布局重写更小的接口探针：当前 PQ 写两个64点 group，再立即读它们做 inverse leaf。可将左组16个 zmm 结果直接传给寄存器版逆叶子，右组先写回 A，待左叶计算后处理右叶。理想每个 mirror pair 省1 KiB store+1 KiB load；不试图把两组32个数据寄存器和全部 PQ 临时同时保留。若新增 spill／根重载抵消2 KiB，就拒绝。leaf128 不能直接照此64组方案套用。它不同于已失败的“刚写完两组就调用双叶”。[engine.hpp:1760](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1760)、[engine.hpp:1172](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1172)

### 3.3 进位前沿不是免费并行度

前沿数等于末端一起吸收的 radix 之积：M1 现有 r4 为4，r4+r8为32；CT 最后 M 级为M，若再吸收 branch 外层则为 M×该级 radix，lg11–13 未必是4。每条链按自然系数顺序前进，最后仍有跨前沿 closure；循环积还要绕回低端。

当前 `vx_emit` 只持有7条链和 `7×64×16=7 KiB` 暂存；同样 segment 长度扩成32前沿就是32 KiB，再加数据、根和 spill 容易挤穿48 KiB L1。不能简单把数组改大，更不能到32M条再假定同样工作集。[variable.hpp:264](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:264)、[variable.hpp:294](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:294)

所以第一版维持四／M前沿。进阶方案才选择较短 segment、分批前沿或更多小状态，并重新推导 signed bias、末尾暂存、全1 carry扩散、输出容量和 cyclic closure。carry修正不是一次整谱重写，但最坏传播也不能按“每前沿只改一个字”计费。[variable.hpp:170](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:170)、[variable.hpp:235](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:235)、[engine.hpp:2066](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:2066)

折回仍按 `Tfold=Tcyclic(c)+C(k)`，k=an+bn−c。降低环 FFT 用时只作用于第一项；short product、低位拼接和借位传播不能漏掉。当前通常就地改环结果，并非必然再复制全部 c 字。[fold.cpp:14](/home/dev/bigint/libsbn_v4/src/plan/fold.cpp:14)、[fold.cpp:48](/home/dev/bigint/libsbn_v4/src/plan/fold.cpp:48)

## 4. 模板化 I/O 的空间：怎样缩小而保留热融合

### 4.1 基线与不能重复的失败

**[源码／静态对象]** 输入32个实例实为 M=1/3/5/7 × 八个codec：16b、17u/b、18u/b、19u/b、20b。16u走经典入口，20u已经删掉。只读现有对象得到 `.text*=687094 B`，`vx_forward` 合429556 B；M1/3/5/7分别55775/118697/154733/100351 B。八个 `multiply_variable` 合52224 B。[pq16.cpp:126](/home/dev/bigint/libsbn_v4/src/core/pq16.cpp:126)、[variable.hpp:317](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:317)

**[实测]** `2026-10-21_pq16io` 已证明输出拆成“末级→L1暂存→codec”可省约280 kB且不慢；输入同拆每瓦片多约12条指令，整次慢4–8%。`2026-10-20_pq16size` 的 runtime-B 虽把当时代码987→449 kB，但相关乘法慢5.9%、平方慢3%；强制展开后常量向量仍挤占寄存器，栈访问31→214。M≥5逐组输入四份展开也曾加约259 kB而无可辨收益。当前代码注释明确保留这些负证据。[variable.hpp:217](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:217)、[variable.hpp:254](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:254)

### 4.2 A：先共享冷尾部，保留热路径全融合

`q_raw8` 同时含满窗口 load、空窗口和跨页安全尾读。32个 forward 的静态反汇编有534对页界检查副本；这是代码复制数量，不是动态热度。建议保持空／满窗口 fast path inline，将余下尾处理共享为 cold/noinline helper。[engine.hpp:615](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:615)

满窗口预期没有新增中间传、函数调用或向量算术。体积目标30–60 kB；净减少必须扣除调用、实参和保存恢复。若编译器为冷调用在正常路径新增 spill，就停止此形式。不能把所有尾部当冷：小输入、短边和 Half 路线须单独测。

### 4.3 B：字节起点规范化，去掉 U 相位，B/S 暂时仍模板化

**[推导]** 每组16个 B-bit digit 恰为2B字节。当前 loader 从 limb 边界读，`vx_gather<B,U,Odd>` 才需要 U=0..3 的字节相位；若从该组精确字节地址读，则所有组可用 U=0 的两个 gather索引，下一组地址加2B：

```text
L = (M==1 ? n/4 : n)                 M1是quarter，其他是branch
组起点 = operand_bytes + (s*L+j)*B/4，j 为8的倍数
旧绝对字节索引 = floor(16UB/64)*8 + floor(((16UB)%64 + digit*B)/8)
新绝对字节索引 = 2UB + floor(digit*B/8)
```

两式相同，bit shift也相同；本轮已枚举 B16..20、四个U、16个digit共320个位置核对。balanced前一位是前一字节最高位，但首组、超出输入、尾部附加carry、满环wrapped carry必须按原语义保护，不能直接无条件读 `p[-1]`。[variable.hpp:17](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:17)、[variable.hpp:35](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:35)、[variable.hpp:207](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:207)

M5/M7 用**一个保留的 j+=8循环体**：decode M个tile→radix-M→cross-root→store；不再生成四个U体。全码M7的输入概念活跃量由56降至14个zmm，另外计蝶形和根；M1先保留两组配对j+=16，避免先丢已有ILP。仍是寄存器内融合，没有新解码数组。

这不是免费优化：若仍读取64 B窗口，B17/19的组起点周期由limb对齐变成2字节，完整load跨cacheline的均匀周期比例可由7/8升至31/32；B18到15/16，B20不变。还增加循环控制、可能减少跨组ILP。按有效字节宽度加载可作为后续候选，但必须保持无越界和跨页行为，不能靠尾掩码忽略未映射页代价。

**[建议预算]** 保留32个外层实例，输入body若减少25–45%，约240–320 kB，总代码约500–580 kB。它包括同一批重复的改变，不能与A的30–60 kB简单相加。必须用最终符号大小、hot-loop和全路由数据验收，不能由源码行数推出体积。

### 4.4 C：只有 B 通过后，才考虑32→12

低活跃量的byte-origin循环通过后，可尝试仅输入端把17..20的B变为数据，保留 unsigned/balanced 两类和16b特化，得到 M×{16b,wide-u,wide-b}=12个融合体；输出继续当前八类。与旧失败方案的区别是 U×Odd 的最多八组索引先缩为两个，且输入值不再四组同时活跃。

这条高风险候选的预算是输入170–220 kB、总430–480 kB；**没有证据保证430→200 kB且所有形状不慢**。动态常量再次引发spill，或每瓦片增加到旧拆分的约12条指令，就拒绝；B方案本身可独立交付。

布局、方向和NT不能再乘入32／12个入口。布局由粗粒度row基址／stride参数表达，NT只在共享flush边界。若某个性能优化必须复制热循环，给它独立代码预算，不用全局 `always_inline` 把暂存／尾处理再次带回来。cyclic运行时标志已经省掉重复实例，应继续保留。[pq16.cpp:128](/home/dev/bigint/libsbn_v4/src/core/pq16.cpp:128)

## 5. 多线程和超线程

**[源码]** 当前v4 PQ16入口仍串行；team adapter只是直接调用，正常乘法传nullptr/1，非PFA拒绝workers≠1，scratch报价忽略workers。不能把 `*_w` 当已经支持并行的性能基线。[pq16.cpp:2](/home/dev/bigint/libsbn_v4/src/core/pq16.cpp:2)、[pq16.cpp:21](/home/dev/bigint/libsbn_v4/src/core/pq16.cpp:21)、[pq16.cpp:61](/home/dev/bigint/libsbn_v4/src/core/pq16.cpp:61)、[pq16.cpp:154](/home/dev/bigint/libsbn_v4/src/core/pq16.cpp:154)

未来团队并行按三种任务划分：front中的独立条带；完整PQ闭合行对；inverse外层的互不重叠蝶形。每个阶段在必要边界join，PQ任务拥有两操作数与两侧行的全部ready条件。不是一个forward行完成就能立即逆变换。leaf128任务维持两个half的grain约束。各worker从调用方frame预分暂存、根访问状态和输出状态，报价必须覆盖并发峰值；不能沿用当前忽略workers的公式。

**[实测]** `2026-10-21_ycsmt` 的+14%是同一物理核两独立进程的**总吞吐**，不是单请求延迟减少14%。ninput=4096、N=16384时，每个乘积两谱512 KiB；两个作业仅谱就1 MiB，尚未计根和输入输出。两个当前L1块又合计64 KiB，大于48 KiB。这支持SMT可能受共享cache挤压的解释，但不证明缩小块就能修复全部损失。

建议物理核团队与独立作业SMT分开研究：团队先1/2/4物理核；SMT比较单作业、同核双作业、不同核双作业的总吞吐和单请求延迟。SMT可试1024点而非2048点L1块、较小条带缓冲，并通过caller/team档案选择；不能运行时侦测负载再搜索计划。跨CCD还会复制根工作集和产生数据迁移，32线程不等于32份独占L1。

新row pair方式可能减少同一请求反复跨阶段访问谱，却也可能使并行任务粗化；有多少独立pair、每任务数据／根大小、每阶段barrier成本都必须进入解释。首版输出仍保留原前沿closure，不为了线程数任意复制进位链。

## 6. 根表的大小、请求量与新顺序

**[源码／推导]** 根bank静态payload为6279680 B，约5.989 MiB，另有各对象页对齐padding；这是整bank，不能算作每次乘法的热工作集。每级表按长度L共享：lg<16时t(L)=8L B，lg≥16时紧凑t(L)=4L B。某级在N点上执行N/L次，显式根load请求为8N或4N B，而唯一表footprint仍仅t(L)。[root_bank.hpp:154](/home/dev/bigint/libsbn_v4/src/core/pq16/root_bank.hpp:154)、[engine.hpp:495](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:495)、[engine.hpp:1047](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1047)

M1 N1024/4096/8192/16384/32768/65536/131072的top+祖先级唯一根分别约10/40/82/164/328/402/804 KiB；不含PQ和leaf常数。完整乘法的这些根请求可按 `3[t(N)+Σ(N/L)t(L)]` 计，再加PQ和叶子。PQ每64点group对应256 B表，M1镜像访问约2N+256 B，而唯一prefix最多4N；两者同样不能当作DRAM流量。[engine.hpp:1656](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1656)

CT交叉根n≤4096的完整表为16(M−1)n B；更大n采用4096点coarse和很短fine表，唯一体积为 `16(M−1)[4096+max(8,n/4096)]`。调用中重新读粗／细和复乘仍有开销；factor=2/4时源码请求约32(M−1)n B／输入或emit，factor≥8时约18(M−1)n B，编译器可能hoist，必须与实际指令区分。M7/N229376的cross唯一384.75 KiB，stage约328 KiB，PQ prefix128 KiB，合计约840.75 KiB再加小常数。[ct.hpp:89](/home/dev/bigint/libsbn_v4/src/core/pq16/ct.hpp:89)

**[建议]** 首版表按(stage length, j-tile, root mode)共享，逻辑根索引不变；同条带处理多行时尽量复用已加载根。byte-origin改变解码地址，不要求复制FFT根。新物理row布局先改索引器，不另生成每B/S一份root bank；如果确实要tile-order表，必须同时核对唯一体积、动态请求、prefetch顺序和prepare成本。

不增加7根完整表，不用长递推产生根；两者已有性能或精度负证据。紧凑表阈值也不是“越小越好”，多一次复乘会压FMA管线。若换R×C数学分解，需要新对角根，优先可按块独立重建的coarse/fine方式；不跨整行递推漂移，重新扫包络。表缩小、运算减少和误差改善是三个不同指标。

## 7. 预期收益、模型和原型顺序

### 7.1 从已知数据能算到哪一步

**[实测]** `2026-10-21_ycgap` 在N16384、16位乘法给出175.7千周期，其中输入25.8、中间128.9、输出20.3；`2026-10-21_ratio` 的L2 r8约49.5，L1前向31.3、逆向37.4周期／组，每变换256组。

**[推导]** 若两个forward和一个inverse的外层r8都达到L1代价，且没有任何新增开销：

```text
节省 ≤ [2(49.5−31.3)+(49.5−37.4)]×256
     = 12416 cycles，约为整次乘法的7.1%
```

这是针对该外层级差额的条件估算，不是所有潜在重构的普遍上限；ratio记录的周期以4.50 GHz换算，而实际锁频协议为4.55 GHz，因此不应把小数尾数当精确预测。`fuse` 某一轮完整forward50.3→47.9千周期，若仅两次forward兑现则约省4.8/175.7=2.7%；跨轮记录更弱，不能将此当整次已测提速。旧文中约1–2%的估计和这个单点折算处于不同证据口径，应以未来完整调用为准。

对其他尺寸没有足够分阶段实测，摘要收益范围是用 `gain≈f_affected×reduction−overhead` 制定的研究目标：小尺寸受影响份额小；大尺寸假设约20–40%的时间能被数据移动／阶段复用影响，再改善其中约15–30%，扣除暂存、根、loop和布局开销，才有几个百分点的空间。该份额目前**未测**，所以大尺寸目标可能完全落空，不给伪精确预测。

折回只对环FFT那部分应用这个比例：`gain_fold≈gain_fft·Tcyclic/(Tcyclic+C(k))`。平方少一个forward、少一份谱，不能照搬乘法收益。路由表的对数覆盖比例也不等于用户动态使用频率；本轮读 `s225/routes.txt` 只为覆盖测试与代码预算，不据此承诺真实应用收益。

### 7.2 探针顺序：每个都要回答一个问题

以下全部是未来建议，本轮没有执行。

**P0，冻结账和语义。** 保存当前shape、源码／对象身份、主数组／根／scratch账。核对Π双射、PQ involution、suffix边界、大小范围与frame闭式上界。覆盖M1/3/5/7、linear/cyclic、Half/Full、balanced、square、非二次幂路由边界。判定：索引无遗漏重复，额外临时和表有完整报价，否则不进入性能实验。

**P1，最小写回探针。** 基于已逐位相同的M1/16u fin8，只改变flush：直接32流、W32/W64条带；PAD0/128；temporal/NT。N16384/65536/131072，保留4KB／THP两个场景。测合并阶段、连同剩余forward、整次乘积；观察store队列满、L1←L2/L3填充、DTLB、split load/store、RFO相关事件以及屏障成本。预期条带缩短交错写压力；若只在空flush计时赢、下一消费者变慢，拒绝。NT只有完整调用赢且实际远层流量未抵消节省，才成为该尺寸候选。

**P2，I/O缩码分别做A和B。** 先M1/19b冷尾outline；再用M5/19u做三路对照：原版、仅byte-origin而保持批次、byte-origin加单循环体，分开判断split-load代价与活跃集／ILP变化。M7/16b已有专用无gather解码、2B=32也本来limb对齐，只用于检验逐组调度，不能作为U索引消除的证据。静态看符号体积、满窗口热指令、常量操作数、spill、调用位置及循环是否又被展开四份；数值看逐位相同、guard-page、短输入、wrapped carry。预期A无热路径新传输，以30–60 kB目标独立评价；B以输入侧至少−20%为进入大范围测量的目标。若复现≥3%的路由退化或新增未报价中间遍就停止。小于3%也不是自动接受，仍要完整误差范围和owner取舍。

**P3，闭合行对执行。** 在已确认映射上把两个输入的suffix forward、PQ、suffix inverse放进同一任务，先N16384/65536/131072，不融合最终进位。观察实际cacheline流量、根重载、峰值工作集、forward-only与整个mul/sqr。预期减少跨全谱阶段复访；若cache驻留达不到、局部根／输入暂存挤出收益，缩小任务或保留旧调度。不能单凭理想4V或6V验收。

**P4，codelet小候选。** 单r8根生存期和单侧PQ→逆64叶的寄存器直连各自做；保留原FP DAG。比较真实spill字节、退休指令和周期，之后再看整次结果。若代码缩短但load-use stall增大，或省2KiB接口却新增更多spill，拒绝。

**P5，最后才扩front与换数学分解。** 32前沿emit、一般四步／六步、runtime-B低活跃版、新root形式分别建候选；每个都先证明资源和输出closure，再做新包络。不要把四个改动捆成一版，失败时无法归因。

**P6，团队与SMT。** 单线程方案成立后才接真实team，重新按worker报价，分别测物理核扩展和SMT吞吐。第一阶段不要求32线程填满。

### 7.3 正确性、计时与重新调优的门槛

保持每个数值操作与根位模式、仅改地址／独立执行顺序的候选，先要求同形状前向、舍入前系数和最终整数逐位一致；这可保留原数学证据的对应关系，但仍须运行现有包络回归。**只要改变分解、根重构、FMA关联、精度／编码或输出舍入路径，就必须完整重扫linear与fold包络**，不沿用旧形状准入。运行时B即使理论等价，也先证明实际指令路径的等价。

不能仅在满容量测试：既有文档记录容量以内也可能出现更大误差，标准是现有严格0.25阈值、对抗模式、加密长度和不平衡拆分；grid只能拒绝，不能独自准入。[pq16-envelope.md:29](/home/dev/bigint/libsbn_v4/docs/proofs/pq16-envelope.md:29)、[pq16-envelope.md:71](/home/dev/bigint/libsbn_v4/docs/proofs/pq16-envelope.md:71)、[pq16-envelope.md:108](/home/dev/bigint/libsbn_v4/docs/proofs/pq16-envelope.md:108)

即使数值完全不变，执行成本改变后也要重跑mul/sqr形状成本、折回C(k)相关调用及S层交界，生成新调优表；不能从原表从未选某codec就永久删它。合同05要求运行时O(1)表选，不加入现场搜索／PMU自适应。新layout若是可选执行变体，应进入离线词汇或shape执行标识；旧表不能误绑定不同实现成本。[05-planning.md:97](/home/dev/bigint/libsbn_v4/docs/contracts/05-planning.md:97)

性能验收沿用配对随机代码布局、完整fresh调用、非二次幂覆盖和必要重复。记录中的2–5%链接布局波动足以掩盖摘要小尺寸目标；单链接一次赢1%不能验收，也不能用“未显著变慢”证明绝对无损。须同时报告代码／根／scratch体积、每族变化和整体指标，不能用跨族平均掩盖一个常用路由退化。[bench/ab/README.md:3](/home/dev/bigint/libsbn_v4/bench/ab/README.md:3)

## 8. 风险，以及对“访存粗糙”的判断

**小尺寸：部分不成立。** 几十KiB谱的蝶形已经以L1块完成，少一次名字上的pass常只省L1访问，却可能多loop、shuffle和调用；当前更可靠的线索是输入实例膨胀、依赖链、spill和热代码布局。全范围上四／六步和NT大概率成本过高，应保留轻量路径。

**中尺寸：成立一部分。** N16384的外层L2 r8差额有定量证据，单纯改变行距只从49.5到约48.5周期，说明原r8并不主要卡组冲突；但把它融合进输入后制造32写流，新的组冲突和队列问题又很严重。原问题与融合后新问题必须分开解决。

**大尺寸：最值得研究，现有证据主要指向缓存层级。** 多MiB谱、较大的根和另一操作数可超L2，页面着色、写分配和跨阶段复用都可能主导；两份最大谱加整个bank仍在单CCD L3容量量级。容量足够并不排除冷调用、并发或NT引出的DRAM瓶颈，但目前不宜先按纯DRAM带宽模型处理。`THP比4KB慢9–12%`只是在已有输入+r8探针里观察到，并未证明整次乘法该禁用大页。修改region全局策略必须有全调用证据。

主要风险包括：把主数组字节当实际cache流量；物理布局改好一端却破坏PQ或inverse；行对数据加根超过目标cache；增前沿导致L1暂存和carry尾部膨胀；byte-origin增加split loads；生成器／编译器再次复制模板或改变FP关联；新准入范围收缩抵消同形状提速；多线程破坏配对所有权；以及把折回或路由切换收益错记为FFT内核收益。

**建议的取舍是有边界的重构：先让数据生命周期和IO实例大小可计量，再逐个取消不必要的接口读写。** 首版保留两份谱、原根和小尺寸路径；不同时承诺最少pass、零PAD、全面NT、零spill和最小代码体积。这些目标彼此有代价，最终由完整调用、数值准入和资源账共同选择。

### 本轮完成情况

已完整读取BRIEF，核对指定核心、规划／fold接口、包络与主要测量记录；按八题形成方案并做静态计数。引用现有`.o`仅用于读符号／反汇编统计，未执行它。所有新文件只在本目录。尚未得到新方案的编译后体积、数值包络或时间；文中所有收益和新体积均明确列为条件推导／研究目标，待上述探针决定。

## 9. 补充：full_A 与 col_A，哪一种调度更适合当前 FFT 范围？

2026-10-21，回应主人补充问题。**结论：full_A 的猜想有合理依据，尤其在完整谱主要留在 L2、或者融合行遍恰好跨越 L1 容量边界时；但现有证据不足以把它推广到整个 FFT 范围。** full_A 的优势是只需让 B 的两条配对行反复使用，A 可按小瓦片流读；代价是 A 的完整频谱必须提前产生，经过 B 的整次列变换后再消费。谱进入 L3、而局部行对仍能留在 L2 时，col_A 的短复用距离更有吸引力。平方则失去这种双操作数工作集的差别，应该单独选择。

**比“两个方案择一”更稳妥的设计，是把行结果保留在哪一级缓存作为局部策略。** col_A 无须强求四行全留 L1：可以在每个行对内先完成 A，把它暂留 L2，再让 B 占据较小的 L1 工作集。这个折中可能同时避免 full_A 的全谱复用距离和简单 col_A 的 L1 压力。以下全部是源码事实与条件推导，没有新增测量。

### 9.1 比较对象必须完全相同

本节沿用 N=复数点数、N=R·C、V=16N B；一条 row 有 C 个复数。`fcol` 包含共同的输入解码和外层变换，`frow` 是同一计划的剩余前向；`irow` 是对应剩余逆向；`icol` 包含剩余外层逆变换和最终编码。R32 的非 self 配对仍须处理两条 row，而非只处理一行。

按主人给定顺序，完整执行为：

```text
F / full_A：
  fcol(A) → 对所有行做 frow(A) → fcol(B)
  → 逐 PQ 闭合行对：[frow(B) → pw(A,B) → irow(B)]
  → icol(B)

C / col_A：
  fcol(A) → fcol(B)
  → 逐 PQ 闭合行对：[frow(A) → frow(B) → pw(A,B) → irow(B)]
  → icol(B)
```

这里把 `fwd(A)` 展开为共同的 `fcol+frow`，避免用一个黑盒漏掉其内部中间读写；二者的 FP 运算图、根、位宽、几何、π 布局和总运算量相同。如果 full_A 使用另一个更成熟／更快的完整 forward 实现，应另列“允许各自优化”的比较，不把所有差别归给调度。

本节按问题把结果写到 B，前文写到 A 只是存储角色不同。**改写入目标不等于交换 PQ 的数学操作数顺序。** `q_mul` 虚部是一个乘法结果加到另一个 FMA 中；直接把旧 helper 的 A/B 参数互换，可能改变先单独舍入的是哪一项。应保持逻辑 src_A/src_B 次序，只分离 dst_B；若刻意交换运算顺序，就按新数值路径重新验证包络。[engine.hpp:111](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:111)、[engine.hpp:1613](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1613)

另外，不能把 full_A 偷换成 `fcol(A), fcol(B), frow_all(A), ...`：它让 A 距消费更近、B 的列结果更远，缓存状态已经不同。可以把这种顺序作为诊断，但不能用其结果替主人原顺序下结论。

### 9.2 谱搬运账：full_A 多一个物化边界，不一定多同样数量的机器指令

先假定 fcol、icol 各有一个宏观接口，忽略根、输入 limb、结果 limb、RFO、临时复制和缓存容量不足，按**阶段之间需要保存／重新读取的谱 payload**计：

- full_A：A 的 fcol 写 V；A 的 frow 读 V、写 V；B 的 fcol 写 V；融合行遍读 A、B 各 V，写 B 共 V；icol 读 V。因此 `R=4V, W=4V`。
- col_A：两次 fcol 写2V；融合行遍读2V、写 B 共 V；icol 读 V。因此理想 `R=3V, W=3V`。这一账要求临时 A 行的变换与消费留在所选缓存／可复用局部槽中。

full_A 多的是 **V 读＋V 写**的 A 行变换结果物化边界，共2V=32N B。例如 N16384为512 KiB、N131072为4 MiB、N229376为7 MiB。**这不是说 full_A 必须多出这些 DRAM 流量，也不是 col_A 少做了一次 FFT。**

为避免与正文不同的外层融合程度混淆，各接口口径如下；每格均表示谱读量＝谱写量，不含 I/O 编码等共同费用：

| 共同执行接口 | col_A | full_A |
|---|---:|---:|
| 普通 MUL，icol 包含完整输出尾部 | 3V | 4V |
| 正文 M1 首版，逆外 r8 另走一遍 | 4V | 5V |
| 普通 SQR，消除第二操作数路径 | 2V | 3V |
| 正文大 CT 的 M 接口和已融合 branch front | 6V | 7V |

CT 的逆 branch r8/r4 若仍分成两个宏观阶段，最后一行两边都再加 V。上表的平方若保留独立逆外 r8，同样各加 V。

还必须区分以下三层：

1. **寄存器↔L1 的显式请求。** 同一组 in-place codelet 仍会将 A 的 row FFT 结果写到数组，再由 PQ 读取；两种调度的算术与这些接口 load/store 数量可以基本相同。col_A 的收益主要来自访问靠得近，而非编译器自动消掉所有存取。若还要复制 A 到局部槽，反而多约 V 读＋V 写的局部 copy 请求。
2. **L1↔L2。** full_A 的 A 可能主要从 L2 流入；col_A 若四行挤不进 L1，也可能在变换 B 时将刚算完的 A 暂存 L2，PQ 再读回。此时两者在这一层的物化差距可以大幅缩小。
3. **L2↔L3 及更远层级。** 局部 A/B 行对留得住 L2时，col_A 可以避免在这一层提前写出／重读完整 A。full_A 则把 A 的复用距离拉长到“其余 A 行＋整个 B fcol”。若两份谱仍留在 L2，额外接口便宜；若 A 被挤到 L3，代价变大。L3容量足够也不代表这些传输免费。

“A 已死”同样不会让脏 cacheline 自动消失。col_A 若直接在全局 A 数组上做 frow，之后逐对消费并丢弃，其脏频谱行仍可能写回父缓存；不能无条件兑现3V/3V。可复用 A 局部槽能限制这类最终脏回写，却付出复制、局部存取和空间。full_A 不需要这项新复制，且可沿用完整 forward 的成熟驱动，这是它可能赢的一项真实理由。

### 9.3 融合行遍的工作集与可用行长

**full_A：主要持久数据为 B 的两条行，即32C B。** A 已是最终频谱，在 PQ 时只需两侧各一小块；A 不必整行留在 L1。完成一个 PQ group 后即可做对应逆叶子，再完成该行对的剩余 inverse。r=0、r=R/2的 self row分别用各自配对规则，实际数据需求更小，容量设计按普通双行pair算。

**col_A：简单的完全保留方案是 A 两行＋B 两行，即64C B。** A先变换并保留，随后B变换，PQ消费A/B，再只留下B用于inverse。它是“在指定cache内不物化A”的充分工作集，**不是数学必需的最小内存**。两个 row FFT 可以顺序执行，无需把两套 codelet 的所有寄存器和根同时展开。

令 H_F(C)、H_C(C) 包括活跃根、PQ常数、读入tile、leaf暂存、对齐与冲突余量，则目标cache的近似容量条件分别为：

```text
full_A：32C + H_F(C) ≤ cache 可用容量
col_A ：64C + H_C(C) ≤ cache 可用容量
```

不能给H设为零。普通流读A也会分配L1 cacheline，可能挤出B；“A只用一次”不是硬件旁路声明。N32768、C1024时，full_A的B两行32 KiB，再加约8 KiB residual级根、约4 KiB该pair的PQ表，以及leaf常数、A流和临时，已接近或超出48 KiB。它比col_A的64 KiB更有L1机会，但不能断言一定全在L1。[engine.hpp:1047](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1047)、[engine.hpp:1656](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1656)

作为**候选行长预算**：L1给数据约32 KiB、给其余约16 KiB，则full_A最大二次幂C约1024，col_A约512；前者在根较大时还需下调。L2若仅拿768 KiB作数据预算、留256 KiB给根和其他项，则分别约C16384和C8192。后一组是容量筛选示例，不是本库已准入的形状或无条件驻留保证。当前R32的C≤4096，两者通常都有相当大的L2容量余量。

下面只列主要行数据，不含H；小行不会因为整谱很大就自动失去L1机会：

| N／分解 | 单谱V | 行长C | full_A持久行数据 | col_A保留四行 |
|---|---:|---:|---:|---:|
| 8192／R32 | 128 KiB | 256 | 8 KiB | 16 KiB |
| 16384／R32 | 256 KiB | 512 | 16 KiB | 32 KiB |
| 32768／R32 | 512 KiB | 1024 | 32 KiB | 64 KiB |
| 65536／R32 | 1 MiB | 2048 | 64 KiB | 128 KiB |
| 131072／R32 | 2 MiB | 4096 | 128 KiB | 256 KiB |
| CT M7、229376／R224 | 3.5 MiB | 1024 | 32 KiB | 64 KiB |

**折中H：逐行对的 full_A。** 两个fcol之后，每个pair先完成A，让A暂留父cache或局部槽，再变换B并流读A做PQ＋irow。它在L1可以具有full_A的“两条B行＋tile”活跃模式，在L2之外却保留col_A的短复用距离。H与C可能只是同一顺序循环的不同布局／工作槽策略，而不是必须写两套FFT；关键是不要强行让四条行竞争L1。

还可保留一侧A、只物化另一侧，构成三行加tile的中间方案。R32有15个普通pair和两个self row；若只把每个普通pair的一条A行送到父层，每方向额外物化约15V/32，而非完整V。这只是理想局部账，实际还要计copy、脏写回和cache分配。第一轮不必穷举这些变体，但抽象不能把“col_A必须四行钉在L1”写死。

### 9.4 哪些尺寸更支持主人的猜想

**两份谱及常用根都主要留在L2时，full_A值得优先保留。** N8192/16384的两谱为256/512 KiB，额外A接口有机会仅由L2服务。若col_A引入新copy、更多索引／调用、codelet压力，省掉一个较粗边界不足以抵消这些成本。这里主人的猜想是合理候选；但C=256/512时两方案的行数据本来都较小，full_A也没有很大的容量优势，可能只是持平。

**N32768是最值得直接判定的边界。** 两谱已达1 MiB，加根后不能再说“谱在L2”；full_A的B行数据却恰为32 KiB，col_A为64 KiB。一边是full_A更小的L1活跃集，另一边是提前完成的A可能在fcol(B)期间被挤到L3。静态字节不能决定谁赢，尤其不能把一个谱512 KiB误当整个请求512 KiB。

**N65536/131072的谱主要由L3承载时，我更倾向先测col_A或H。** 此时完整两谱为2/4 MiB，full_A在A上的全局物化与等待更难被L2掩盖，而C/H的128/256 KiB主要行数据通常可留L2。full_A减半到64/128 KiB，仍不能让整个row pair直接变成L1任务，因此可能拿不到足以抵消全局A复用距离的收益。这个判断不是实测，也不排除full_A因更好的内层分块／代码效率获胜。

**大M不是简单按N归类。** M7/N229376的C只有1024，full_A又接近L1容量边界，具有与N32768相似的局部优势；但额外A接口达到7 MiB读写总量，主要在更外层承担。更应该比较H，而不是从N32768的胜负直接外推。M3/5也用实际branch、合法prefix和C判断。

概括成一个待测判据：

```text
T(full_A) − T(col_A)
  ≈ 提前物化／重取A及复用距离增加的成本
   − 较小活跃集减少的容量／冲突代价
   − col_A新增局部copy与管理成本
   + 根复用、代码前端与寄存器排程的差异
```

没有新时间数据，不能给这些项填一个臆测的GB/s后宣布胜者。两种调度都不应默认NT：A完整谱下一阶段就要读取，NT可能反而使full_A的额外物化更贵；先在相同temporal策略下比较。

### 9.5 平方、折回，以及A重复使用

**平方不能照抄两操作数调度。** `A==B`时应只做一次forward：full_A变成 `fcol→frow_all→square+irow→icol`，col_A变成 `fcol→逐pair[frow→square→irow]→icol`。理想宏观谱账是3V/3V对2V/2V；两边都只需一个操作数的闭合两行，即约32C B。full_A在普通乘法中的“工作集减半”优势消失，col_A/H更可能有利或持平。仍可能存在代码／根访问差异，所以不能直接把少2V换算成固定提速；也不能为了让两条路径长得相似而给平方重复生成第二谱。[engine.hpp:1628](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:1628)、[engine.hpp:2450](/home/dev/bigint/libsbn_v4/src/core/pq16/engine.hpp:2450)

**折回比较的是同一个环shape的调度。** N和C由环FFT决定，不由最终an+bn单独决定；按相同c、k、位宽、符号、输入归约和closure比较。当前`mul_folded`先算短积并释放其临时，再做输入归约、环FFT和拼接，完整用时为 `Tmullo(k)+Treduction+Tcyclic(N)+Tassembly`。调度变化仅直接改变Tcyclic，k较大时收益会被其他项稀释；环平方继续用平方账。balanced满周期的wrapped carry和环闭合不能因换结果缓冲而遗漏。[fold.cpp:54](/home/dev/bigint/libsbn_v4/src/plan/fold.cpp:54)、[fold.cpp:69](/home/dev/bigint/libsbn_v4/src/plan/fold.cpp:69)、[variable.hpp:207](/home/dev/bigint/libsbn_v4/src/core/pq16/variable.hpp:207)

若以后同一个完整A谱会被多个乘积复用，full_A的构建成本可以摊销，那是另外一种请求契约，会更支持保留A谱。本题的一次fresh A×B不能把A的forward移到计时外，冒充复用后的速度。

### 9.6 用一个探针程序判定，先不混入新的FFT算法

**建议一个 `schedule_probe`，模式F/C，H作为诊断；不是三套独立内核。** 共用fcol、同一row codelet、根、π/PQ映射、输出编码和逻辑A/B顺序，只改变执行顺序与显式局部槽。主对照严格按§9.1的字面顺序执行。

第一组取M1的N8192/16384/32768/65536/131072，固定R32；它同时覆盖C256..4096、两谱主要留L2到主要由L3承载的区间。再加一个已准入M7/N229376，区分“大谱、小行”。小端可用一个M3/N768作调用开销控制。所有shape只用原来已准入的位宽／linear或cyclic组合。

为分离行长和整谱大小，可在一个固定N上再比较**现有合法切分点**，例如R4与R32；每个切分内F/C必须使用同一运算图。不能任意把C减半、换一套radix／根后仍宣称只测调度；若为此需要新分解，先独立通过其数值准入。第二阶段才允许两策略各自离线选择最佳C，这回答“各自最优谁快”，与第一组“相同C谁快”分开报告。

每个样本从原始limb输入开始，到最终emit／fold拼接结束；每次都重新计算A，fcol(B)不得提前或省略。常用准备、frame和清理边界遵守现有fresh协议。至少分别覆盖MUL、SQR，以及同shape一个已准入的非零k折回点。输出应与旧结果及两候选逐位一致；helper改成写B时保持原FP顺序。实际性能比较仍由持锁方以后执行，本轮不运行。

主场景可重复使用frame地址，fresh在这里表示不复用上次已变换的A，并不等于每次强制冷DRAM。另设轮转frame池的定位场景：按完整报价把总活跃池放到大于L2、连同根和输入输出仍小于单CCD L3的区间。先固定同一页面策略、PAD和谱偏移，再交叉检查THP；不要借助`clflush`或人为整谱copy制造某个候选的劣势。

同一程序记录三类信息即可：

- **主判据：** 配对随机代码布局下的完整fresh时间，分N、MUL/SQR、fold点报告，不把预先做好A的暖路径作为成绩。
- **原因定位：** 各阶段时间，以及现有PMU工具可用的L1/L2填充、L2 miss／writeback、L3供数、load等待、DTLB、指令、spill和前端指标。col_A局部copy字节、B行数据峰值、A复用距离单列。不能仅凭合计“cache miss”解释写分配。
- **诊断模式H：** A先在当前pair完成、暂留L2再消费。如果H消除了C的L1问题却保留短复用距离，应选H而不是把结果总结成full_A猜想得到普遍证明。可选的`Fnear=fcol(A),fcol(B),frow_all(A),...`只用于判断次序敏感性；它不是主对照，也不能用F−Fnear算出一个纯粹、可加的物化常数。

若主对照仍难归因，同一个探针增加很小的批次扫描即可：共同完成两次fcol后，每批先做G个闭合行对的A，再逐对完成B的融合行遍，G取1、2、4、全部。G=1接近C，全部对应Fnear而非F；未消费的A谱上界约32GC B，另有32C B的B行对和根。若随G增大出现明显的A refill／load-wait拐点，才能较有把握地把差异归给复用距离。主计时不插每行计数器读或fence，阶段诊断单独做，避免小粒度C比大阶段F多付测量开销。

建议以已有调优容差1.5%作实用门槛：比值 `T_F/T_C` 的配对统计区间整体低于0.985才明确偏向F，整体高于1.015则偏向C；跨越这些门槛时继续保留“差别未定”，参考代码、frame和实现复杂度，不用单链接的1%赢面定策略。H也按相同规则比较。若不同尺寸段换赢家，离线记录有限选择，运行时仍O(1)查表；不要把一个探针点变成全FFT范围政策。

**本补充的建议：先把full_A作为必须保留的强基线，重点测N16384/32768；较大谱同时测按pair暂存A的H。** 不先为了理论少2V删除完整forward路径，也不因full_A行工作集较小就否定跨算子局部融合。源码哈希复核仍未变；本节仅追加理论分析和CPU0、1上的静态算术核对，没有执行任何性能或库程序。
