# P1b 分段进位证明与接入边界

结论：可以在每个原 front 内，把完整 pack 块分段，以零边界产生临时 limbs 和一个尾标量，再做段函数扫描与局部修正，得到与原串行 front 相同的整数表示。随后保留原 front closure 的顺序和条件。该结论不需要一位 carry、不需要“只修一个字”，也不改变浮点运算或数值准入。

本稿先给可独立实现的 `segcarry` 整数层证明，再列 codec 接入义务。整数层只消费规范化的逻辑 limbs 和尾标量，不接收 FFT 系数、不选择 codec，也不改 `pq16.cpp`。已完整读本轮 `PLAN.md` 及 `../2026-10-21_pq16redesign/METHODS.md`；只写本文件，未编译、计时或执行库程序。源码引用相对仓库根目录。

## 1. 定义、范围及合法切口

记 β=2^64，`wide=unsigned __int128`。段由 m≥2 个完整逻辑 limb 构成，低位在前。其零边界输出为

`U = Σ u[i] β^i，0≤u[i]<β，0≤U<β^m`，尾标量为 h。

先要求 codec 的整数恒等式 `S = U + h β^m`。S 是固定 round/pack 后该段系数表示的非负整数；它不是截断到实际结果长度的字节串。第 6 节从当前 pack 链导出这条恒等式。

`vx_emit` 有 M1 的四个 fronts 或 M3/5/7 的 M 个 fronts；每 front 的逻辑长度为 `len*B/32` limbs（`src/core/pq16/variable.hpp:304`）。统一切口取每 front 内 32 complex 点的整数倍：这是 64 个 B-bit digits，正好 B 个 limbs。B16 narrow/wide 也保留整次 `vx_emit64n/w`，即 16 limbs。不要切入 slot、bit gather 或半个 pack。j 按 256 点对齐另可保证 8B limbs 的 64-byte 整行边界，但不是数学最低粒度。

所有 worker 共用原全局 `F`、bias、coefficient_terms、narrow/wide 选择和根索引。当前正式 vx 路径是 B16 balanced、B17–19 unsigned/balanced、B20 balanced；模板可作额外整数测试，不等于新增 unsigned B16/B20 的正式准入（`src/core/pq16.cpp:128`、`:138`、`:208`）。

## 2. 段传递函数和封闭域

取 H=2β−1，输入 carry 域为 `0≤c≤H`，从而 m≥2 保证 c<β^m。加上真实段入口 c 后：

`S+c = ((U+c) mod β^m) + F(c) β^m`，

`F(c) = h + floor((U+c)/β^m) = h + [c≥τ]`，

其中 `τ=min(β^m−U,H+1)`，H+1 表示永不触发。τ 从不为零。

原 `q_chain` 中 `prev_hi` 的末 lane 是 uint64，`cin` 是目标平台的 32-bit unsigned。因此原零边界尾标量

`h = wide(hi_lane7) + cin ≤ β+2^32−2`，

`F(c) ≤ β+2^32−1 < H`。

这是一个不依赖各 codec 紧界的保守封闭域证明。它不证明任意伪造的 `q_chain` 都可进入 SIMD pack；接入只抽取真实零边界段的状态，修正不把任意 65-bit c 塞回 `q_chain.cin`。

整数工具可采用更宽的契约 `0≤h≤H−1`，其输出仍≤H。若仅允许真实 codec 尾部，也可检查更紧的上述原始 h 界。常函数结果允许达到 H；非恒定函数的低值必须≤H−1。

## 3. 流式摘要、阈值及复合

builder 按顺序观察每一个逻辑 limb，保存：m、最低两个字、从索引 2 开始的首个非 FF 字的索引和值；没有该字则记录全 FF。不得从最终 `r` 回读来建摘要，因为 `vx_store` 会裁掉一部分逻辑输出。

设 L=u[0]+βu[1]。如果索引≥2 存在非 FF 字，则 `β^m−U>H`，阈值为 never。若这些高字全 FF（m=2 时为空，亦视为全 FF），有 `β^m−U=β²−L`。不直接构造 β²，实施方法是：

```
inverted = (wide(~u[1]) << 64) | ~u[0]; // β²−1−L
τ = inverted >= H ? H+1 : inverted+1;
```

比较发生在加一之前，因此不会产生 128-bit wrap；L=0 也正确得到 never。H、H+1 和阈值都用 wide，禁止 `1<<128`。若 builder 已记录高位非 FF，不做该低字公式。

组合方向规定 `compose(after=G,before=F)=G∘F`。若 F 为常函数 v，结果是常数 G(v)。否则设 F 的低值为 h、阈值为 τ，计算 a=G(h)、b=G(h+1)。G 是常数或单台阶，故 b−a∈{0,1}：相同则组合为常数 a，不同则组合为 `a+[c≥τ]`。每种表示都与实际函数相等，因此复合结合。

这是一族对复合封闭的函数，**没有单位函数 c↦c**。owner 顺序扫描直接从真实 initial 开始即可：记录本段 c，再令 c=F(c)。若以后做 exclusive parallel scan，须额外提供 identity tag；不能拿常数零或 `(h=0,τ=0)` 冒充单位元。

## 4. 修正、129-bit 边界和写所有权

给定段摘要及真实 c，只求 `(U+c) mod β^m`。不得用一次不检查溢出的 128-bit 加法假装得到完整低两字之和；真和可能需要 129 位。一个直接实现是两次宽加法：

```
t0 = wide(low0) + uint64_t(c);
new0 = uint64_t(t0); k0 = t0 >> 64;
t1 = wide(low1) + uint64_t(c >> 64) + k0;
new1 = uint64_t(t1); spill = t1 >> 64;
```

每一次和都小于 2β，能由 wide 精确容纳，spill∈{0,1}。若 spill=0，其他字不变；若 spill=1，则把索引 2 到首个非 FF 字之前的 FF run 置零，并把该非 FF 字加一。若没有非 FF 字，则其余全置零，向段外的溢出为一；不直接写下一段。

修正需要的原始值都在摘要中，因此 `repair(index,value)` 可以只调用写回 callback，不读取目的数组。其最终段外溢出必须等于 `[c≥τ]`；出段总 carry 是已扫描得到的 h 加该位。最坏可能改写整段，不能声称只修一字或串行尾部有固定常数上界。

callback 的 index 是段内逻辑索引；调用方映射到全局 limb，再裁到本段拥有的 `r`/有效 tail。扫描及 repair 阶段不能修改原始摘要；其他 worker 不能写本段，原跨 front closure 必须等全部 repair 完成。没有实际存储的逻辑字仍参与摘要和进位，但 callback 不应为其生成越界地址。

## 5. 段拼接为何恢复原 front

设 front 依次由 S0、S1……组成，段长度分别 m0、m1……；同一 S_i 的零边界摘要为 U_i、h_i。给首段入口 c0，逐段扫描 `c[i+1]=F_i(c[i])`，修正出 `V_i=(U_i+c[i]) mod β^m_i`。第 2 节逐段恒等式相加，段间的 c 项抵消，得到：

`Σ S_i β^(Σ_{j<i}m_j) + c0 = Σ V_i β^(Σ_{j<i}m_j) + c_last β^(Σm_i)`。

低位余数及非负商的表示唯一，所以 V_i 拼成的整个 front 以及 c_last，均等于从同一个 c0 连续运行原正确 pack 链得到的值。这里比较的是 front 的**完整逻辑长度**，不是实际结果的 `size`。

首版采用所有段零 chain 的统一方式：linear signed 的 front0 扫描初值为 m_bias，其余 front 为零；unsigned 和 cyclic 所有 front 初值为零。原 `vx_fronts::init` 不再另注入一次。也可把 m 注入唯一首段后扫描初值零，但不能混用两种办法。

各 front 只向旧 closure 提供恢复后的 limb 内容和准确 wide trailing。closure 应适配接受 trailing 标量，不为复用旧签名而把 65-bit carry 强塞进 cin。原 front 间进位尚未在上述扫描中加入，须且只须由原 closure 加一次。

## 6. 从当前 codec 导出 S=U+hβ^m

### 6.1 通用 variable slot 路径

令 D=2^B、σ=D²。`vx_pair` 固定 round/bias 后得到非负整数 e、o，定义 a=e+D(o mod D)，b=floor(o/D)+floor(a/σ)，l=a mod σ。于是精确有：

`e+D o = l + σ b`。

代码中的 `raw`、`out` 和 mask 正好实现 a、b、l（`variable.hpp:77–97`）。a 在旧系数范围内远小于 2^64，不发生机器加法丢位。对 slot i，规范化步骤为：

`v_i=l_i+b_(i−1)+κ_(i−1)`，`z_i=v_i mod σ`，`κ_i=floor(v_i/σ)`。

零边界令 b_(-1)=κ_(-1)=0；末尾 h=b_last+κ_last。把各步乘 σ^i 后相加即得 `Σ(e_i+D o_i)σ^i = Σz_iσ^i+hσ^L`。

每次 `vx_emit64` 连续产生 32 个 slot，即 64 个 digits；`σ^32=β^B`。`vx_pair_words` 是这些已规范化 slot 的连续 bit 拼接，故恰好产生 B 个 limbs。完整块末端的 h 已是 limb 边界 carry，无需再乘或除 2^B。这里的末端状态是最后一个 `vx_pair` 的 `prev_hi` lane7 加 cin；不能只取 cin，也不能把 slot 内部状态当任意 limb 切口。

一位 slot ripple 的充分条件是 `out<σ`，它使 mask 路径每个未带 cin 的 sum≤2σ−2。`variable.hpp:73` 的粗注释不能单独作为所有 B 的证明：

- B18–20：使用已加 bias 的非负整数界 C<2^52，得到 `out<2^(52−B)+2^(52−2B)+1<σ`，足够。它由当前 unsigned cap 及 balanced cap/bias 公式给出；不能把未加 bias 的 FFT coefficient 界直接当作 C 界。例如 B20、N2048、full-support cyclic 的 terms=4097，2K=2252349571069950，略大于2^51，仍远小于2^52；原 magic rounding 的条件与加 K 后整数容器的条件是两件事。
- B17：只用 C<2^51 太松。当前 linear/cyclic cap 均 N≤32768，全周期最多 2N digits；unsigned 系数<2N(D−1)²<2^50。balanced 的 `terms≤2N+1`，令 `K=ceil((terms*D²/4+2)/(D−1))*(D−1)`，则 `2K<(N+1/2)D²+2D+2<2^50`，也足够。因此 `out<2^33+2^16+1<2^34=σ`。依据为 `numeric_domain.hpp:18`、`:30`、`variable.hpp:177`、`:335` 及 `pq16.cpp:170–182`，不是从实测误差直接推整数界。
- B16 通用路径：out 可以超过 σ，不使用上述一位充分条件。原代码在任一 sum>2σ−2 或入口 cin>1 时走逐 slot 的标量归一化；其余情况正好满足一位条件（`variable.hpp:84–97`）。C<2^51 给 `out≤2^35+2^19−1`，从零 carry 起可归纳 κ≤9，故标量 `sum+carry` 不会接近 uint64 溢出。必须保留该回退；正常 biased B16 另可能选择 narrow/wide，不要求所有已准入 shape 都实际命中回退。

此处沿用原 round 的合法整数范围；没有证明 FFT 的统一误差上界，也不扩展数值准入。对于 signed，fronts≤F 的 bias 保证非负。linear 的后续无偏置 fronts 也不要求负 carry：令 qA=floor(64an/B)、qB=floor(64bn/B)，每个编码操作数的最高可能 digit 分别在 qA/qB，且为非负数（整 digit 长度时是附加的 0/1 carry；部分 digit 时最高字不足 B 位，符号位为零）。最高乘积系数 qA+qB 因而非负，更高处全零。无偏置区起点 E≥an+bn，且完整 front 使 J=64E/B 为整数，故 J≥qA+qB；这些 fronts 只有非负的最高系数或零。不得按 worker 的局部长度重算 F 或 bias，否则该论证失效。

### 6.2 B16 narrow/wide 路径

`vx_emit64n/w` 每次仍处理 64 digits，但先组成四 digit 的 β 基数项 p_i，再拆 `p_i=lo_i+β hi_i`（`variable.hpp:131–174`；`engine.hpp:2006–2028`）。narrow 的条件 `2K(2^16+1)<β` 保证两个 digit 的 pair 本身不溢出；wide 另外保留 pair 的高半部及合并 carry，不能删掉它们。

`q_chain_step` 把前一个 hi 加到当前 lo，并传播一位加法 carry：两个 uint64 及入口位的和≤2β−1，归一化结果精确。与 slot 路径相同的消项证明给出 `S=U+(hi_last+cin)β^m`（`engine.hpp:2056–2070`）。在每个独立段将整个 chain 清零，保持原 narrow/wide 判定；不要因分段让大 K 改走 narrow。

### 6.3 实施仍需验证的桥接

纯 `segcarry` 测试只能证明第 2–5 节。必须另用原 pack 的真实输出，核对完整逻辑 limb 顺序、B17–20 的跨 slot bit gather、B16 narrow/wide/fallback，以及最终 h 的单位。不能把“抽象整数测试通过”写成 SIMD codec 逐位门禁已通过。

## 7. signed tail、cyclic 与旧 closure 等价

若最后一个 biased front 结束于 limb E，其 biased digits 的权重和为 `m_bias(β^E−1)`；只在全局开头补 m 后，整体变为 `P+m_bias β^E`。因此必须保留 `vx_close_signed` 的原顺序：前面 fronts 的 carry 依次 ripple；检查 `[size,E)` 为零；若存在下一 front，则加 carry 后首字为 m、spill 后续为零且其 trailing 静默；否则末 trailing 加 acc 等于 m（`variable.hpp:188–205`）。段扫描恢复各 front 后，这些运算和判定的输入与旧实现相同，故结果也相同。

tail 是一个全局窗口，不是每个 worker 的独立尾数组。只留一份，按逻辑 pack 分配唯一写者；修正后 join，再运行上述 closure。`vx_store` 在跨 size 的向量处可能把低于 size 的 shadow 也存进 tail，其余 shadow 还可能未初始化；旧 closure 不读 `[tail_base,size)`。等价门禁应比较 r、`[size,tail_end)`、front trailing 和 closure 结果，不把未读 shadow 当第二份 payload（`variable.hpp:112–117`、`:191–205`）。

cyclic 不注入 linear 的 m；全部 fronts 的 bias 为 `m(β^L−1)`，在模 β^L−1 下为零。恢复各 front 后沿用 `q_chains_close_cyc` 的原 front 次序、end-around 加法和最终全 FF 归零（`variable.hpp:316–319`，`engine.hpp:2096–2111`，`pq16.cpp:223–224`）。无需发明新的环上固定点扫描，也不假设只有全 FF 才会绕回。

多位 c≤H、环长 L≥2 时，一次完整绕圈后的余量≤1；若溢出，余数<c<2β，而再加一不可能重新溢出 β^L。旧 closure 的循环可保留。入口从某个 front 后缀开始时，该后缀本身至少两个 limbs，原字循环同样安全。

## 8. 实装接口和门禁

`src/core/pq16/segcarry.hpp` 中，`builder::append(word)`／`append(ptr,count)`收集逻辑limbs，`finish(high)`返回`segment`；builder不持有结果指针。`segment`与`transfer`分开，组合后的函数没有原段低字和FF run，不能拿它修正单段。空段不产生segment；扫描直接使用initial。

便捷入口为`summarize`，纯函数为`valid`、`apply`、`compose`，修正为`repair(segment,c,store)`／连续数组重载，front顺序扫描为`prefix(segments,count,initial,incoming)`。finish采用较紧的`raw_high_limit=β+2^32−2`；组合transfer允许完整封闭域H。append块追加在发现首个高位非FF字后只累计剩余长度，因为第3节证明后续值已不参与摘要。验证记录见`README.md`。

必须覆盖：

- m=2、3、长段；c=0、β−1、β、H；h 在真实界及工具允许界；τ 为 1、β、H、never。
- 低两字为 0、全 FF、刚好产生 129-bit carry；高位立即非 FF、长 FF run、全 FF；修正越界 canary。
- 任意分段的拼接与大整数标量 oracle；compose 两种方向、常函数、结合性；不得只用与实现同构的阈值代码作 oracle。
- clipped r/tail callback：size 在 pack 中部、tail 横跨 worker、无下一 front／有 spill；逻辑未存字仍影响 trailing。
- 真实 codec：B16 narrow、wide、通用多位回退，B17–20；M1/3/5/7；signed/unsigned 按已支持组合；linear/cyclic、MUL/SQR及不平衡输入。
- 原 forward/round 浮点图与原整数输出逐字节对照；raw full-support cyclic、all-ones 零代表和 wrapped 输入；worker 采用相同 MXCSR/rounding/FTZ/DAZ。

本稿数学结论不依赖并行计时。接入前应先在单线程执行全部分段流程，比对每个 front 的有效输出及 wide trailing；再引入 worker。stage、chain、摘要、对齐和单份 tail 必须计入对应栈或 frame 的真实报价，不能重复计入，也不能省略。
