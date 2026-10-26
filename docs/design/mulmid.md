# 中间积 mulmid

状态：v1 已实现并测量（2026-10-25，分支 mulmid；结果 `bench/runs/2026-10-25_mulmid/README.md`）。主人："I think next should be mulmid, then we port fp; after all we build int div/sqrt/... upon fp div/sqrt/..."。定义问到主人时，主人选了"带误差界的中间积"（不选精确的模 B^L − 1 环积，也不两样都做）。

## 1. 用途

fp 的 Newton 迭代（inv、rsqrt，以及 Karp–Markstein 的 div、sqrt）每一步都有一个乘积，它的高位由迭代本身已知（约等于 1），低位超出精度不要，只要中间一段。整数的 div、sqrt 建在 fp 上，所以也走这里。

- 2n × n 的中间积只要一个长度约 2n 的循环变换，和 n × n 的乘积一样贵；整个乘积（总长 3n）贵 1.5 倍。
- 在 Karatsuba 尺寸，Harvey 的 Karatsuba 中间积和 n × n 的 Karatsuba 乘积一样贵；整个乘积贵 2 倍。
- fp 内核在 k ≤ 512 limb 内有自己的中间积（从 v3-u52 移植，自带）。这里的 mulmid 是整数层的运算，fp 在更大的精度上用它，基数转换（缩放余数树）以后也会用它。

## 2. 定义

输入 a（an limb）和 b（bn limb），1 ≤ bn ≤ an。记 B = 2⁶⁴，P = a·b。

- **窗口：** 从第 lo = bn − 1 个 limb 起，长 len = an − bn + 1 个 limb。这一段里，b 的每个 limb 都和 a 配满了对（"完整的带"）。
- **真值：** T = ⌊P / B^lo⌋ mod B^len。
- **结果：** r[0 .. len)，满足 r ≡ T + c (mod B^len)，c 是整数，−1 ≤ c ≤ 1。
- **c 的范围是数据：** 每个计划在说明里报出它的 [c_min, c_max]（下表），调用者也可以只用全局的 [−1, 1]。

| 实现 | c | 理由 |
|---|---|---|
| 基例的带（64 位 limb，加 2 条保护对角线） | −1 或 0 | 漏掉的是更低的对角线，它们在保护带底部最多累积 bn·(B−1) < B²，向下取整最多少 1 |
| u52（52 位数字，v3 的保护数字） | −1 或 0 | 同理，保护带比窗口底低两个 limb 以上 |
| PQ16、NTT48 的减环（环长 L ≥ an + 1） | 0 或 1 | P 的高位 ⌊P/B^L⌋ < B^(bn−1) 绕回到窗口以下，最多给窗口底进 1 |
| PQ16 折回的减环（环 c ≤ an limb） | −1、0 或 1 | 环加上 P 的低 d 个 limb（mullo）和向上取整的高 d + 1 个 limb，补码 mod B^an 拼回，误差 < B^(bn−1)（`../proofs/mulmid-error.md`） |
| NTT48 中间积（转置截断变换，Flat 和 Bailey） | −1 或 0 | 窗口里的对角线精确，漏掉的是更低对角线的进位，长边下面补零 limb 让它落在窗口底之下 |
| 整个乘积再取窗口 | 0 | 精确 |

- 结果对 B^len 取模：窗口之上的位（P 的第 an 个 limb 起）不在结果里。调用者知道高位（Newton 里约等于 1），用它判断符号和进位。
- 和 GMP 的 mpn_mulmid 不同：GMP 返回精确的带和（an − bn + 3 limb，含 2 个进位 limb）。FFT 的几级算不出精确的带：PQ16 的平衡数字依赖前一个数字的借位，NTT48 的 trunk 位数不整除 64，带的边界和数字的边界对不上。所以统一成"真值的窗口，误差最多 1"。
- 契约 04 的整数一节加一类"近似整数乘积"：误差界作为数据，结果可以随计划不同，但都在界内。

## 3. 接口

和乘法同一个样子（`src/api/mulmid.hpp`）：

| 函数 | 作用 |
|---|---|
| `status mulmid(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn[, tu])` | 一次调用 |
| `mulmid_query(an, bn, limits, plan[, tu])` | 纯查询：计划和确切报价 |
| `mulmid_execute(plan, e, r, a, b[, tu])` | 按计划执行，不会失败 |
| `mulmid_describe(plan)` | 算法、宽度、参数、c 的范围 |

- 存储、线程、失败都和乘法相同：r 不能和操作数重叠；临时量从 `e.stack` 取；失败只有 `insufficient` 和 `unsupported`，失败时 r 不动。
- 计划是自己的类型 `mulmid_plan`，不复用 `mul_plan`：把乘法的计划交给中间积执行是缺陷，类型上就挡住。

## 4. 各级的做法

- **基例：** b 的每个 limb 一行 addmul_1，行长 len + 2，从窗口下两个 limb 开始（保护对角线），最后丢掉低两个 limb。工作量 bn·(len + 2)。
- **u52：** 移植 v3 的 `mulmid.hpp`（IFMA 的带内核、短 a 长带的行流）、`mulmid_kara.hpp`（Harvey 的整数 Karatsuba 中间积，GMP toom42_mulmid 的思路）和 `middle_impl`（转换、保护数字、细带分块）。scratch 在机器栈上，范围按 512 KiB 的栈预算定。
  - 窗口在带的第 40 个数字以下（最多 5 个向量；Newton 形状到 n 30）时整个在寄存器里（`mulmid_win_dec`，2026-10-25，bh 优化轮 mulmid-s1119）：长边直接解码进寄存器（每 8 行一组，行的窗口用 valignq 的立即数，每组解一个新向量；刚解码的长边经内存交给带的非对齐读取要约 10 ns），带累加在寄存器里，窗口的 limb 也直接从寄存器里的带取（`u52_emit_regs`：规范化后每个 limb 取三个数字）。长边窗口之外的部分用第一个、最后一个 64 字节做字节置换得到，不越出数的页（越页的屏蔽读取在相邻页不存在时每次调用多 85–175 ns）。中间积 ÷ mul n × n（同一进程）在 n 11–19 从 1.34–1.50 到 0.96–1.26。
- **PQ16：** 选一个减环 L ≥ an + 1 的形状，用已有的 `mul_pq16_cyclic`（team 上 `mul_pq16_cyclic_team`）算 P mod (B^L − 1)，再取窗口。准入：an + bn 在这个形状的折回范围内（§7 的扫描按总长度准入，均分是最坏的切分；中间积的切分在均分和 (环, 余下) 之间）。
- **PQ16 折回（2026-10-25）：** 比 an + 1 短的减环（d = an + 1 − c ≥ 1 limb）：R = (a mod M)·b mod M，lo = P mod B^d（mullo），H = P 的高 d + 1 个 limb 向上取整（a、b 各最高 d + 2 个 limb 的整个乘积），V = R − B^(bn−2) H − X' + B^c X' mod B^an，X' = (R − lo) mod B^d。条件 bn ≥ d + 2、c ≥ bn + d + 1（Newton 形状到约 4c/3 的键），以及 PQ16 包络准入 (环, bn) 的切分（`pq16-envelope.md` §8：16 位形状到 0.75 × 环）。代价是环加上两个 d 级的小乘积，所以环长的台阶变成按 d 平滑上升，98304 limb 的环也盖住了键 98305–131072（n 49K–65.5K）。
- **NTT48：** Flat 环，选 L ≥ an + 1 的最小环（`ntt48_query_ring`；`ntt48_query_fold` 选的是总长度之下的最大环）。
  - 素数个数由调优表按键定：同一个素数个数的环随长度翻倍，trunk 位数又随操作数变长而变窄，所以要靠不同的素数个数（4–10）把环长排密。
  - 在 team 上按整个素数分给各 rank，emit 之后再把环的进位绕回（2026-10-24 为折回做过，折回没有收益而删掉；中间积的环短三分之一，重新启用）。
- **NTT48 中间积（2026-10-25，主人："we sincerely need transposed TFT"）：** v3 的 TMP（Flat 的第 2 种配方：短边正向截断变换，长边倒序过截断逆变换的转置、逐点乘的转置、截断正变换的转置，倒序 emit），`ntt48_query_middle`。变换长度约为长边的 trunk 数加 8–15 个，按截断（TFT）计价，没有环长的台阶。v4 加的：长边的 lead/top 补零（误差落到窗口之下、证书覆盖到窗口顶），倒序解码走宽解码器，逆变换转置的零尾形式（v3 的 TR = 1 不看 ZT），正变换转置只算 emit 读的 Zw 个向量。team 上按整个素数分 rank，和串行逐字节相同。
  - 2^k 附近乘积的变换正好填满，中间积多出的十几个 trunk 让 M2 翻倍（填充约 0.5），那里环更快；调优按键在两者间选。
  - v4 对乘积做过的优化搬进来（2026-10-25，主人："please migrate the v4 optimizations of NTT into the mulmid"；`bench/runs/2026-10-25_mulmid-u`）：转置的叶子积直接算 convL 的转置（不要 W⁻¹ 的表，全展开），倒序 plane 的 emit 线性读取，转置完整逆变换的缩放并进第一层，转置正向变换用乘积 `tft_blk` 的精确转置 `tft_blkT`，窗口直接写进 r，2.8M limb 起解码一次，近满填充跑完整长度。
  - team 上 A 的谱打包存进 plane，每个 rank 一个变换缓冲（`flat_middle_packed_a`，和乘积的 team 一样；`bench/runs/2026-10-25_mulmid-y`）：8 个 rank 各两个缓冲时，从约 185K limb 起把 CCD 的 L3 填满，np 8 的 Flat 是乘积的 1.5 倍。W8 A/B 0.84–0.93。只在每个 rank 两个缓冲合计到 16 MB（8 个 rank 起）或 32 MB（2、4 个 rank）时打包（`flat_middle_packed`）：更小的变换上打包慢 2–8%（W8 0.5–4 MB 1.03–1.05，W2、W4 4–16 MB 1.02–1.08），到了这两个界两个缓冲反而慢 5–16%（W4 n 524288–651091 打包 0.86–0.92，W2 n 0.96M–1.3M 0.92–0.93）。串行解码一次的尺寸上打包是 1.006–1.011，所以串行保留两个缓冲。
- **NTT48 中间积，Bailey 布局（2026-10-25）：** v3 TMP 在四步布局上的配方（短边正向行、长边倒序的转置逆向行、tile 的转置列和点乘、转置正向行、倒序 emit；不融合），`ntt48_query_middle(…, bailey)`，一级 `ntt48_middle_bailey`。v4 的：长边的 lead 零 limb、倒序行走宽解码、乘积量过的行几何（2^9 槽）、转置正向行只算 emit 读的槽、窗口直接写进 r；team 上各个 pass 按项分给 rank（不按素数），所以 8、16 个 rank 在大尺寸上也能用满。单线程 Flat 更快（1M–3M 是 Bailey 的 0.81–0.88）。
- **整个乘积：** 任何尺寸都能跑，作为覆盖规则的兜底（契约 03），也是 team 上 NTT48 尺寸的候选。
- 以后（实测之后再定）：只解码窗口的 emit（少 emit 约一半），Bailey 环（大尺寸上 Flat 不如 Bailey），很不平衡的形状分块（len ≫ bn 时分成若干个 2bn × bn）。

## 5. 路由和调优

- 中间积 (an, bn) 是 len × bn 乘积的转置，代价接近 len × bn 的乘积。所以路由也按总长度 an + 1 = len + bn 查表，短边 min(len, bn) 小时回到基例或 u52。
  短边有两个界（blob 第 11 版，2026-10-26）：短的 bn 按 len 查，窄的窗口（len < bn）按 bn 查。原来一张表要两种都赢，先输的是短的 bn，
  fp sqrt 的 km_root（(k + 5) × 512，窗口 7..513）在窗口 77 处就离开了 u52。
- 表由调优例程实测（契约 05，`plan::tune_mulmid`，只测中间积的候选）：
  - S 级：基例的带和 u52 在 bn 4–64 上的交点（基例的界），u52 按 1/16 倍频程到它的上限；
  - 每个 PQ16 形状的减环在它能放下的最大 Newton 键和它的 3/4 处各测一次，之间线性插值（2026-10-25：环不是常数）；折回在它能跑的第一、中间、最后一个 Newton 键上测，之间插值；
  - NTT48 环：从 8192 到 2²³ 的 1/8 倍频程格点上，每个素数个数在该键取的环，相同的环只测一次；两个格点之间的键按后一个格点的环计；
  - NTT48 中间积：同样的格点，加上每个素数个数的变换翻倍处前后两个键（代价在那里跳），格点之间线性插值；Bailey 布局的从键 2¹⁸（单线程 2²¹）起，翻倍按整个变换（列 × 行）算；
  - 整个乘积按 1/16 倍频程到 2¹⁹（team 宽度上按比例外推）；
  - 每个 team 宽度一张表：在该宽度上拆分的 PQ16 环、team 上的 NTT48 环、team 上的整个乘积。
  - 短边的两个界最后量（表建好以后）：每 1/4 倍频程的长边 L（128..2¹⁷）上，短边 s（1..256，32 以上步长 ≤ 1.25）作 bn、作窗口各一个
    探针，S 级对的是路由在同一个形状上（不设界）真正取的方法；取格点上 S 级一直不慢的最长前缀。2026-10-26 以前对的是同一个键的
    Newton 形状的代价：窄窗口的总长 an + bn 比 Newton 形状长，路由要更大的环（bn 512 上 1.3 倍），所以界偏小。
    `tune mulmid BASE OUT short` 只重量这两个界，其余用 BASE 的。
  - 宽度 16 的表也拿 8 个 rank 上测的 NTT48 候选来比（表项带宽度 8，路由在 16 个 rank 的 exec 上只用前 8 个，blob 第 9 版；2026-10-25）。原因：16 个 rank 跨两个 CCD，按整个素数分 rank 的 Flat 配方在 16 个里有 6–12 个闲着，同一个配方在 16 个 rank 上比在 8 个上慢（np 7 的 Flat，n 17867：66.8 µs 对 50.2 µs），bh v4-1025h 里 W16 的中间积在 6K–600K 是 mul 的 1.04–1.31，W8 的是 0.83–0.96。mul 自己在这些尺寸上也只用 8 个 rank。
- 调优 blob 加一张表，格式升一版。

## 6. 门禁

- `mulmid_gate`：每一级都和真值比较。真值从 sbn4::mul 的整个乘积取窗口（乘法有自己的门禁）。检查 (r − T) mod B^len 落在计划报出的 [c_min, c_max] 内。还查：报价恰好（帧末接 PROT_NONE 页）、不分配、`insufficient`、说明。
- team 上的版本放进 `mul_team_gate` 或单独一个。
- 最坏输入：全 1、全 0、交替，以及让 c 达到边界的构造（例如带的低位全 1）。

## 7. bh

- 方法名 `mulmid`，横轴 n，形状 (an, bn) = (2n − 1, n)，和 GMP 的 mpn_mulmid_n 同形。
- 要改 bh 的 perfrun（`shape_of` 加 mulmid），这是 runner 的改动，要主人同意。
- 输出不是环同态，残差检查用不了：驱动在计时前自己和整个乘积的窗口对照。
- 对照：GMP 的 mpn_mulmid_n（GMP 的内部函数，库里有导出符号），我们自己的 mul(n, n) 和 mul(2n − 1, n)。

## 8. 步骤

1. 基例和 u52，接口骨架，门禁。
2. PQ16 和 NTT48 的减环，整个乘积兜底。
3. 调优和路由表，team 宽度。
4. 驱动、bh、参照测量（W1、W2、W4、W8、W16）。
5. 优化：只解码窗口的 emit、Bailey 环、分块。
