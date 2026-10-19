# 第 1 步：乘法 asm 与 Karatsuba 段（2026-10-19）

所有者的顺序：1. mul asm 的优化（包括 Karatsuba 段），2. PQ16，3. 移植 team，4. NTT48 多线程。本目录是第 1 步的记录。

## 改动（提交）

- 26f0ca6 1a-b：8×8 以内的乘积和平方改用 v3 的 L0 寄存器列核（每个形状一个实例，按 (an, bn) 查表），`plan::mul` 对 8×8 以内内联一次查表跳转。
- 168a024 1c：Karatsuba 乘积在有 class-1 子问题时一遍归约重组（每项拆成低 52 位和算术高位，对任意 int64 lane 精确），代替 3 遍 add_nc 加一遍规范化折叠；Toom33 阈值 704 → 896 位（728 limb）。
- f4d491a 1d：小尺寸路径 64 字节对齐。生成的标量基例（平方 2..14、le16）入口改为 64 字节，u52.cpp、basecase.cpp、plan/mul.cpp 用 `-falign-functions=64`（代码段 +3 KB）。没有它时，9..24 limb 的调用随无关代码的变化移动 2..8 %。

- 51ac7d8 1e：小尺寸乘积代码 56 KB → 18 KB（见下面 1e 一节）。

## 结果

同一次运行内的 ABBA 配对（bh 会话 mul-v4_small，`plan::mul`，hot，对第 1 步之前的 2d37027；trial 1.5 = f4d491a）：

| ÷ 2d37027 | 1–4 | 5–8 | 9–16 | 17–64 | 65–91 | 92–181 | 182–245 | 246–347 | 348–512 |
|---|---|---|---|---|---|---|---|---|---|
| mul | 0.487 | 0.712 | 1.001 | 0.996 | 0.996 | 0.994 | 0.935 | 1.004 | 1.003 |
| sqr | 0.632 | 0.884 | 1.005 | 0.995 | 0.987 | 0.998 | 1.006 | 1.004 | 1.006 |

u52 内核本身（会话 mul-v4_kara，`core::mul_u52`，对 df9221b；trial 1.5 = 168a024）：mul 92–181 1.008，182–363 0.937，364–571 0.894，572–1024 0.926，1025–2048 0.921；sqr 1.004。服务里 u52 只用到 245 limb（平方 347），所以服务上能看到的只有 182–245 这一段。

服务 fresh 测量（`bench/specs/mul-v4-service-1019j.json`，标签 `libsbn:v4-1019j`，code `5c1e5916478efbd0`，1..512 limb；更大的尺寸代码与 v4-1019h 相同，没有重测），运行 `ed6e8b87-f304-4b70-b2c1-3cc8561f4576`，hygiene ok：

| v4-1019j ÷ 对照（fresh，CROSS） | 1–4 | 5–8 | 9–16 | 17–64 | 65–256 | 257–512 |
|---|---|---|---|---|---|---|
| mul ÷ GMP mpn | 0.72 | 0.76 | 0.71 | 0.33 | 0.28 | 0.27 |
| sqr ÷ GMP mpn | 1.03 | 0.93 | 0.84 | 0.41 | 0.31 | 0.30 |
| mul ÷ v3 服务 `main-1008` | 0.008 | 0.033 | 0.055 | 0.136 | 0.394 | 0.675 |

第 1 步之前 mul 在 1–4 limb 是 GMP 的 1.37 倍，现在是 0.72 倍。

- 页面（mul，v4-1019j 为基准，v3 与 GMP）：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul%3Alibsbn%3Av4-1019j%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%3Amain-1008%22%7D%2C%7B%22k%22%3A%22mul%3Agmp%2Fmpn%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C256%5D%2C%5B257%2C512%5D%5D%2C%22rel%22%3Atrue%7D
- 页面（sqr）：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22sqr%3Alibsbn%3Av4-1019j%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22sqr%3Alibsbn%3Amain-1008%22%7D%2C%7B%22k%22%3A%22sqr%3Agmp%2Fmpn%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C256%5D%2C%5B257%2C512%5D%5D%2C%22rel%22%3Atrue%7D

跨次比较（fresh，v4-1019j ÷ v4-1019h）在代码没变的区间也偏 3..5 %（mul 257–512 0.955，sqr 92–512 1.034）：这个量级的结论只用同一次运行内的配对。

## 没有采用的尝试（都在同一次运行内配对测过）

- F2，平方块核把非对角的 hi 半部分放进单独的桶（同 `mul_u52_blocks<SPLIT>`）：平方慢 0.5..6 %（叶子越接近阈值越慢；2 次计时）。补丁不保留。
- S1，平方单独的 Karatsuba 阈值 144 位（原来与乘积共用 112）：114..144 位改走基例后 0.986..1.051，没有收益。
- F4c，a、b 两个操作数在一个循环里解码：9–16 limb 慢 4.5 %（每块掩码加载）或 8.6 %（只在尾部掩码）。

## 1e：缩小小尺寸乘积的代码（所有者："basecase 乘法表也太大了吧；最后也就比 gmp 不相伯仲"）

1..16 limb 的乘积和平方原来占 56.4 KB 代码段（basecase.cpp 37.1、asm 平方 2..14 17.3、le16 1.4、le6 0.6），GMP 的 mul_basecase + sqr_basecase 一共 4.4 KB。提交 51ac7d8 之后是 17.8 KB（另有 0.6 KB 的表）：

- L0 核内部本来就把长的操作数放前面，a×b 和 b×a 是同一段代码重复了一遍：改成调用前先交换，只留 an ≥ bn 的形状（36 个，不再是 64 个）。
- asm 平方 2..8 和 L0 平方是同一份代码：`core::sqr_basecase` 在 8 以内直接用 L0 平方。asm 平方 13、14（5.8 KB）不在服务路由上（平方从 13 limb 起走 u52），删掉，并加了 `route_sqr_basecase_max <= 12` 的 static_assert。le6 没有任何调用者，删掉。
- an = 5..8 改为每个 an 一个行核，用循环处理 bn（生成的 `mul_rows.S`，共 1.6 KB）。行核用的是 L0 的寄存器列行：每行做完把未完成的列整体下移一个寄存器，行计数放在 rcx。an ≤ 4 仍是每个形状一个 L0 实例（10 个，1.5 KB）。交换之后查一张 8×8 的表（4 参数核，bn > an 的槽位为空）。

同一次运行内的 ABBA（bh 会话 mul-v4_size，`plan::mul`，hot，对 a512dc2；`mulbench small 24`：n×n、平方，以及 mulr = 长边为 n 的不对称形状的平均；代码段一列是 bh 量的整个 mulbench 的 .text 差）：

| trial | 代码段 | mul 2–4 | mul 5–8 | mulr 2–4 | mulr 5–8 | sqr |
|---|---|---|---|---|---|---|
| 1.1 去重 | −16.3 KB | 1.00–1.03 | 1.00–1.01 | 1.00–1.04 | 0.97–1.02 | 1.00 |
| 1.4 全部改行核 | −31.1 KB | 1.09–1.15 | 1.03–1.07 | 1.05–1.19 | 1.03–1.11 | — |
| 1.7 混合 + 去掉平方 13/14（采用） | −35.7 KB | 1.00–1.03 | 1.02–1.06 | 1.00–1.06 | 1.04–1.12 | 1.00–1.02 |

- 1×1 是每次运行测的第一个点，代码不变时也在 0.73..1.32 之间跳，不作为判断依据。
- 1.5 的派发写成 `an <= 4 ? 三角下标 : an + 5`，被编译器拆成两条带乘法的路径；在不对称形状上（每次调用都要重新算派发）慢 30–40%。1.6 改成先交换、再按 (an−1)·8+(bn−1) 查 8×8 的表，就没有这个问题了。n×n 测不出这个差别：编译器把 n×n 的派发提到了循环外面。

服务 fresh 测量（`bench/specs/mul-v4-service-1019k.json`，标签 `libsbn:v4-1019k`，code `7a39a8aa4855b994`，1..64 limb，运行 `6cec6913-f4fa-41fc-b0b0-e3205668c903`，hygiene ok）：

| ÷ GMP mpn（fresh，CROSS） | 1–4 | 5–8 | 9–16 | 17–64 |
|---|---|---|---|---|
| mul v4-1019k | 0.75 | 0.78 | 0.68 | 0.32 |
| mul v4-1019j | 0.72 | 0.76 | 0.71 | 0.33 |
| sqr v4-1019k | 1.05 | 0.94 | 0.87 | 0.40 |
| sqr v4-1019j | 1.03 | 0.93 | 0.84 | 0.42 |

- 页面（mul，GMP 为基准）：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul%3Agmp%2Fmpn%3A6.3.0-zen3%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%3Av4-1019k%22%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%3Av4-1019j%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D
- 页面（sqr）：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22sqr%3Agmp%2Fmpn%3A6.3.0-zen3%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22sqr%3Alibsbn%3Av4-1019k%22%7D%2C%7B%22k%22%3A%22sqr%3Alibsbn%3Av4-1019j%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C64%5D%5D%2C%22rel%22%3Atrue%7D

剩下的 17.8 KB 里，平方占 11.3 KB：L0 平方 2..8 3.9 KB，asm 平方 9..12 7.4 KB，都是按 n 完全展开的。如果平方也改成按行循环，大约还能再省 8 KB。代价需要测；GMP 的 sqr_basecase 是 3.2 KB，在 12 limb 比我们慢约 10%。

## 1f：平方（所有者："平方"）

探针、数据和分析在 `sqrloop/`。

- 平方的循环版在 4..8 比 GMP 慢 8–11 %，比旧的展开核慢 24–34 %，所以平方保留展开。
- 展开改成寄存器列。6..12 做成一个共享核，每个 n 只剩入口和第 0 行，比每个 n 一份只慢 0–4 %。
- 采用的组合（d8b29d3）：
  - 2、3：GMP 的专门分支；
  - 4、5：全寄存器；
  - 6..12：共享核。
- 平方代码从 11.1 KB 降到 4.9 KB，库 .text 少 6528 B。

| | 2–3 | 4–5 | 6–8 | 9–12 |
|---|---|---|---|---|
| 经 plan::mul，hot，ABBA，新 ÷ 旧 | 0.85 | 0.89 | 0.96 | 0.92 |
| fresh 服务测量 v4-1020a ÷ GMP | 1.02 | 0.87 | 0.90 | 0.83 |

v4-1020a 含 abd91d3 的接口修正。

## 留到第 2 步

- u52 ↔ PQ16 的路由阈值：F1 只把乘法的交叉点从 245 移到约 267（平方不变），而 PQ16 的形状台阶（318→332 ×1.30）决定了这一段；PQ16 优化以后两层一起重测、重新生成 `src/gen/route_mul.hpp`。

## 记录

- 规格：`bench/specs/mul-v4-service-1020a.json`（d8b29d3，1f，含 abd91d3），`bench/specs/mul-v4-service-1019k.json`（51ac7d8，1e），`bench/specs/mul-v4-service-1019i.json`（168a024，未对齐；平方 9–12 limb fresh 比 v4-1019h 慢 8 %，两次测量 575d3737、b1f882d9 都如此，由此找到对齐问题），`bench/specs/mul-v4-service-1019j.json`（f4d491a）。
- 驱动 `build/native/bench/perf_mul_v4`（不保留），身份：library_sha256 前 16 位 = 规格的 code。
- 预算账本 `budget_ledger.json`。
- bh 会话导出（代码、trial、运行；`bh session import` 可恢复）：`sessions/mul-v4_small.bhs.tar.xz`（L0、内联、对齐，hot 1..512），`sessions/mul-v4_kara.bhs.tar.xz`（Karatsuba/Toom 段 92..2048），`sessions/mul-v4_leaf.bhs.tar.xz`（9..96 的边界，F4c），`sessions/mul-v4_size.bhs.tar.xz`（1e，代码大小），`sessions/mul-v4_call.bhs.tar.xz`（接口开销，abd91d3），`sessions/sqr-v4_loop.bhs.tar.xz`（1f，平方）。
