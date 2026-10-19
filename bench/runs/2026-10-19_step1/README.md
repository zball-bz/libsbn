# 第 1 步：乘法 asm 与 Karatsuba 段（2026-10-19）

所有者的顺序：1. mul asm 的优化（包括 Karatsuba 段），2. PQ16，3. 移植 team，4. NTT48 多线程。本目录是第 1 步的记录。

## 改动（提交）

- 26f0ca6 1a-b：8×8 以内的乘积和平方改用 v3 的 L0 寄存器列核（每个形状一个实例，按 (an, bn) 查表），`plan::mul` 对 8×8 以内内联一次查表跳转。
- 168a024 1c：Karatsuba 乘积在有 class-1 子问题时一遍归约重组（每项拆成低 52 位和算术高位，对任意 int64 lane 精确），代替 3 遍 add_nc 加一遍规范化折叠；Toom33 阈值 704 → 896 位（728 limb）。
- f4d491a 1d：小尺寸路径 64 字节对齐。生成的标量基例（平方 2..14、le16）入口改为 64 字节，u52.cpp、basecase.cpp、plan/mul.cpp 用 `-falign-functions=64`（代码段 +3 KB）。没有它时，9..24 limb 的调用随无关代码的变化移动 2..8 %。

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

## 留到第 2 步

- u52 ↔ PQ16 的路由阈值：F1 只把乘法的交叉点从 245 移到约 267（平方不变），而 PQ16 的形状台阶（318→332 ×1.30）决定了这一段；PQ16 优化以后两层一起重测、重新生成 `src/gen/route_mul.hpp`。

## 记录

- 规格：`bench/specs/mul-v4-service-1019i.json`（168a024，未对齐；平方 9–12 limb fresh 比 v4-1019h 慢 8 %，两次测量 575d3737、b1f882d9 都如此，由此找到对齐问题），`bench/specs/mul-v4-service-1019j.json`（f4d491a）。
- 驱动 `build/native/bench/perf_mul_v4`（不保留），身份：library_sha256 前 16 位 = 规格的 code。
- 预算账本 `budget_ledger.json`。
- bh 会话导出（代码、trial、运行；`bh session import` 可恢复）：`sessions/mul-v4_small.bhs.tar.xz`（L0、内联、对齐，hot 1..512），`sessions/mul-v4_kara.bhs.tar.xz`（Karatsuba/Toom 段 92..2048），`sessions/mul-v4_leaf.bhs.tar.xz`（9..96 的边界，F4c）。
