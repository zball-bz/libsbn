# libsbn v4 路线图

最后更新：2026-12-02。核心工程规范见 [../AGENTS.md](../AGENTS.md)，文档索引见 [README.md](README.md)。

## 1. 现状

| 模块 | 状态 |
|---|---|
| 整数乘法（S/M/L） | 在 `main`：标量与 u52、PQ16（含零跳输入优化与线性折回代价）、NTT48（Flat / Bailey / 双 rank Flat / 非 2 次幂并行 / 存储频谱）、不平衡乘积、`mulmid`、team 多核并行、实测路由表 |
| 除法、开方、GCD 族、进制转换 | 在 `main`：均上 team；近期完成 GCD/EXGCD/Jacobi 多轮并行与叶层批处理优化（`gcd-opt`）及 NTT48 存储频谱多块除/开方优化（`div-opt`）；进制转换支持 6 级内存预算阶梯 |
| Binary Splitting、常数与 `p(n)` | 在 `main`：`10^9` 位 π W16 冷启动 `10.31 s`（较 y-cruncher 快 ~30%），`--mem 5000` 档 Peak RSS `4.66 GiB`；`p(10^20)` W16 已核对，10^14–10^17 达 FLINT 3.1–4.4 倍速 |
| 筛法与小整数分解（`<= 104b`） | 在 `main`：素数筛、多项式筛、8-lane IFMA 模环、BPSW、`D=210` 仿射 Stage 2 ECM 与批量 `factor_words`（`factor-opt`） |
| 浮点 `fp`、实 `Ball`、特殊函数与 C++ 值类型 | 在 `main`：`fp` 基本/超越函数、实 `Ball`、Bernoulli / 实 `Γ` 族 / 实 `ζ`、C++ `Integer` / `Ball`（契约 08 草稿 v5，vendored mimalloc） |
| 模运算、一元模多项式 `poly/` 与通用 ECM/P-1（`mod-nt` 分支） | 已完成待合入：定宽 ADX/BMI2 CIOS（`n=2..16` ASM）、零溢写 8-lane `ring8_wide`（`D=1..20`）、`big_mont` + `powmod`/`invmod`/`batch_inv`/`crt`/`is_prime`/`is_perfect_power`/`sqrtmod`/`cbrtmod`/`rootmod`；零堆 `poly/`（AVX-512 IFMA p48 TFT/CRT-NTT、子乘积树、Bostan-Lecerf-Schost 多点求值）；`factor/`（BBLP 5.3 8-lane IFMA Edwards ECM + SIMD BSGS / `poly/` Stage 2 + Pollard `P-1`） |
| GPU SIQS 与 GF(2) Block Lanczos（`siqs-gpu` 单源统一分支） | 已完成双端合流与验证：统一单源 HIP/CUDA 架构（`K0c` 预展开 + `grid(gy, gx)` `fb_idx` 32-bit 桶 + 零增量 32 KB LDS/SMEM `K3` `uint64_t` 掩码与 `blk_n==1/2` 纯寄存器快路径 + 零 Gray-code `uint4` `K4a` + 512-B 超批 `K6`）+ 128-bit GPU Block Lanczos（`s128k/s256k` 16-bit 分片缓存分块 SpMV）。实测：`c100_0` 8060S `50.14 s` / 4090 `18.28 s`，`rsa100` 8060S `35.64 s` / 4090 `13.01 s`，`c90_0` 8060S `7.03 s` / 4090 `3.24 s`；1M×1M Block Lanczos 8060S `2.41×` / 4090 `14.92×` CPU 16T |
| 下一阶段 | 推进 **GNFS**（纯 CPU 精确骨架/并行 Filter/代数开方 + GPU 多项式选择/Special-$q$ 格筛/128-bit Block Lanczos）、复 `CBall`、外存 OOC（契约 06/07）、AVX2 可移植性 |

## 2. 贯穿各阶段的原则

1. **核心层零堆分配、无隐式进程状态**：表、基与 `frame` 由调用者显式持有，避免每线程 TLS 缓存冷启动与冗余计算。
2. **先实后复、一份骨架**：算法以 C++ 模板与 traits 参数化，不引入 `void*` 运行时大方法表。
3. **重运算原生并行，同一宽度确定**：中大尺寸直接利用 `team` 多核并行。
4. **单源布局与实测闭环**：新增计划层运算优先单源 dry-run/layout 报价，所有内核与阈值调整须经门禁 + `bh` 锁频对比验证。
5. **三值 / 分层错误模型**：内核不失败；公开接口统一 `sbn4::status`；`Ball` 不失败（用 `+∞` 半径表示无信息）。

## 3. 接下来的演进阶段

### 近期主线：模运算收口 → `poly/` → 通用分解 `factor/`

1. **定宽与通用模运算收口（当前）**：
   - 修复 `mul_cios` / `redc` 入口的编译器 prologue 污染，为 `n = 9..16` 补齐双链 ADX/BMI2 汇编或定宽约简以填平 `n = 9..14` 性能断崖，统一 `small_mont_max` 与 `max_limbs`。
   - 提供编译期 `fixed_ring<N, Lazy>`（支持可选 Lazy `[0, 2M)`、无分支 `add`/`sub`/`halve`、`mul_u64`），收敛 `nt::mont64` / `powmod_2` / `core::mont` 的割裂。
   - 修复 `kernel::ring8_wide<D>::mul` 数组平移导致的 ZMM 栈溢写（改为编译期环形索引），改进 `sqr`/`add` 寄存器占用并建立微基准，评估与 `nt::ring8` 合并。
2. **一元模多项式库 `poly/`**：
   - 面向 `Z/nZ`（单字素数与多 limb 模数）的多项式乘法（Kronecker 代入 + 已有 NTT48/PQ16 后端）、除法/取模、子乘积树（subproduct tree）与多点求值（ECM/EECM Stage 2 与 `p±1` 的基础组件）。
3. **通用大整数分解 `factor/`**：
   - General ECM / Twisted Edwards EECM（8-lane `ring8_wide` 定宽路径 + 任意精度 `big_mont` 路径，Stage 2 接入 `poly/` 多点求值）；
   - SIQS（多项式筛 + 批量平滑测试 + GF(2) 线性代数），共享 `nt::factor_words` 做大素数余因子分解。
   - **SIQS 后续优化待办（Backlog，双端合流已完成，其余暂缓以优先启动 GNFS）**：
     1. **CPU `filter_run` 加速与 GPU 成本比重标定（高优先级，将直接复用于 GNFS；4090 上 `filter_s` 已占 `c100_0` 总耗时 22%）**：用多线程计数/基数排序并行化 `filter_run` 的 purge & clique-merge 阶段，并按 GPU 筛速重标定 `fb_size / M / lp1 / lp2 / spv_min_p`（当前 `spv_min_p=256` 跳过小素数、`kn_bits` 使用整数 `limb_bits` 截断导致阈值量化误差）。
     2. **`choose_multiplier` 轻微扩展（低优先级，< 1% 均值收益）**：将搜索范围从 `k <= 255, 60p` 放宽至 `k <= 511, 150p`（仅改善 ~10–13% 坏运气长尾样本约 `+0.04..0.14 bit`）。

### 中远期阶段

4. **复数 `CBall` 与更多特殊函数**：
   - 按模圆盘表示的 `CBall`（契约 04 第 6 条）；复 `Γ`、`ζ`（Riemann–Siegel）及按需扩展的超几何/Bessel/erf 等。
5. **大作业架构与外存 OOC（契约 06 / 07）**：
   - 乘法阶段与频谱值正式契约、plane provider 抽象、DAG 作业计划与多盘检查点恢复（见 `design/ooc-backend.md`）。
6. **横向：可移植性与结构清理**：
   - 逐步将现有 `.inc` 片段收敛为独立翻译单元；按需求引入 AVX2 / 无 IFMA AVX-512 后端与运行时分派；整理公开 C ABI（契约 08）。

## 4. 明确不纳入的范围

- 重型计算机代数系统（CAS）范畴：多元多项式、任意数域、p-adic、符号表达式树。
- `gr` 风格的类型擦除运行时大方法表（保持 C++ 模板 + 显式 traits，类型擦除仅限未来 C ABI 边界）。
- （注：与通用分解及级数/特殊函数直接相关的**一元整系数/模 `n` 多项式**已纳入 `poly/` 计划，不在此排除列表内。）
