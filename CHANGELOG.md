# Changelog

## `v4.0-milestone-binarysplitting` (2026-11-24)

Binary Splitting、NTT48 多核乘法、大尺度内存预算阶梯与基数转换阶段性里程碑（合并自 `refactor` 分支，基线为 `main` `6227f71c`）。

### Highlights

- **`10^9` 位 π（16 核，4.55 GHz 锁频）全面领先 `y-cruncher v0.8.7`**：
  - 默认模式（`--mem 0`）：冷启动总耗时 `10.31 s`（`-29.7%` vs y-cruncher `14.57–14.77 s`），预缺页纯计算 `9.41 s`（`-31.7%`）；Peak RSS 从优化前 `9.48 GiB` 降至 `5.81 GiB`（`-38.7%`）。
  - 平衡预算档（`--mem 5000`）：Peak RSS `4.66 GiB`（低于 y-cruncher `4.74 GiB`），冷启动 `11.29 s`（`-23.0%`），纯计算 `11.11 s`（`-19.4%`）。
  - 极限预算档（`--mem 4500`）：工作帧 `4.40 GiB`（低于 y-cruncher `4.71 GiB`）、Peak RSS `4.22 GiB`（`-11.0%`），冷启动 `13.19 s`（`-10.1%`）。
- **十进制基数转换超越 y-cruncher `20.9%`**：引入 NTT48 频谱复用与 `exact_guard`/`int_root` 作用域分离，`10^9` 位 W16 热身 `format_execute` 从 `0.887 s` 降至 `0.781 s`（`-11.9%`，vs y-cruncher `0.988 s`），默认帧报价 `3.80 GiB`、预算下限 `2.50 GiB`。

### New Features & Optimizations

1. **架构重构与契约强化（`refactor` R5 及基础整理）**
   - `plan/fp` 拆分为 7 个独立编译单元，`fexp_parts`、`plan/mul`、`special/gamma` 按节拆分 `.inc`/部头并保持机器码等价验证。
   - 新增零分配 `common/algo.hpp`（`sbn4::algo`）替换非 `cxx` 层的 STL `<algorithm>/<numeric>`；`tools/check_layout.py --strict` 强制执行系统头文件白名单与分层依赖规则。
   - `frame::take` 增加边界与溢出不变量检查；`team`/`region` 修复 `park_word` 原子操作并仅对值栈执行 `mlock`；`cxx`/`ball` 恢复热路径 SROA 并修复大/短操作数与接近 Ball 比较边界问题。

2. **Phase 2 内核与多线程 NTT48**
   - 初等函数内循环：5 路并行 Hensel `div1`、`hmul` 直调 `core::mulhigh`、`constexpr` 素数对数表；`pq16` 增加 `O(1)` 查表 LUT 与 route-only 规划查询。
   - NTT48 多核重构：直接 4 行转置、行主序融合 Bailey `mulmid`、`M2 <= 8192` 宽编解码、双 rank Flat 执行、非 2 次幂线程数扩展、双 CCD fill-first 路由保护与 `>= 16` 线程上限及 `1M` 阈值统一。

3. **Route A（精确成对除法、线性辅助与调和级数引擎）**
   - 新增 `plan::div_pair_plan` / `plan::div_pair_query` / `plan::divexact_pair_execute`，对共享除数的双分子精确除法在查询期一次性规划（含 `blocks` 路径的 `s0_extra` 顶块长度覆盖，零运行期重查询）。
   - 完善 `plan/linear` 原地线性变换与补码辅助，以及 `series/harmonic` 叶子与合并路径优化。

4. **上层树素因子约分（`SieveDivExact`）**
   - 新增 `src/series/cancel/factored.{hpp,cpp}`：基于无余因子算术级数表（`fac_prog_table`、跨 worker 只读共享）与 32 位精确倒数计数，在 `cancel_plan` 叶子之上跨节点追踪并提取公共素因子 `g = gcd(L.fu, R.fd)`，通过交错 Hensel/IFMA（`gn <= 32`）或共享逆元 `divexact_pair_execute`（`gn > 32`）精确约去，同时保留 `merge_shared` 频谱复用。
   - 支持自动阈值（`gcd_factored = 1`，`D >= 22M` limbs）与测试/基准强制模式（`10..31`），并在 `gcd >= 13` 或超出超块上限时自动关闭。

5. **P1–P3 内存占用削减与全栈 `memory_bytes` 预算阶梯**
   - **P1**：`resident::bind` 零拷贝绑定（`10^9` 位省 `~792 MiB`）；`terminal::root_ratio` 生命周期重排与 `terminal::ratio` 单分量修复；`constant.cpp` 实现精确下界与幂等 `memory_bytes` 预算贯通。
   - **P2**：`series_tree::forks = 1` 在 `D >= 16M` limbs 自动延迟顶层分叉（`10..30` 支持显式覆盖），并把 `fork_plan`/`need_cache` 拆入 `[[gnu::noinline]]` 辅助以控制 worker 机器栈（`bernoulli` 降至 `257.6 KiB`）。
   - **P3**：`merge.cpp` 增加 `ntt_lean` 守卫，`series/plan.cpp` 实现 7 级内存预算阶梯，`mulmid.cpp` 增加完整乘法回退，`radix.{hpp,cpp}` 实现 6 级内存预算阶梯与 `format_dyadic` 回退。

6. **基数转换 NTT48 频谱复用与作用域分离**
   - 新增 `plan::spectrum_from_ntt48_middle`，零重复查询直接从 NTT48 中乘路由构建存储频谱。
   - `radix_format.cpp` 的 `plan_spectra` 在深度 1–8 启用 NTT48 Flat/Bailey 频谱存储，并将 `seam_setup` 与嵌套 `tree_sc` 回卷置于 `exact_guard` / `int_root_run` 之前，避免与主树工作区叠加。

### Verification & Audit

- **独立两轮审计**：由 Claude Fable 5.2 完成全量未提交变更独立审计与复审（终审结论：**Approve**，0 个未闭环 P0/P1；覆盖 `acoth(1511/4093/3202)` 大常量素因子、Catalan 17k W3/W4 列表容量、`fac_divexact_pair` 栈空间守卫、`div_pair_query` 3,500 组随机双长度精确除法、32 位倒数边界与 `zeta3` `gcd=14` 40k 项回归）。
- **门禁与静态检查**：全量 `native` 与 `checked` 门禁套件全部通过，关键 `asan` 与 `tsan` 门禁全部通过；`tools/check_layout.py --strict`（0 违规）、`tools/abort_points.py --check`、`tools/implementations.py --check` 全部通过。
