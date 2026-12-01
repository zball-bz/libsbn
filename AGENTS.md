# libsbn_v4 Agent Guidelines

本文件是 `libsbn_v4` 仓库的**权威工程规范**。在 `libsbn_v4` 内工作时，以本文件与当前代码为准：
- **不要沿用**上级目录中针对 `libsbn_v3` 的 skill（如 `libsbn_v3/.claude/skills/`）、`v3` 路径或历史 `MEMORY.md` 中的旧阶段约束（例如已结束的 `refactor-freeze`、强制分派特定模型的角色约束、旧阶段待决项）。
- 历史调研与早期工作记录（如 `docs/working-notes.md`、`docs/pilot.md`）仅作背景参考，**不作为现行硬约束**。文档索引见 `docs/README.md`。

---

## 1. 协作与 Git 纪律

- 默认使用**中文**回复；汇报基准结果时只给出方法、版本、对比倍数与 `bh` 页面链接，**不贴裸 run UUID**。
- 合并到 `main`、移动 `bh` 的 `★`（base version）、删除分支/归档标签由项目负责人决定；**禁止 `git push`**。
- 日常开发在当前 checkout 使用普通分支；仅在确需并行工作时创建 worktree。禁止裸 `git stash`。
- 移植或改编第三方代码（如 GMP、FLINT、Hurchalla、mimalloc）时保留原有版权与许可声明。

---

## 2. 必须坚守的核心技术不变量

以下规则由构建与门禁强制校验，改动时必须保持：

1. **核心与计划层零堆分配、零 TLS（契约 01）**：
   - `common/`、`core/`、`nt/`、`plan/` 等非 `cxx/` 层禁止堆分配与线程局部存储（由 `tools/build.py` 的 `check_no_heap` 与 `check_tls` 强制检查）；全部临时存储使用调用方显式传入的 `frame`。
   - 只有 `src/cxx/` 允许使用通用分配器（`third_party/mimalloc`）及作用域 TLS 指针。
2. **ISA 目录隔离与头文件白名单**：
   - 汇编（`.s/.S`）、SIMD intrinsics、内联汇编指令、ISA 专有内建函数（`_mulx_u64`/`_addcarry_u64` 等）只允许出现在 `x86_64/`、`avx512/`（未来 `avx2/`）子目录中，且 `x86_64/` 内禁止出现 AVX-512 指令。
   - 依赖只能沿 `tools/check_layout.py` 定义的层级向下包含，非 `cxx/` 层仅允许白名单内的零分配系统头文件。
3. **统一错误模型（契约 02）**：
   - 全库关闭异常与 RTTI（`-fno-exceptions -fno-rtti`）；公开层（`api/`、`ball/`、`cxx/`、`region/`）统一使用 `sbn4::status`。
   - S/M 级内核不返回错误；`abort` / `SBN4_INVARIANT` 仅用于内部不变式缺陷，可预期的调用方/资源错误必须以 `status` 返回。

---

## 3. 工程实践与反模式（避免历史教条）

- **不再新增 `.inc` 文本碎片**：拆分大文件时优先采用**独立 `.cpp` 翻译单元 + 内部头文件**，必要时配合热路径 `inline` 头文件与基准 A/B 验证；不再为追求 `same_code.py` 逐字节一致而制造非自包含 `.inc` 包含片段（历史遗留 `.inc` 视重构机会逐步收敛）。
- **优先单源布局/dry-run 报价**：新增计划层运算时，优先让报价与执行共享同一套布局/dry-run 逻辑，避免维护容易漂移的手写镜像 `*_query` 魔数公式。
- **性能驱动、闭环验证**：新架构先留好清晰接口，但复杂特化内核与开关矩阵必须在接入真实调用路径或微基准后才合入；写向量/定宽模板内核时务必用 `llvm-objdump` / `clang -S` 检查寄存器溢写与 prologue 污染。
- **编译器优化粒度**：全库默认 `-O2`；对模板密集的定宽/向量算术单元，允许在 `config/sources.json` 中通过 `extra_flags` 单独启用 `-O3`（需经门禁与 `bh` 验证无回退）。
- **计划结构体务实约束**：只有接入 `SBN4_PLAN_SHAPE` 的运算计划才受定长无 padding 限制，不强迫所有高层算法强塞进定长结构。

---

## 4. 构建、门禁、审计与 `bh` 测速

- **常用命令**（`tools/build.py` 自动获取主机基准锁并绑定构建 CPU 2–5；若调用方已持锁则加 `--locks-held`）：
  - 构建静态库：`python3 -B tools/build.py lib --variant native`（支持 `native|checked|asan|tsan|pic|qtime`）
  - 运行门禁：`python3 -B tools/build.py check --variant native [--only <gate>]`（单个门禁须 `≤ 5 s`）
  - 运行扩展测试：`python3 -B tools/build.py extended --variant native [--only <name>]`（手动运行，不与计时重叠）
  - 运行审计清单检查：`python3 -B tools/build.py audit [--update]`（校验/更新 `abort-points.md` 与 `implementations.md`，不阻断日常增量编译；合入 `main` 前跑一次）
  - 构建基准驱动：`python3 -B tools/build.py bench --variant native [--only <driver>]`
- **构建自包含性**：`tools/import_gmp_asm.py` 仅作上游 GMP 汇编溯源校验工具，不作为每次编库的必跑步骤。
- **锁与 `bh` 测速纪律**：
  - `config/toolchain.json` 中的锁路径与 `~/.config/bh/host.json` 保持一致；编译/探针与 `bh` 计时严禁重叠。
  - `bh`（`/home/dev/bigint/bh/bin/bh`）自行持锁与绑核，**不要**在外面再套 `flock` / `taskset`。
  - 禁止在候选 spec 中写 `"base": true`；基准驱动只保留身份 JSON，测完清理二进制；禁止 `sudo` 或调高 `MEMLOCK`。
  - 对比基准必须同类可比（确认 `bh cmp` 无 `cond_differs`，检查 `hygiene: ok`，若 server CPU > 25% 或 sibling > 10% 需标 `+invalid` 重测）。

---

## 5. 当前目录布局与演进方向

```text
src/
  common/     状态、frame、检查宏、无分配算法 (sbn4::algo)、机器原语
  cpu/, team/, region/   CPU 特性检查、多线程 team、显式内存区域
  core/       S/M/L 内核 (标量/u52/PQ16/NTT48、fp、gcd、radix、mont)
  nt/         字/窄宽数论与筛法 (64b/104b 模环、小分解、素数/多项式筛)
  plan/       规划与中大尺寸组合算法 (mul/div/sqrt/gcd/mod/radix/fp 超越函数)
  api/        公开转发头文件
  series/, ball/, partitions/, special/   binary splitting、Ball 区间、p(n)、特殊函数
  cxx/        C++ 值类型 Integer / Ball（唯一允许堆分配层）
```

当前演进主线：定宽与通用模运算体系收口（填平 `n = 9..16` 性能断崖、修复 `ring8_wide` ZMM 溢写、统一小宽模环）→ 一元模多项式库 `poly/` → 通用分解库 `factor/`（General ECM/EECM、SIQS）→ `CBall` / 特殊函数 / OOC / AVX2 可移植性。
