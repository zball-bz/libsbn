# libsbn_v4 文档索引

本索引区分**现行有效规范**与**历史过程归档**。任何与现行代码或 `AGENTS.md` 冲突的早期文档均以代码和 `AGENTS.md` 为准。

## 1. 现行核心文档

| 文档 | 作用 |
|---|---|
| [../AGENTS.md](../AGENTS.md) | 仓库权威工程规范、构建/门禁/审计/`bh` 纪律与当前主线 |
| [roadmap.md](roadmap.md) | 各模块现状与后续演进路线（模运算、`poly/`、`factor/`、`CBall`/OOC/AVX2） |
| [contracts/README.md](contracts/README.md) | 契约 01–08 总览与执行说明 |
| [contracts/01-values-storage.md](contracts/01-values-storage.md) | 契约 01：表示、零堆分配、零 TLS、显式 `frame` 与别名 |
| [contracts/02-resources-failure.md](contracts/02-resources-failure.md) | 契约 02：资源报价、失败分层与统一 `sbn4::status` |
| [contracts/03-kernel-layer.md](contracts/03-kernel-layer.md) | 契约 03：S/M/L 内核分级、正确性保证、ISA 目录与生成器 |
| [contracts/04-numbers.md](contracts/04-numbers.md) | 契约 04：整数、`mulmid`、`fp` 有界误差与 `ball` 区间语义 |
| [contracts/05-planning.md](contracts/05-planning.md) | 契约 05：规划、调优表与预算阶梯（含现行务实修订说明） |
| [contracts/08-interface.md](contracts/08-interface.md) | 契约 08：C++ `Integer` / `Ball` 值类型接口与 mimalloc 策略 |
| [design/layout.md](design/layout.md) | 源码分层、ISA 目录隔离与文件组织规则 |

## 2. 模块设计文档（`docs/design/`）

- **乘法与变换**：`product-api.md`、`unbalanced.md`、`mulmid.md`、`spectrum.md`、`pq16-next.md`、`ooc-backend.md`
- **整数算术与数论**：`div.md`、`sqrt.md`、`gcd.md`、`radix.md`、`sieve.md`、`factor.md`
- **浮点、常数与特殊函数**：`fp-port.md`、`fp-large.md`、`fp-team-tree.md`、`functions.md`、`bsplit.md`、`bsplit-gcd.md`、`logn.md`、`gamma.md`、`partitions.md`、`special-gamma.md`
- **运行时、Ball 与 C++ 接口**：`team-api.md`、`ball-radius.md`、`allocation-needs.md`、`result-memory.md`、`cpp-wrappers.md`
- **外部参考调研**：`flint-architecture.md`（FLINT 3.7-dev 架构调研）

> 注：上述设计文档多为各模块立项或阶段开发时的设计记录，部分参数/阈值与后续优化轮次可能存在细微演进，实现细节请以 `src/` 和 `bench/runs/` 为准。

## 3. 证明与按需审计产物

- `docs/proofs/`：各内核与数值算法的误差界/正确性论证（由契约 03/04 引用）。
- `docs/audit/abort-points.md`、`docs/audit/implementations.md`：由 `python3 -B tools/build.py audit` 按需校验/更新的审计清单。
- [contracts/checks.md](contracts/checks.md)：2026-11-07 契约 01–05 定稿时的检查项验收明细。

## 4. 历史过程归档（仅供参考，不作为现行约束）

- [working-notes.md](working-notes.md)：2026-10-19 建仓初期与 v3 盘点期的决策流水账（含已失效的早期方案与外链）。
- [pilot.md](pilot.md)：2026-10-19 整数乘法试点切片计划与验收记录。
