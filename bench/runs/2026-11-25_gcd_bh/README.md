# GCD / EXGCD / Jacobi 全规格 `bh` 基准归档（2026-11-25，分支 `gcd-opt`）

- **代码提交**：`gcd-opt` [`c7e8efe9`](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_engine.inc)（基于 Round-2 `78dfda5f` 与基线 `main` `117373c2`，已完成全部代码审计修复与门/扩展验证）
- **驱动身份**：[`drivers/perf_gcd_v4-1125opt.json`](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-25_gcd_bh/drivers/perf_gcd_v4-1125opt.json)
  - `code`: `eb062322bd6af865`
  - `library_sha256`: `eb062322bd6af8652182161ec16d79df8283956fef028483c23f5084691a6405`
  - `stripped_sha256`: `6d93693ba8381abcf9a10b8534e98ccf51acbaa1d35c05c62b5655ffe0924f55`
  - 编译器：`Ubuntu clang version 21.1.8` / `Ubuntu LLVM version 21.1.8`
  - 运行完成并完成卫生检查后，`build/native/bench/perf_gcd_v4*` 二进制已移入回收站（`~/.local/share/Trash/files/`），工作树与 `build/native/bench/` 均无残留驱动文件。
- **测试平台与协议**：`dev-nucboxevox2`（AMD Ryzen AI Max+ 395, Zen 5 16C/32T），`perfrun-v3` 固定 4.55 GHz，`seed: 20261017`，`repeats: 3`，`oracle: residue`，`layouts: 8`，`point_procs: 3`，`octave_steps: 16`。全部 6 份规格运行前经 `quiet.py` 等待核静默；其中 `gcd-v4-1125opt-mt` 首次尝试未通过卫生检查（已标 `+invalid`），第二次重试全部通过，其余 5 份规格均一次通过卫生检查（9 条有效曲线零漏点、零拒绝）。

## 1. 代码审计修复与验证结果（提交 `c7e8efe9`）

### 修复的 6 项正确性 / 边界 / 契约问题
1. **`apply_two_win_bytes` 与 `apply_two_win` 缓冲/栈估算一致化**（[gcd_engine.inc:261](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_engine.inc#L261)、[:1400-1404](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_engine.inc#L1400-L1404)）：串行路径改用 `spectrum_dot_bytes(p, false)`（与 `consume = false` 对齐）；`A2` / `B2` 分配 `W + 2` 个 limb 并将两个保护 limb 置零，房间裕量检查调整为 `e.stack.room(128)`。
2. **`subdiv` 等长相等分支返回值修正**（[gcd_engine.inc:766-770](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_engine.inc#L766-L770)）：当 `s > 0 && an == bn && compare == 0` 时，执行 `hook.quotient(&one, 1, swapped)` 后正确返回 `an`（而非误返 `0` 丢弃已记录商与约简结果）。
3. **`with_stripe_leaf` 批次保护与尾部裁剪鲁棒性**（[gcd_engine.inc:970](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_engine.inc#L970)、[:983-1059](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_engine.inc#L983-L1059)）：移除 step-0 过严单 limb guard 过滤（改由 `head_matrix<33>` 判定），轮次 `r` 改为在 `[r, m_cur - 5]` 内搜索有效保护 limb，并在 `stitch_signed_carry` 后以 `nc = n_before` 起重新归一化前导零；同时将 `maybe_drop` 保护条件收敛为 `nc <= sc + 1`，杜绝 `size_t` 下溢。
4. **`hgcd` 条纹叶回落保留历史成功标志**（[gcd_engine.inc:1177](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_engine.inc#L1177)）：当 `hgcd` 上半层（`n > leaf`）已原地约简并将 `n` 降入 `[gcd_leaf_stripe_min, leaf]` 且更新了 `M`（`success == true`）后落入条纹叶路径，若 `with_stripe_leaf<false>` 未再走出新步（返回 `false`），原先直接返回 `0` 会导致外层跳过 `adjust` 并保留过大的 stale `n`。现改为 `(with_stripe_leaf<false>(...) || success) ? n : 0`，与 `with_leaf_rank` 及串行尾循环语义一致。
5. **`column_update` 团队调度阈值对齐**（[gcd_ext.inc:424-425](file:///home/dev/bigint/libsbn_v4/src/plan/gcd_ext.inc#L424-L425)）：收紧为 `min({v.xn, v.yn, mn}) >= 24 && max(vn, mn) <= 768`，与 `u52_batch_bytes` 报价契约严格一致。
6. **基准驱动小输入无帧阈值对齐**（[gcd.cpp:139](file:///home/dev/bigint/libsbn_v4/bench/ops/gcd.cpp#L139)）：将 `<= gcd_small_max` 更新为 `< gcd_hgcd_min`（`384`），与 `gcd_one` 和 `jacobi_one` 入口一致。

### 回归测试与静态 / 四变体 / 扩展门检查（全部 0 失败）
- 回归覆盖补充：[gcd_gate.cpp](file:///home/dev/bigint/libsbn_v4/tests/gate/gcd_gate.cpp)、[gcdext_gate.cpp](file:///home/dev/bigint/libsbn_v4/tests/gate/gcdext_gate.cpp)、[jacobi_gate.cpp](file:///home/dev/bigint/libsbn_v4/tests/gate/jacobi_gate.cpp)（覆盖 `subdiv b == 2a`、条纹叶交替/全一进位链 `n = 400..1280`、`W4 4000..8192` 及精确报价、`n/2` 尺度公因子触发 `hgcd -> with_stripe_leaf<false>` 回落等用例）。
- 静态检查：`tools/abort_points.py --check`、`tools/check_layout.py --strict`（0 违规）、`tools/implementations.py --check`（OK）。
- 四变体核心门测试（0 失败，TSan 0 数据竞争）：
  - `native`：`gcd_leaf_gate`（391,956）、`gcd_gate`（3,393）、`gcdext_gate`（11,539）、`jacobi_gate`（4,373）、`ntt48_gate`（3,759）、`ladder_gate`（2,337）、`dot_gate`（10,180）、`spectrum_gate`（30,418）、`ntt48_crt_gate`（364）、`ntt48_spectrum_gate`（1,088）
  - `checked`：`gcd_leaf_gate`（391,956）、`gcd_gate`（3,393）、`gcdext_gate`（11,539）、`jacobi_gate`（4,373）、`ntt48_gate`（3,759）、`ladder_gate`（2,337）
  - `asan`：`gcd_leaf_gate`（391,956）、`gcd_gate`（3,314）、`gcdext_gate`（10,773）、`jacobi_gate`（4,353）、`ntt48_gate`（2,872）、`ladder_gate`（1,675）
  - `tsan`：`gcd_leaf_gate`（211,500）、`gcd_gate`（2,754）、`gcdext_gate`（10,420）、`jacobi_gate`（4,353）、`ntt48_gate`（3,202）、`ladder_gate`（1,671）
- 扩展测试（`native`，0 失败）：`coverage_gcd`（321 checks, 20.79 s）、`stack_extended`（811 checks, 46.02 s）、`worker_stack_extended`（306 checks across 50 entries, 11.24 s；注：因构建亲和力固定 4 核 `2-5`，`width 8/16` 按测试逻辑跳过）。

---

## 2. `bh` 基准对比（`v4-1125opt` vs `v4-1101p` / `v3 main-1008` / `GMP 6.3.0-zen3`）

### 2.1 W8 / W16 团队并行性能比（`4096 .. 1048576` limb，几何均比 `ratio < 1` 表示更快）

| 运算 | 对比基准 | 模式 | 4K..8K | 8K..16K | 16K..32K | 32K..64K | 64K..131K | 131K..262K | 262K..524K | 524K..1M | 1M |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gcd` | ÷ `v4-1101p` | `fresh-w8` | **0.754** | **0.747** | **0.745** | **0.745** | **0.739** | **0.737** | **0.744** | **0.755** | **0.755** |
| `gcd` | ÷ `v4-1101p` | `fresh-w16` | **0.753** | **0.747** | **0.745** | **0.746** | **0.740** | **0.739** | **0.745** | **0.756** | **0.758** |
| `exgcd` | ÷ `v4-1101p` | `fresh-w8` | **0.702** | **0.712** | **0.722** | **0.733** | **0.730** | **0.738** | **0.749** | **0.763** | **0.766** |
| `exgcd` | ÷ `v4-1101p` | `fresh-w16` | **0.699** | **0.708** | **0.718** | **0.729** | **0.726** | **0.735** | **0.753** | **0.769** | **0.719** |
| `jacobi` | ÷ `v4-1101p` | `fresh-w8` | **0.763** | **0.756** | **0.752** | **0.753** | **0.747** | **0.744** | **0.749** | **0.759** | **0.759** |
| `jacobi` | ÷ `v4-1101p` | `fresh-w16` | **0.761** | **0.754** | **0.750** | **0.751** | **0.745** | **0.745** | **0.750** | **0.760** | **0.757** |
| `gcd` | ÷ `v3 main-1008` | `fresh-w8` | **0.519** | **0.501** | **0.494** | **0.489** | **0.472** | **0.467** | **0.471** | **0.479** | **0.482** |
| `exgcd` | ÷ `v3 main-1008` | `fresh-w8` | **0.474** | **0.474** | **0.475** | **0.472** | **0.463** | **0.470** | **0.480** | **0.491** | **0.496** |
| `jacobi` | ÷ `v3 main-1008` | `fresh-w8` | **0.525** | **0.507** | **0.500** | **0.494** | **0.479** | **0.473** | **0.477** | **0.484** | **0.486** |

> W16 对 `v3 main-1008` 同样保持 **0.459–0.533**（约 **1.9×–2.2× 加速**）。

### 2.2 W1 单核性能比（`fresh`，代表性分段几何均比）

| 运算 | 对比基准 | 1 | 2..31 | 32..63 | 64..127 | 128..255 | 256..1K | 1K..4K | 4K..32K | 32K..262K | 262K..1M |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gcd` | ÷ `v4-1101p` | 0.991 | 1.321..1.352\* | 1.215 | **0.801** | **0.831** | **0.880..0.886** | **0.886..0.900** | **0.901..0.916** | **0.919..0.925** | **0.931..0.935** |
| `exgcd` | ÷ `v4-1101p` | 0.990 | 1.255..1.283\* | 1.121 | **0.797** | **0.820** | **0.858..0.862** | **0.865..0.871** | **0.878..0.894** | **0.899..0.914** | — |
| `jacobi` | ÷ `v4-1101p` | 0.998 | 1.133..1.346\* | 1.220 | **0.816** | **0.851** | **0.896..0.902** | **0.896..0.908** | **0.912..0.924** | **0.928..0.939** | — |
| `gcd` | ÷ `v3 main-1008` | 1.048 | 1.336..1.341\* | 1.209 | **0.810** | **0.835** | **0.882..0.887** | **0.684..0.772** | **0.607..0.646** | **0.666..0.689** | **0.700..0.710** |
| `exgcd` | ÷ `v3 main-1008` | 0.555 | 1.163..1.251\* | 1.029 | **0.736** | **0.752** | **0.722..0.758** | **0.635..0.670** | **0.623..0.669** | **0.684..0.725** | — |
| `jacobi` | ÷ `v3 main-1008` | 0.905 | 1.100..1.336\* | 1.229 | **0.848** | **0.864** | **0.893..0.903** | **0.698..0.787** | **0.642..0.662** | **0.682..0.705** | — |
| `gcd` | ÷ `gmp 6.3.0-zen3` | 1.233 | 1.031..1.470\* | **0.673** | **0.547** | **0.554** | **0.480..0.525** | **0.327..0.399** | **0.204..0.268** | — | — |
| `exgcd` | ÷ `gmp 6.3.0-zen3` | 0.825 | 1.017..1.324\* | **0.706** | **0.554** | **0.464** | **0.346..0.423** | **0.221..0.276** | **0.133..0.177** | — | — |
| `jacobi` | ÷ `gmp 6.3.0-zen3` | 1.790 | 1.045..1.335\* | **0.746** | **0.600** | **0.603** | **0.504..0.559** | **0.336..0.413** | **0.205..0.274** | — | — |

> **\*关于 W1 `n = 2..52` limb 的现象说明**：`bh` 在每个小尺寸点上仅使用 `inputs = 16` 组输入在循环内反复执行，总动态分支实例数（`16 × ~10 × ~48 ≈ 7,680`）可装入 Zen 5 的 TAGE 分支预测器历史表。`v4-1101p` / `v3` 中的 `if (ah <= bh)` 分支在该微基准循环中被 TAGE 完全背诵，而 `gcd-opt`（提交 `46dccaa3`；见 [src/core/gcd/head.hpp](file:///home/dev/bigint/libsbn_v4/src/core/gcd/head.hpp)）为消除真实大输入下 ~41.5%/58.5% 不可预测分支误预测改为直接商 `div2`；在超出 TAGE 容量的尺寸（`n = 52 → 54 → 56 → 59` limb 时比率从 `1.212` 骤降至 `0.917`，`64..159` limb 段低至 `0.762..0.884`）及 4,096 组不重复小输入（见 [`bench/runs/2026-11-25_gcd_opt2/README.md`](file:///home/dev/bigint/libsbn_v4/bench/runs/2026-11-25_gcd_opt2/README.md)）中，`gcd-opt` 稳定快 ~20–25%。

### 2.3 代表点实测延时与内存报价（`v4-1125opt`，单位 ms / B/limb）

| 规模 (`n`) | `gcd` W1 (ms) | `gcd` W8 (ms) | `gcd` W16 (ms) | `gcd` 报价 (W1 / W8 / W16 B/limb) | `exgcd` W1 / W8 / W16 (ms) | `jacobi` W1 / W8 / W16 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| `1,024` | 0.389 | — | — | 109.0 / — / — | 0.430 / — / — | 0.399 / — / — |
| `4,096` | 1.998 | 1.429 | 1.431 | 103.4 / 207.9 / 207.9 | 2.117 / 1.386 / 1.388 | 2.031 / 1.461 / 1.462 |
| `16,384` | 9.368 | 5.733 | 5.732 | 99.8 / 141.0 / 141.0 | 10.213 / 5.859 / 5.848 | 9.505 / 5.843 / 5.837 |
| `65,536` | 45.042 | 24.275 | 24.256 | 116.3 / 164.5 / 164.5 | 48.586 / 24.200 / 24.250 | 45.691 / 24.699 / 24.733 |
| `262,144` | 213.690 | 98.175 | 98.310 | 106.6 / 127.5 / 127.5 | 242.180 / 104.060 / 104.780 | 215.720 / 99.888 / 99.647 |
| `1,048,576` | 1074.700 | 444.140 | 445.510 | 90.1 / 118.1 / 135.1 | — / 480.780 / 482.500 | — / 450.030 / 450.620 |

> `1,048,576` limb 下：`gcd` W8 相对 W1 实现 **2.42×** 并行加速，`exgcd` 在 W8 上凭借 Bailey NTT48 `MAC2` 使内存报价较 `v4-1101p` 在 `1M` 段降低 **14.8%**（`182.0 B/limb`，比例 `0.852`）。

---

## 3. `bh` 对比页面链接

- **GCD W1（`v4-1125opt` / `v3 main-1008` / `GMP 6.3.0-zen3` vs `v4-1101p`）**：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22gcd%3Alibsbn%3Av4-1101p%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22gcd%3Alibsbn%3Av4-1125opt%22%7D%2C%7B%22k%22%3A%22gcd%3Alibsbn%3Amain-1008%22%7D%2C%7B%22k%22%3A%22gcd%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22merged%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D
- **GCD W8 / W16（`v4-1125opt` / `v3 main-1008` vs `v4-1101p`）**：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22gcd%3Alibsbn%3Av4-1101p%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22gcd%3Alibsbn%3Av4-1125opt%22%7D%2C%7B%22k%22%3A%22gcd%3Alibsbn%3Amain-1008%22%7D%5D%2C%22data%22%3A%22merged%22%2C%22modes%22%3A%5B%22fresh-w8%22%2C%22fresh-w16%22%5D%2C%22rel%22%3Atrue%7D
- **EXGCD W1（`v4-1125opt` / `v3 main-1008` / `GMP 6.3.0-zen3` vs `v4-1101p`）**：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22exgcd%3Alibsbn%3Av4-1101p%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22exgcd%3Alibsbn%3Av4-1125opt%22%7D%2C%7B%22k%22%3A%22exgcd%3Alibsbn%3Amain-1008%22%7D%2C%7B%22k%22%3A%22exgcd%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22merged%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D
- **EXGCD W8 / W16（`v4-1125opt` / `v3 main-1008` vs `v4-1101p`）**：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22exgcd%3Alibsbn%3Av4-1101p%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22exgcd%3Alibsbn%3Av4-1125opt%22%7D%2C%7B%22k%22%3A%22exgcd%3Alibsbn%3Amain-1008%22%7D%5D%2C%22data%22%3A%22merged%22%2C%22modes%22%3A%5B%22fresh-w8%22%2C%22fresh-w16%22%5D%2C%22rel%22%3Atrue%7D
- **Jacobi W1（`v4-1125opt` / `v3 main-1008` / `GMP 6.3.0-zen3` vs `v4-1101p`）**：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22jacobi%3Alibsbn%3Av4-1101p%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22jacobi%3Alibsbn%3Av4-1125opt%22%7D%2C%7B%22k%22%3A%22jacobi%3Alibsbn%3Amain-1008%22%7D%2C%7B%22k%22%3A%22jacobi%3Agmp%2Fmpz%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22merged%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D
- **Jacobi W8 / W16（`v4-1125opt` / `v3 main-1008` vs `v4-1101p`）**：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22jacobi%3Alibsbn%3Av4-1101p%22%2C%22base%22%3Atrue%7D%2C%7B%22k%22%3A%22jacobi%3Alibsbn%3Av4-1125opt%22%7D%2C%7B%22k%22%3A%22jacobi%3Alibsbn%3Amain-1008%22%7D%5D%2C%22data%22%3A%22merged%22%2C%22modes%22%3A%5B%22fresh-w8%22%2C%22fresh-w16%22%5D%2C%22rel%22%3Atrue%7D
