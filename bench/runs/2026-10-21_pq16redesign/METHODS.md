# 实现阶段的方法和规则（Claude 和 Codex 共用，2026-10-21）

主人（2026-10-21）：告诉 Codex 现在的计时方法和原则（bh、锁定频率、体积的计算方法），让它重新实现一个优化的版本；Claude 同时做 I/O 体积线和调度探针。

## 1. 工作区和分工

| | Codex | Claude |
|---|---|---|
| 工作树 | `/home/dev/bigint/libsbn_v4-codex` | `/home/dev/bigint/libsbn_v4` |
| 分支 | `pq16-codex`（从 `pq16-next` 的 b0419f1 分出） | `pq16-next` 及其分支 |
| 任务 | 按 `codex/DESIGN.md` 实现一个优化的 PQ16 版本，顺序和取舍自定 | `COMPARE.md` 的 I/O 体积线（4.1：冷尾部外移、字节起点解码）和调度探针（4.3：F/C/H） |

- 两边可能有重叠（I/O 体积线也在 Codex 方案里）。最后两边的结果一起比较、合并，由主人定。
- 只写自己的工作树；读对方的可以。
- 实验产物放在自己工作树的 `bench/runs/<日期>_<主题>/`，README 用中文。
- 不写 `experiments/`，不 push，不改 `AGENTS.md`。

## 2. 编译

**库、门禁、驱动：** 一律用 `python3 -B tools/build.py {lib|check|bench|ndjson}`。
- 它会自己按顺序拿两把全局锁：先 `/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock`，再 `/home/dev/bigint/libsbn_v3/build/benchmark.lock`。
- 不要再套 `flock`（会死锁）。
- 前面加 `taskset -c 2-5`。

**自己写的探针直接调 clang++ 时，也必须拿这两把锁，按同样顺序：**

    flock /home/dev/bigint/libsbn_v3-u52/build/benchmark.lock flock /home/dev/bigint/libsbn_v3/build/benchmark.lock taskset -c 2-5 clang++ ...

规则（AGENTS.md）：编译和计时绝不重叠。锁就是用来保证这一点的，任何绕过锁的编译都可能毁掉对方的计时。

**编译参数：** 与库相同。见 `config/toolchain.json` 的 `common_flags`、`cxx_flags`、`groups.native.flags`，以及 `config/sources.json` 里该文件的 `extra_flags`（`pq16.cpp` 是 `-O3 -Wno-unused-function -Wno-unneeded-internal-declaration`）。

探针的写法可以参考 `../2026-10-21_fuse/fuse.cpp`（`#include "core/pq16.cpp"`，链接 `build/native/libsbn4.a`）。

## 3. 门禁和正确性

- `python3 -B tools/build.py check`：11 个门禁，每个 ≤ 5 秒，全部通过才算有效版本。
- **运算图不变的改动**（只改地址、顺序、布局）：
  - 对同一个形状，和现在的库逐字节比较谱和最终乘积，要求完全相同；
  - 探针里的做法见 `fuse.cpp` 的 `check`。
- **改了舍入**（分解、根的形式、FMA 结合方式、编码路径）：必须重扫误差包络。
  - 工具：`bench/runs/2026-10-21_pq16tw/sweep.py`，两把锁内 2 个进程，约 10 分钟，会重新生成 `docs/proofs/pq16-envelope*` 和头文件。
  - 用 `envcmp.py` 比较准入形状的变化。准入只能来自包络。
  - 这一步占用两把锁约 10 分钟：开始前在 herdr 里告诉对方。

## 4. 计时

**原则**（AGENTS.md、主人历次的决定）：
- 只比较完整的 fresh 调用：包括规划、准备和清理。预先准备好的执行只能作诊断。
- 覆盖非 2 的幂的尺寸，按 1/16 倍频程取点；看平滑性（相邻点的台阶）。
- 时钟锁定（主人 2026-10-21："稳定频率对于记录的可对比性太重要了"）：
  - 计时 CPU 和它的兄弟线程锁在 4.55 GHz（amd-pstate passive，min = max；实际约 4.50 GHz）；
  - 风扇固定在 2 档；
  - 由 `bh/freqpin.py` 实现，配置在 `~/.config/bh/host.json` 的 `freq_pin`。
  - `ab.py` 和 bh 会自己上锁频、结束时恢复。不要手动改 `scaling_*_freq`，也不要用 sudo。
- 每个进程开始前 Tctl ≤ 50 C（`ab.py` 自动等待）。
- 代码布局噪声：同样的代码换一种链接布局，一个路由类会快慢 2–5%。所以版本对比一律用配对随机布局（`bench/ab/README.md`）。

**工具：**
- **A/B（两个版本）：** `python3 -B bench/ab/ab.py`（在自己的工作树里运行，arm 存在本树的 `build/ab/`）：
  - `arm NAME [--rev REV]`：建一个 arm，不带 `--rev` 就用当前工作树；
  - `run A B [--set all|strat|FILE] [--rounds 5] [--points]`：
    - 全集是 322 个点（128–131072 limb，乘法和平方）、5 轮，约 80 秒；
    - `strat` 是 142 个点，约 36 秒；
    - `FILE` 用自定的点集，格式同 `bench/ab/req_all.tsv`。
  - `report DIR [--points]`。
  - 它自己拿两把锁，CPU 3（兄弟线程 19）锁频，用 `perf stat` 按周期比较。
- **判定**（5 轮）：
  - 路由类的比值偏离 ≥ 3%、且 |t| ≥ 2.78，才标 FASTER / SLOWER；
  - 被标出的要在第二次运行中同向复现才算；
  - 整体和分段看"中位数 ± 标准误"（整体约 ±0.4%）。
- **探针（单个程序）：** `python3 -B bench/ab/ab.py pinned [--cpu 3] -- CMD ...`：两把锁、锁频、冷却后在 CPU 3 上运行。探针自己取中位数，并交替运行各变体。
- **计数器：**
  - `perf stat -e ...`，放在 `ab.py pinned` 里面运行；
  - 常用事件见 `../2026-10-21_ratio/README.md` §3（浮点调度器满、ROB 满、存储队列）和 `../2026-10-21_fuse/counters-pad.txt`（L1←L2/L3 填充、读等待）。
- **bh**（benchhub，http://dev-nucboxevox2:8711）：正式记录用 `bh perfrun`。
  - 锁频记录的 harness 是 perfrun-v3；规格在 `bench/specs/`，v4 的规格要写 `"layouts": 8`。
  - 实现阶段不要往 bh 上传：正式记录在主人接受以后由 Claude 做。
  - 读 bh 的数据可以（`bh cmp` / `bh ls` 等只读命令，要放在锁里，见 `.claude/skills/bh-bench`）。

**不要占着锁：**
- 每次计时调用控制在约 2 分钟以内；
- 长的序列拆成几次，中间放开锁，让对方的编译和计时能插进来。

**不保留二进制：** 探针和驱动的二进制用完就删（或移走），只在记录里留身份：源码提交、sha256、编译参数。

## 5. 代码体积

- **方法**（`bench/runs/2026-10-20_pq16size/measure.py`）：
  - 按库的编译参数重新编译 `src/core/pq16.cpp` 和 `src/core/pq16/root_bank.cpp`，去掉 `-g` 和 `-Werror`；
  - 用 `size -A` 量各节；
  - 报告：代码段（`.text*`）、内核只读数据（`.rodata*`，不含根表）、根表（`root_bank.cpp.o` 的 `.rodata*`），以及三者合计。
  - 链接时的对齐填充（约 68 KB）不计。
- **每个函数：** `llvm-nm --size-sort -S -C --defined-only <obj>`，按模板族汇总（`vx_forward<M,B,S>` 这类）。
- **当前基线**（b0419f1，`build/native/obj/src/core/pq16.cpp.o`，带 `-g` 编译的对象）：`.text` 687094 B；其中 `vx_forward` 32 个实例 429556 B，`multiply_variable` 8 个 52224 B，`pq16_conv_emit` 48673 B。
  - 用 `measure.py` 的方法重量一次作为正式基线（不带 `-g` 时代码段应当相同）。
- **热代码：** 一条路由的热代码约 50 KB，比 op cache 大。体积下降可能带来速度变化，要用配对随机布局测，不要只看单次链接。

## 6. 接受

- 门禁全过。
- 运算图不变时，逐位相同；否则重扫包络。
- 配对随机布局下，常用路由没有被复现的退化（≥ 3%）；有收益的段要复现。
- 报告：体积（按第 5 节的方法）、各段速度、退化的段、新增 scratch（要进帧的报价）。
- 最后由主人决定；接受以后由 Claude 做 bh 的正式记录（perfrun-v3，layouts 8）。
