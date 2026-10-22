# y-cruncher 多核进 bh（2026-10-22）

主人：y-cruncher 的 FFT 支持多线程吗 → 做吧。

## 1. 做法

- **y-cruncher 一侧**：乘法器的规划函数带宽度参数（`make(object, plan, workers, words)`），每次乘法的上下文 `ctx[0]` 就是线程宽度。宽度 >1 时，y-cruncher 以 `-TD:w -PF:pushpool` 启动，也就是 w 路任务分解，用它自己的推送线程池。
- **启动器 `launcher.py`**：2026-10-17 yc_divrem 驱动的启动器，允许的宽度从 {1,16} 扩到 {1,2,4,8,16}。`launch.gdb` 原样复制。
- **适配层 `yc_mul.cpp`**（由 `../2026-10-21_yc_mul` 的版本改来）：
  - 改链 v4 的 harness（`bench/perf`），不再用 experiments 里冻结的 v3 harness（那个只认 GMP oracle，也没有 `SBN_PERF_CPUS`）；
  - `adapter_affinity()`：W1 绑 caller 核；W>1 把 y-cruncher 的所有线程按掩码绑到 bh 给的核组上，之后新建的线程继承这个掩码；
  - `adapter_threads()` 返回 true，harness 只校验核列表，不建我们的 team；
  - 输出校验和 `bench/ops/mul.cpp` 一样，用模 2^64−59、−83、−95 的余数，不用 GMP；
  - 宽度必须等于 y-cruncher 的 `-TD`。
- **v4 harness 的三个钩子**（对 `perf_mul_v4` 没有影响）：
  - `adapter_affinity()`：weak，默认空，在 caller 绑好之后调用；
  - `adapter_threads()`：weak，默认 false；
  - `PERF_NO_MAIN`：编成 `.so` 时不带 `main`。
- **构建**：`build.py` 把 helper、v4 harness、team runtime（harness 引用了它，但不会用到）、allocation watch 编成 PIC，链接成 `.so`，不链 GMP。输出在 `build/yc_mul_mt/`，计时后移走。
- **spec**：`bench/specs/mt-1022/mul-yc-mt-1022.json`，fresh-w8/w4/w2，1024–71468 limbs（和 v4-1022a 的多核范围相同），`driver_cpus_env`，oracle `residue`，锁频时不等冷却。W1 已有记录（cpu3-1022，CPU 3），按规矩不重测同一实现。

## 2. 试跑（本地，不上传）

- 同一个 helper 测的 W1，和 bh 里已有的 y-cruncher W1 记录一致：2048 limbs 20.2 对 20.05 µs，4096 limbs 45.3 对 47.0 µs。CPU 3 和 CPU 12 也一致。
- 我第一次解析试跑结果时，把乘法和平方的记录混在了一起，以为“小尺寸多核快 1.45 倍”。其实那是平方的时间，已更正，以正式数据为准。

## 3. 正式运行（`run-yc-mt.txt`；三个运行的 hygiene 全部合格，共约 12 s）

**y-cruncher 多核相对它自己 W1 的耗时比**（< 1 表示更快）：

| limbs | 1024– | 2048– | 4096– | 8192– | 16384– | 32768– | 65536–71468 |
|---|---|---|---|---|---|---|---|
| mul W2 | 1.00 | 0.99 | 1.00 | 1.02 | 0.81 | 0.57 | 0.43 |
| mul W4 | 0.99 | 0.99 | 0.98 | 1.01 | 0.83 | 0.44 | 0.27 |
| mul W8 | 0.99 | 0.98 | 1.00 | 1.00 | 0.81 | 0.43 | 0.26 |
| sqr W8 | 0.99 | 0.99 | 0.99 | 1.02 | 0.86 | 0.46 | 0.30 |

- 16384 limbs 以下多核完全没有收益（这种每次调用都是一次完整乘积的用法下，y-cruncher 不拆任务）；
- 16384–32767 只有 1.2x，而且和宽度无关；
- 32768 以上才随宽度扩展，65536 起 W8 约 3.9x。

**同宽度下 v4-1022a ÷ y-cruncher**（< 1 表示我们更快）：

| | 1024– | 2048– | 4096– | 8192– | 16384– | 32768– | 65536–71468 |
|---|---|---|---|---|---|---|---|
| mul W1 | 0.89 | 0.95 | 0.85 | 0.65 | 0.70 | 0.71 | 0.64 |
| mul W2 | 0.86 | 0.84 | 0.68 | 0.47 | 0.56 | 0.77 | 1.06 |
| mul W4 | 0.73 | 0.58 | 0.42 | 0.29 | 0.36 | 0.59 | 1.25 |
| mul W8 | 0.60 | 0.45 | 0.28 | 0.17 | 0.25 | 0.45 | 1.16 |
| sqr W8 | 0.68 | 0.49 | 0.32 | 0.17 | 0.22 | 0.45 | 0.99 |

- 8192–32767 limbs：W8 下我们快 4–6 倍，因为 y-cruncher 在这一段不并行。
- 65536–71468：W2 以上 y-cruncher 反超（W4 1.25、W8 1.16）。原因是 v4-1022a 记录的是驱动侧组合，fold 里的 mullo 串行，W8 只有约 2.1x；y-cruncher 的 W8 在这一段约 3.9x。`mt-plan` 的 `plan::mul_team` 在 71468 处是 4.3x（诊断数，Codex M3 正式测过 4.33x），并进主线后这一段应该能反过来。
- W1 在 CPU 3、多核在 CCD1，两个库用的是同样的核组，所以同宽度的比较不受跨 CCD 影响。
