# 库的 A/B：跨随机代码布局比较（`ab.py`）

**为什么。** 同一份代码换一种布局，单个路由类就能快慢 2–5%：一条 PQ16 路由的热代码有约 50 KB，比 op cache 大。用户把库链进自己的程序后，布局是任意的。所以比较两个版本，要比的是跨布局的平均值，而不是某一次链接抽到的那个布局。详见 `bench/runs/2026-10-21_layout`。

**怎么做：**
- 库按 `-ffunction-sections` 编译（`config/toolchain.json`），生成的代码和原来相同。
- 每一轮取一个随机种子，按"种子 + 函数名"的哈希给库和驱动里的所有函数排序，交给 lld 的 `--symbol-ordering-file`。两个版本都用这份顺序各链一个驱动（约 0.06 秒），跑完即删。
- 两边共有的函数相对顺序一致，只有改动本身挪动的代码不同（公共随机数）。所以每一轮的比值里，两边共同的布局噪声互相抵消；轮与轮之间仍然在对不同布局取平均。
- 各轮交替先后顺序（A B，B A，……），在两把基准锁内运行，CPU 3。

**用法：**

    python3 -B bench/ab/ab.py arm base --rev <提交>      # 或不带 --rev：当前工作树
    python3 -B bench/ab/ab.py arm new
    python3 -B bench/ab/ab.py run base new               # 全集 322 点，5 轮，约 80 秒
    python3 -B bench/ab/ab.py run base new --set strat   # 分层 142 点，约 36 秒，用于快速检查
    python3 -B bench/ab/ab.py report build/ab/runs/<目录> [--quiet] [--points]   # --points：逐点的 B/A 和两臂路由
    python3 -B bench/ab/ab.py run base new --set <点集.tsv> --points             # 自定点集（格式同 req_all.tsv）
    python3 -B bench/ab/ab.py pinned -- <命令> ...         # 一个探针命令，按 run 的条件：两把锁、锁频、冷却后开始，CPU 3
    python3 -B bench/ab/ab.py strat <arm>                # 调优表变了以后重新生成两个点集

arm 和每次运行的原始输出都放在 `build/ab/`，不入库。驱动二进制不保留。

## 显式 CPU 组（多核工具）

旧的 `--cpu 3` 和默认单核输出保持原样；新模式使用 `--cpus`，列表顺序也是驱动的worker顺序。

```sh
python3 -B bench/ab/ab.py pinned --cpus 12-15 --plan
python3 -B bench/ab/ab.py run base new --cpus 12,13 --driver-cpus-env --set mt.tsv --plan
```

`--plan`只读sysfs／配置／请求，不拿锁、锁频、链接或启动命令，也不创建结果目录。
它核对online、package/die/core、SMT兄弟和L3共享域；同核的两个SMT线程会被拒绝。
L3域作为CCD参考，原样记录die，跨L3允许但明确标识。`ready`只是静态条件通过，
运行前仍须检查锁、温度、遥测和CPU活动。

M0组模式还要求host配置`awake_latency_us: 100`和`awake_settle_s: 1.5`。
在Pin写入前核对它的目标恰为sysfs已验证的完整L3域，写后和每进程前后读回全部CPU的QoS；
退出读回QoS恢复为0及配置的free频率。记录Pin耗时和settle请求，不把1.5秒会话准备算入ns/调用。

后续执行时，去掉`--plan`。多核驱动／探针必须已支持bh的`driver_cpus_env`协议，
用`--driver-cpus-env`声明；环境传递`SBN_PERF_CPU`（首CPU）、`SBN_PERF_CPUS`（有序列表），
以及`BH_CPUS/BH_THREADS`。请求的workers必须与CPU数一致，工具不改case ID或自动扩展W1请求。
现有`req_all.tsv`仍是W1，原串行驱动也不会因此自动成为team实现。

组模式用bh `freqpin.Pin`锁定所有所选核及SMT兄弟，housekeeping排除这些CPU。
每个进程按默认50℃冷却；检查失败即停止。2026-10-22用户更新SMT门禁为bh口径：
仅在完整子进程窗口内，任一兄弟CPU的busy比例大于10%时作废；不平均兄弟，也不按100ms子窗作废。
比例按bh保留一位小数，累计不足5 ticks记为`null`并标记`smt_under_5_ticks`，不能当作安静证明。
每核原始busy/total ticks仍保留；`zero_busy_ticks`和`smt_nonzero_busy_ticks`只描述观测质量。
为准确复用bh的百分比计算，另存`bh_busy_ticks/bh_total_ticks`（bh将guest字段也计入总和）；
原始质量ticks保持user到steal的主计数，不重复计guest。通常guest为0时两种总数相同。
W>1在启动前采所选计时CPU的200ms，任一CPU busy>50%只加flag，未另设SMT预检拒绝。
短窗只保留证据，进程退出由pidfd唤醒后冻结统计终点；不可用时记录保守poll fallback。
缺计数／计数回退、遥测故障、拓扑／频率条件变化仍保存无效回执并终止。
这不是OS独占预留；tick统计分辨率内的干扰无法被证明不存在。此前M0及6b pilot的零busy门禁记录保持原样。
housekeeping优先放在所选L3域之外；同时记录所有在线L3邻核的busy/total ticks，不隐藏housekeeping。
默认邻核忙会标记`l3_neighbours_busy`，不冒充安静缓存条件；`--strict-l3-idle`可要求所有邻核零busy。

进程通过`taskset`绑定完整CPU组；报告只比较墙钟`ns_per_call`，`perf`聚合cycles只作诊断。
原始Tctl、package PPT和每CPU频率写入`.tele`，条件／空闲检查／清理结果写入`.process.json`。
Tctl/PPT是共享封装传感器，不伪装成每核温度／功耗。`run.json`明确记录`wall_ns`；
报告拒绝失败、缺轮次、漏例、拒绝准入及未验证样本，不会只取幸存样本交集。
每份`busy_frequency`来自子进程及继承线程的perf cycles/task-clock，排除harness首尾空闲时间；
它包含已调度的运行时等待，不代表每核或纯算术时钟，也不参与墙钟归一化。原始perf文件保留。
请求回执还核对每个sample的controller CPU等于有序列表的首CPU。

组模式默认会话总预算120秒（`--max-seconds`可缩短），其中所有子进程的计时预算合计最多5秒
（`--max-timing-seconds`可缩短），setup/settle和冷却另计。超时结束整个子进程组，确认组消失；
失败时由外层再次尝试清理并保存失败证据，然后恢复频率／QoS／亲和性、释放锁。
将请求和布局轮分成小批，批间放锁。`pinned --cpus ... --out DIR -- CMD`也保存遥测与回执，
stdout/stderr保持透传；旧单CPU `pinned`不增加这些文件。显式`--cpus 12`可作同协议的W1墙钟基线。
说明与不计时自测见 [HARNESS-MT.md](../runs/2026-10-21_pq16redesign/codex/HARNESS-MT.md)。

仅验收工具时可显式使用已有W1驱动，不宣称MT：

```sh
python3 -B bench/ab/ab.py pinned --cpus 13,12 --serial-driver --repeat 2 \
  --requests smoke.tsv --out build/ab/smoke -- DRIVER --run smoke.tsv 4
```

`--serial-driver`只启动首CPU上的一个worker，记录CPU组容量和实际worker的区别。
`--requests`检查workers、复制不可变请求快照，并严格核对query/result/check/sample/end全覆盖；
输出写到结果目录，验证成功或失败均持久化。`--repeat`在同一5秒总预算内重复，不延长预算。
正式`run --cpus`仍严格要求请求workers等于CPU数，不接受这个诊断例外。
M0实机记录见 [M0](../runs/2026-10-22_mt/codex/M0/README.md)。

M1的同进程多实现配对需显式加`pinned --multi-impl --requests ...`，否则仍拒绝同case的多实现请求。
需要在同一锁频会话中比较连续与稀疏调用时，可用`--process-plan plan.json`：

```json
{
  "schema": 1,
  "processes": [
    {
      "name": "continuous",
      "command": ["/绝对路径/perf_mul_v4", "--run", "continuous.tsv", "4.5"],
      "requests": "continuous.tsv",
      "multi_impl": true,
      "env": {"SBN_PERF_IDLE_MODE": "continuous"}
    },
    {
      "name": "park",
      "command": ["/绝对路径/perf_mul_v4", "--run", "park.tsv", "4.5"],
      "requests": "park.tsv",
      "multi_impl": true,
      "env": {"SBN_PERF_IDLE_MODE": "park"}
    }
  ]
}
```

例如`pinned --cpus 12,13 --driver-cpus-env --process-plan plan.json --out DIR`。
请求的相对路径以JSON所在目录为基准；命令是argv数组，不经过shell。
每个进程有独立不可变请求快照、输出、遥测和回执，启动前各自冷却；全部子进程共用5秒预算。
`env`只允许上述空闲策略，不能覆盖CPU协议；此模式不与命令行命令、`--requests`、`--repeat`或`--serial-driver`混用。
完整会话通过才可将两种条件作为一对使用，不从失败会话取其中一个进程补齐比较。

进程终点优先由pidfd唤醒监测器并立即冻结SMT/L3计数，避免将退出后的轮询等待计入检测窗口。
不支持pidfd时保留保守轮询并记录原因；运行中的零busy要求和失败清理条件不变。
驱动的fresh-call、实际宽度和park协议定义见[M1驱动说明](../runs/2026-10-22_mt/codex/M1/DRIVER.md)。

**能分辨多大的差别**（5 轮，A/A 实测）：
- 整个点集：配对时标准误约 ±0.4%，不配对时 ±0.7–1.5%。
- 单个路由类：即使两边二进制完全相同，每个进程的数据位置（物理页、ASLR）仍会让它快慢 2–3%。所以 5 轮只能分辨约 3% 的差别。

**判定规则：**
- 只有当中位数偏离 ≥ 3%、并且 5 轮的 t 检验显著（|t| ≥ 2.78）时，一个路由类才会被标成 FASTER 或 SLOWER。
- 被标出的只是候选。配对 A/A 里也出现过一次误报，所以要在第二次运行中同向复现才算数。
- 其余结论看整体和各段的"中位数 ± 标准误"。
- 比上述精度更小的差别，用户的链接本来就会随机带来，不再追查。

## bh 记录也按布局平均（2026-10-21）

- `tools/build.py bench` 对 `config/bench.json` 里写了 `"layouts": N` 的驱动（目前是 `perf_mul_v4`，N = 8），在普通驱动之外再链出 `<驱动>.L1` … `.LN`：
  - 第 k 个变体用种子 k 排序函数（`tools/layout.py`，和 `ab.py` 用同一套排法）；
  - 各自带身份文件，记录 `layout_seed`、`library_sha256` 和 `stripped_sha256`；
  - 同样的代码总是得到同样的 N 个二进制。
- bh perfrun 的规格加 `"layouts": 8` 后：
  - 第 i 个计时进程用第 (i−1) mod 8 + 1 个变体，查询进程仍用普通驱动；
  - `bh ls` 的 layout / seed 列显示每个进程用了哪个变体；
  - run 环境里的 `driver.layouts` 列出全部变体。变体的二进制如果在写身份文件后被改过，或者链接的库和普通驱动不同，运行会直接拒绝。
- 两个版本的第 k 个进程用同一个种子。如果网格和分块相同，跨版本比较时，两边共同的那部分布局也会抵消。
- 新的 `mul-v4-service-*` 规格都要加 `"layouts": 8`。已经记录的 v4-1021b / v4-1021c 是单一布局。
