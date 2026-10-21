# 多核 A/B 工具第一步（2026-10-21）

已扩展 `bench/ab/ab.py`，保留默认单核与 `--cpu` 的运行／报告行为。
新 CPU 组模式记录墙钟、拓扑和运行条件；本轮只验证工具，不实现PQ16 team。

## 用法

```sh
# 只读规划：不拿锁、不改频率/风扇、不链接、不启动命令、不创建结果目录
python3 -B bench/ab/ab.py pinned --cpus 12,13 --driver-cpus-env --plan
python3 -B bench/ab/ab.py pinned --cpus 12-15 --plan
python3 -B bench/ab/ab.py run base new --cpus 12,13 --driver-cpus-env --set mt.tsv --plan

# 自测：全部使用模拟进程、锁、锁频和传感器，不进行真实性能计时
taskset -c 0,1 python3 -B -m unittest discover -s bench/ab -p 'test_*.py'
```

真正执行时去掉 `--plan`，另用 `--out DIR` 指定回执目录；本轮未执行这一步。
`--cpu`与`--cpus`互斥；列表保留顺序，首CPU是controller。
`--driver-cpus-env`声明驱动／探针已实现bh的CPU列表协议；多CPU时必须提供。
环境包含 `SBN_PERF_CPU`、`SBN_PERF_CPUS`、`BH_CPUS`、`BH_THREADS`。
这个声明不让旧串行驱动自动获得team能力；请求workers也必须等于CPU数。
默认 `req_all.tsv` 是W1，不会被偷偷改写成W2或重用错误的case ID。

显式 `--cpus 12`可作为同协议的W1墙钟基线；旧 `--cpu 12`仍走原单核路径。
真正的组计时不要外套测试用的 `taskset -c 0,1`：启动者必须允许全部目标CPU，
工具随后自行把管理／遥测移到组外的housekeeping核。

## 条件与失败处理

- 读取sysfs的online、package/die/core、SMT兄弟及L3共享域，拒绝同核双线程冒充双核。
  跨L3允许但记录；L3域是CCD参考，不把die ID冒充通用CCD编号。
- 由bh `freqpin.Pin`设置整组及其SMT兄弟，按bh配置恢复频率和风扇。
  组模式不允许 `--no-pin`；每个进程按现有默认50℃规则冷却，超时仍热则拒绝启动。
- SMT兄弟在启动前0.2秒及整个子进程期间必须无观测busy tick；运行中检查、结束时总复核。
  发现负载、计数回退、不可读或无可观察ticks，记录无效并停止；不调整别人的进程亲和性。
  这是 `/proc/stat` 分辨率下的负载检查，不是OS独占预留，也不能证明tick以下的干扰不存在。
- 使用bh遥测，记录每个目标CPU的实际频率样本与频率限制、Tctl、PPT、风扇和可读功耗约束。
  Tctl/PPT是共享封装传感器，不能提供每核温度／功耗；缺失必要遥测不会静默通过。
- 默认整个组会话预算120秒（不含等待两锁，必要清理可能略超），`--max-seconds`可缩短。
  超时／中断会终止子进程组并恢复资源；可捕获信号、部分pin失败、残留wrapper子进程均有自测。
  SIGKILL等不可捕获终止不在恢复保证内。

编译／链接仍必须持两把锁，链接也固定CPU2–5；本轮没有调用编译或链接。

## 回执与比较

- `run.json`：CPU顺序、拓扑、clock配置、环境、请求数、轮次、完整／失败状态、`metric=wall_ns`。
- `clock.json`：锁频信息、实际计时CPU列表与墙钟标记。
- `*.tele`：时间戳、Tctl、PPT及每CPU频率原始样本。
- `*.process.json`：冷却、SMT空闲、拓扑／频率复核、退出／失效原因、频率恢复等清理记录。
- `*.out`、`*.perf`、`seeds.json`和arm身份沿用原目录组织。

多核报告只比较驱动的墙钟 `ns_per_call`；聚合perf cycles保留作诊断，
即使传 `--norm-max`也不会对CPU组做单核周期归一。
执行使用已复制并重新校验的TSV快照；每轮核对全部query及指定rep的结果、oracle检查、
已验证sample和最终done。退出0但拒绝准入、漏例、少一轮等均不能产生成功报告。
失败／不完整回执也不能靠只取样本交集生成“较快”的结果。

## 本轮验证

**89项不计时测试通过**：31项拓扑／空闲计数、16项会话恢复与失败、
17项请求／结果完整性、25项CLI／报告／集成。旧单核报告与原实现stdout逐字一致；
模拟perf两臂频率相差2倍时，组报告仍使用正确墙钟比值。

实机只运行了 `--plan`：`12,13`及`12-15`均识别为不同物理核、同L3，
后者兄弟为28–31、package0/die1；`12,28`按同核SMT被拒绝。
这些命令也运行在CPU0、1，所以计划另报“目标不在启动者亲和性内”的预期阻塞条件。
没有获取计时锁、实际锁频、启动驱动或进行正式计时；实机多核运行验证留待下一步。
