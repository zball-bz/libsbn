# 整数除法：fdiv_residue（2026-10-29）

主人 2026-10-29："你想想有没有什么对于qn/dn的关系比较一致的算法（或者合理的分派手段），然后进行实现。我仍然认为
fdiv_residue应该成为一个接口用来统一处理div的问题。"

分支 `intdiv`（libsbn_v4-div：blocked-more cb93a23e 加上合并进来的 fp-short，用它的 core::div_short）。设计和结果见
`docs/design/div.md`。

| 提交 | 内容 | bh 版本 |
|---|---|---|
| 2dd502c1 | fdiv_residue：块（学校法 / 多块 / 一块），保护 limb，余数用低积或 PQ16 环；按实测分派；div_gate | v4-1029a |
| be7fb81f | 块的估计：S 级内核的高积（s + 3 ≤ 200）；PQ16 路由上存 Y 的谱 | v4-1029b |
| 0ac63600 | 余数用 NTT48 Flat 环（没有 PQ16 环装得下时，估计至少 nb/2）；折叠的 PQ16 路由也存 Y 的谱 | v4-1029c |
| 53ff1495 | NTT48 环按素数个数取最便宜的（原来某些长度上环翻倍） | v4-1029d |

## 探测（`probe.cpp`，固定频率 4.55 GHz，`pinrun.py`）

网格 school / blocks / ring / small / tiny / mid（强制方法、块长、余数）、fresh（默认分派）、pts（指定的点）。
10-29 晚（三个入口 div / divrem / divexact，去掉 divrem_near；div、divexact 的分派）：want（强制方法，三种 want）→ `want.tsv`；
ab（新旧分派同一次运行逐点比）→ `ab.tsv`。列：grid nb qn …（见 probe.cpp 各网格的 printf）。
10-29 晚（divexact 两头各算一半）：hensel（Hensel 除法按学校法上限）→ `hensel2.tsv`；halves（切分比例）→ `halves2.tsv`；
hshort（短除数长商：hensel 对学校法、多块、一块）→ `hshort.tsv`；abx（divexact 新旧分派同一次运行逐点比，输入是真的
整倍数）→ `abx2.tsv`；hq（查询和执行分开计时）只在对话里用过。
10-29 晚（IFMA 的 Hensel 内核）：hu52（标量对 IFMA，各带 a 的拷贝）→ `hu52c.tsv`；abx 重跑 → `abx4.tsv`。内核变体的
独立微基准（两位一步、寄存器窗口的标量版）在对话的草稿目录里，没有留下。
结论和数字在 docs/design/div.md §5。`probe.cpp` 链接 build/native/libsbn4.a；二进制不保留。

## bh

- v4-1029a..d：`divrem-v4-1029{a,b,c,d}.json`（比值 17/16、6/5、5/4、3/2、2、3、4、9、17；主比值 2 到 623487，其余到 4096）。
- v3 main-1008 在固定频率下重测：`divrem-v3-pinned.json`（v3 夜间的规格去掉 "base" 和 70/58 的温度门槛）。
- 平滑：`curve_*.json`、`metrics_*.json`（`performance_metrics.py`）。

- div、divexact（bh 分支 div-ops 的 runner，/home/dev/bigint/bh-divops）：`div-v4-1029{e,g,h}.json`、`divexact-v4-1029{e,f}.json`；
  qschool / qapi（div 的学校法门槛，`qschool.tsv`、`qapi.tsv`）；曲线和平滑 `curve_div*`、`curve_divexact*`、`metrics_*`。

运行（给代理和复核用）：v4-1029a c60b2d0e（p60–p62 的 L3 邻居 CPU 5 忙，每点 3 个进程取中位），v4-1029b 371f59cc
（p48–p50 邻居 CPU 2 忙），v4-1029c d0029aca，v4-1029d 33f5283c（hygiene ok），v3 main-1008 固定频率 2ff95daf。
div、divexact：div v4-1029e b4980372（hygiene ok）、g 85a16205（p10–p13 邻居和服务器 CPU 忙）、h e4cecd6a（p36–p39 兄弟
线程 100 %，已标 invalid）、h eccabdd5（p29 服务器 CPU 6 忙 78 %）；divexact v4-1029e e991d483、f db33b982（p21–p22、p34
L3 邻居忙）。
y-cruncher 固定频率（bh 分支 div-ops 的 runner）：approx_div-yc-pinned 8846eddc（每点 1 个进程，被下一次同条件的 b4a7dbf4 取代）、
b4a7dbf4（每点 3 个进程）；divrem-yc-pinned 2d180d93。驱动是夜间的 yc_divrem（$N/build/int/drivers/yc_divrem）。
