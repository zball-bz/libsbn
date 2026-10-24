# 规则重测 + Bailey 剖析（2026-10-24 晚）

主人："Please do both"（1. 用 v4-1024s 的 Flat 重测候选、重生成规则、量服务；2. 先剖析 Bailey，没有便宜的就停）。

## 1. 规则重测（36738e36，服务 v4-1024t）

- Flat np5..10 候选重测（`flat-w*.json`，W2/W4/W8/W16，16384–2097152，`campaign.log`；W8/W16 的 p1 exit 75 不计）：np8 Flat 是之前的 0.96–0.98（≤ 262144）。`flatmerge.py` 只换 Flat 项，Bailey、串行、交接不变 → `bench/rules/ntt48-team-candidates-2026-10-24i.json`。
- 新规则：W8 的 Flat 到 total 571740（之前 480774），597054–651091 也是 Flat；W16 是 W8 上的 Flat 到 325546，然后 Bailey W16（不再交替）；W4、W2 基本不变。
- bh v4-1024t ÷ v4-1024s：W8 0.986–1.026，W4 0.976–1.018：在跨运行噪声里。W16 那次运行 13 个进程里 10 个有 SMT 兄弟 > 10% 忙（桌面在用，W16 没有空核），512K 以上没变的地方也慢 8%：不作数。
- 同轮交替进程 A/B（`ab_rule.sh`，服务探针 svc.cpp，旧库 3fdd2efe / 新库 36738e36，4 轮，`ab_rule_w*.txt`），在规则变了的尺寸上：W8 mul 0.979、sqr 0.963（240387 sqr 0.84，273750 sqr 0.91，没变的 571K–623K 约 1.00）；W16 0.989 / 0.983，但单点 0.80–1.085（桌面负载）。保留。
- y-cruncher（W8）：慢于它的点 mul 15 个（155872–422180，最差 1.16）、sqr 17 个（155872–440872，最差 1.27）。

## 2. Bailey 剖析（停）

W8 Bailey np8 各相位（ms，`perf record` 下）：

| | rows | tile | fused | join |
|---|---|---|---|---|
| 262144 sqr | 0.15 | 0.33 | 0.30 | 0.02 |
| 1048576 sqr | 1.22 | 1.66 | 1.24 | 0.04 |

周期（`bailey_w8_*_cycles.txt`）：irowemit（融合的 CRT + 输出）19%（262144），其中一半多是从平面读残数（1M 时 irowemit 的 54% 在内联的 codec 读上）；b16 / moth8 / itft_r / full 变换 ~40%；full_x（tile 列变换 + 叶乘）11%；block_fn4 7%；drflush_finish 6–9%；1M 时 memmove 5.9%、rows_fn 9.5%。

唯一像是便宜的：输入转置 `xpose_fn` 先把每段 run 整个复制到缓冲区、再用运行时长度的 memcpy 一片一片取（1M sqr 的 5.9%）。改成在输入里原地读、内联复制（`xpose_inplace.patch`；第一版的尾部 run 复制没有截到 run 长度，gate 抓到 5 个错的乘积，已改）：gate 全过，输出逐位相同，但 rows 相位时间不变（524288 mul 0.97–0.99 对 0.82–0.98 ms，2M mul 3.6–4.4 对 4.4），整体 0.91–1.10、几何平均 1.00（`ab_xpose_w8.txt`）：复制藏在跨步读输入的延迟后面。撤回。

311744 sqr W8（对 y-cruncher 最差的点）：约 132 M 指令 / 次，IPC 4.09（计算受限）；y-cruncher 在这里约 95 M（插值）。指令分布（`bailey_w8_sqr311744_instructions.txt`）：变换 ~57%、融合 emit ~20%、rows ~6.5%、tile 驱动和 flush ~8.5%：没有单独便宜的一块。按计划停下。
