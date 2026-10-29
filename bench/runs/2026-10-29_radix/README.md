# 进制转换（v4，分支 radix，2026-10-29/30）

设计见 `docs/design/radix.md`。主人 2026-10-29："我们v3做了完整的进制转换，v4也最好要做完整的进制转换…"，审阅后
"可以，请开始吧"。

## 探测（`probe.cpp`，固定 4.55 GHz，`../2026-10-29_div/pinrun.py`，CPU 3）

| 文件 | 内容 |
|---|---|
| parse1.tsv、format1.tsv、format2.tsv | 第 2、3 步：parse_int / format 小数树对 v3 的早期探测（一次调用含查询） |
| methods1.tsv、methods2.tsv | probe int\|frac BASE N：API、字方法、十进制小内核、树（含报价）各自的时间；直接方法的切换点由它们定（methods2 在放宽字方法上限后） |

二进制链接 build/native/libsbn4.a，不保留。

## bh（perf_radix_v4，`bench/ops/radix.cpp`）

| 规格 | 代码 | 运行（给代理和复核用） |
|---|---|---|
| format_int / format_fraction / parse_int / parse_fraction -v4-1029k | 964e6e48（290d6d0d，没有直接方法） | db5de6f2、bd735f48、108eccdd、1734acba |
| 同上 -v4-1029l | 360c45e3（a50de7d8，直接方法、一次调用不查询） | 66f628c2、b7e5de5e、be39a5f6、1b730613 |
| 同上 -v4-1029m | 0f5c8f0f（d7a1edae，串行叶、表不再每次清零、小奇部幂按字） | fa16f4f6、2e611b20、d74e513a（59059b10 标 invalid：服务器 CPU 28 %）、4b053430 |
| format_int-v4-1029n | 524b555b（454c34b2，十进制倒数表） | d348b3e1 |
| 四个操作 -v4-1030a | fd498b34（933b2e41：叶的转置、format / parse 存谱） | ae59a1c0、83ddd8b6、2cd44dac（d4a59bcc 标 invalid）、9d21ec63 |
| parse_int / parse_fraction -v4-1030b | dfabbd79（5fe4ba8e：小整数的捷径） | ac70989e（999f66c8 标 invalid）、c5ac4402 |
| format_int / format_fraction -v4-1030c | 6184a69c（bc122d2b：小树补成八个等大的叶） | e38b0acd、d4cbdaf8 |
| 四个操作 -v4-1030d（W1）与 -v4-1030d-mt（W16、W8、W4、W2） | bdf43b4c（a5894760：团队上分叉子树） | W1 85d02260、d1ef2f29、6fa11b31、8c39d8a1；MT 每个规格按 W16..W2 四次；b58a504a、3742f2aa、0d5cd026 标 invalid（服务器 CPU 27–32 %），用 *-w4-retime / *-w2-retime 重测（5f287155、8ed8c9c0、90ff2b98） |
| *-libsbn-pinned、*-gmp-pinned、format_fraction-yc-pinned | v3 main-1008、GMP 6.3.0-zen3、y-cruncher 夜间驱动，固定频率重测（夜间数据是睿频） | 见下 |

hygiene：foreign cpu ≤ 3.3 %；parse_int-1029k 的 p10 与 format_fraction-1029l 的 p8 各有一条 L3 邻居忙的提示（不算无效）。
驱动身份在 drivers/；二进制已删除。预算账本 budget_ledger.json。连续两次 perfrun 之间，上一次上传后 bh 服务器的处理
（nice 10 的 python3）会占服务器 CPU，有三次因此标 invalid 重测。

## A/B（bench/ab/ab.py，五轮成对随机布局，固定 4.55 GHz）

| 目录 | 请求 | 内容 | 结果（新 / 旧） |
|---|---|---|---|
| ab_transpose | req_tree.tsv | 叶的输入转置向量化 | format_fraction 0.931，format_int 0.963 |
| ab_plans | req_tree2.tsv | 每类缓存 mulmid 计划 | 0.998（没有保留） |
| ab_spectra … ab_spectra4 | req_large.tsv、req_mid.tsv | format 树存谱，及其规则 | 16K 0.93，46K–262K 0.905；小尺寸中性 |
| ab_parse_spectra | req_parse.tsv | parse 阶梯存谱 | parse_int 65K 0.943、262K 0.923 |
| ab_parse_small … 4 | req_parse_small.tsv | 小 parse 的开销与捷径（对 af953a3d） | 7–107 limb 0.78–0.91 |
