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
| *-libsbn-pinned、*-gmp-pinned、format_fraction-yc-pinned | v3 main-1008、GMP 6.3.0-zen3、y-cruncher 夜间驱动，固定频率重测（夜间数据是睿频） | 见下 |

hygiene：foreign cpu ≤ 3.3 %；parse_int-1029k 的 p10 与 format_fraction-1029l 的 p8 各有一条 L3 邻居忙的提示（不算无效）。
驱动身份在 drivers/；二进制已删除。预算账本 budget_ledger.json。
