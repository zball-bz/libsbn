# 整数开方：fsqrt_residue（2026-10-29）

主人 2026-10-29："先合并吧。之后我们做sqrt你怎么看？这个是否必须得mul back了？(fsqrt似乎不适合获得residue?)"，
随后"可以，开始吧"。分支 `intsqrt`（libsbn_v4-sqrt，从 main cb8ebbf3）。设计和结论见 `docs/design/sqrt.md`。

## 探测（`probe.cpp`，固定频率 4.55 GHz，`../2026-10-29_div/pinrun.py`，CPU 3）

每次调用含查询和执行，5 轮（每轮至少 100 µs）的中位数。列：grid na m 行 余数 环的 limb ns。行：fsqrt（fp 开方本身，
k = m + 1）、root（sbn4::sqrt，随机 a）、rule（sbn4::sqrtrem）、forced（single，余数强制低积 / 环）。

| 文件 | 代码 | 开始时 Tctl |
|---|---|---|
| res.tsv、small.tsv | af7b8c90（环上 u v：存 v 的谱，三次变换；一次调用走查询） | 59 °C |
| res2.tsv | 环上的平方（两次变换）、一次调用不用帧（u52 低积到 160 limb）；环门槛 384 | 44 °C |
| small4.tsv | 同 res2 | 44 °C |
| pts5.tsv | 环门槛 600，na 3、4 的 Zimmermann 一步 | 47 °C |
| kara_ab.tsv、kara_ab2.tsv | 第一列 k16：Zimmermann 一般递推分派到 16 个 limb；k2：从 3 个 limb 起走 fp 路径；两个二进制交替跑两遍（ABAB）。kara_ab2 的递推用 128/64 和 3/2 字除法（kara_ab 用 div_short） | 42、53 °C |

另有一次（不用帧的路径全用 plan::mullo 的表）开始时 75 °C，超过 62 °C 的规定，数据没有保留；结论（表的 Mulders 在
97 limb 慢 1.13 倍，200 limb 快 0.94；经 plan::mullo 小尺寸多 8–15 ns）在 pts5 的设置里只用来定 u52 的上限 160。

`probe.cpp` 链接 build/native/libsbn4.a；二进制不保留。

## bh（10-29 晚，主人："都做了"）

bh 分支 sqrt-ops（/home/dev/bigint/bh-sqrtops）的 runner：操作 sqrtrem / sqrt / sqrtexact，x = 被开方数的 limb 数。

| 规格 | 驱动 | 运行（给代理和复核用） |
|---|---|---|
| sqrtrem-v4-1029i | perf_sqrt_v4，code 40cb889c | f453f3b8（foreign cpu 3–5 %，在门槛内） |
| sqrt-v4-1029i | 同上 | 9fb89f98（p15 兄弟线程 14 %）、90e25c97（p7 服务器 CPU 69 %）都已标 invalid；a8b08699（hygiene ok） |
| sqrtexact-v4-1029i | 同上 | 4b9b775e（hygiene ok） |
| sqrtrem-v4-1029j | perf_sqrt_v4，code 6f1757ba（drivers/perf_sqrt_v4-1029j.json） | c6d99e3e（hygiene ok） |
| sqrtrem-gmp、sqrt-gmp、sqrtexact-gmp | perf_sqrt_gmp（gmp_sqrt.cpp + build_gmp.sh，libgmp.a ea7e418c；drivers/perf_sqrt_gmp.json） | 10e2e8d3、9ce26ac3（foreign cpu 2.5 %）、d7d3f752 |

预算账本 budget_ledger.json。两个驱动的二进制都已删除（只留身份）。A/B：ab_fixed（ab.py run，请求 req_small.tsv，
arm 在 build/ab，已删除）。平滑：curve_*.json、metrics_*.json。结论在 docs/design/sqrt.md 第 5 节。
