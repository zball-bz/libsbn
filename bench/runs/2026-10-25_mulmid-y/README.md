# 中间积在 team 上：A 的谱打包、W16 用 8 个 rank（2026-10-25）

主人："please continue"（上一轮剩下的：W8 在 177505 → 185364 的台阶 ×1.74、W16 在 17109 的选择、n 11–19）。这里是两个 team 上的问题。

## 1. W8 的台阶：A 的谱打包（fa26c3a6、8880bdfe、ff95185d）

- 原因：Flat 中间积（按整个素数分 rank）每个 rank 两个变换缓冲；8 个 rank 在约 185K limb 起把 CCD 的 L3 填满（np 8 的 Flat 在 185364 是 927.8 µs，mul 是 618.8 µs）。乘积的 team 早就把 A 的谱打包存进 plane、每个 rank 一个缓冲。
- `flat_middle_packed_a`：同样的做法给中间积（第 2 种配方）。探针 n 185364、np 8、W8：927.8 → 663.0 µs。
- 什么时候打包（`flat_middle_packed`）：每个 rank 两个缓冲合计到 16 MB（8 个 rank 起）或 32 MB（2、4 个 rank）。打包有转换的开销，L3 不紧的时候是负的：
  - 第一版每个 team 都打包（v4-1025i）：W8 0.5–4 MB 慢 3–5%，W2、W4 4–16 MB 慢 2–8%；
  - 第二版只在 8 个 rank 起打包（v4-1025j）：W4 n 460K–710K、W2 n 0.9M–1.8M（两个缓冲 32 MB）又慢 5–16%；
  - 第三版（v4-1025k）两个界。
- 同一次运行的 A/B（`ab.py run --cpus`，每次 5 轮随机布局，`ab-packed*.txt`；`bench/ab/mt_records.py` 现在接受 mulmid 请求）：
  - 打包 ÷ 两个缓冲：W8 n 110000 0.902、177505 0.842、185364 0.929；串行解码一次 2M–3.4M 1.006–1.011（所以串行不打包）；
  - 第二版 ÷ 第一版：W8 n 9742–46341 0.955–0.963，110218 0.999，W2 n 185364–250000 0.982–0.984，W4 n 200000 0.978；
  - 第三版 ÷ 第二版：W4 n 524288 0.915、651091 0.858，W2 n 961548 0.934、1302182 0.923。
- 门禁：`mulmid_team_gate` 加了两个 8 个 rank、键 200000 的中间积（走打包的路径；把 `flat_middle_packed_a` 改坏它们就失败）。

## 2. W16：表项带宽度，用 8 个 rank（06359f0c，表 25u）

- 原因：bh v4-1025h 里 W16 的中间积在 6K–600K 是 mul 的 1.04–1.31，W8 是 0.83–0.96。mul 在这些尺寸上本来就只用 8 个 rank（W16 和 W8 的时间一样）；中间积的 NTT48 路由却用满 16 个 rank：跨两个 CCD，按整个素数分的 Flat 配方里 6–12 个 rank 闲着，同一个配方在 16 个 rank 上更慢（np 7，n 17867：66.8 对 50.2 µs）。
- 改动：`mulmid_entry` 的 np 字分成 np 和 width（blob 第 9 版，第 8 版照读，width 为 0）；W16 的表也拿 8 个 rank 上测的 NTT48 候选来比，选中的表项写 "on 8 ranks"，路由只用 exec 的 team 的前 8 个 rank。`tuning_check` 只许 NTT48 表项带比所在宽度窄的宽度（`tuning_gate` 各种情况都查）。
- 调优：`tune mulmid` 在 W16 集合上重测（1016 s，`tune-mulmid-k.*`，全文 `routes-tune-k.txt`）。表 `tuning-2026-10-25u` = 25t 的串行路由（串行的代码没变，重测只会让接近持平的路由来回换）加上新的宽度表（`tune merge BASE NEW OUT midw`，`routes-2026-10-25u.txt`）：
  - W16：键 9038–360421 是 8 个 rank 上的 Flat 中间积（np 7、8），之后是 16 个 rank 上的 Bailey；
  - W8：Flat np 8 一直到键 455389（以前到 360421 就换了）。

## 3. 结果

W1 没有重测：串行的路由和代码都和 v4-1025h 一样。W8、W16 是 v4-1025j（第三版只改了 8 个 rank 以下的规则），W2、W4 是 v4-1025k。

中间积 ÷ mul n × n（v4-1024u，跨次比较）：

| n | W1（h） | W2（k） | W4（k） | W8（j） | W16（j） |
|---|---|---|---|---|---|
| 513–4096 | 1.06 | 1.07 | 1.08 | 1.05 | 1.05 |
| 4097–32768 | 1.07 | 1.09 | 1.02 | 0.99 | 0.99 |
| 32769–262144 | 1.02 | 0.98 | 0.98 | 0.97 | 0.96 |
| 262145–4194304 | 1.02 | 1.03 | 1.07 | 1.09 | 1.08 |

和 v4-1025h 比：W16 4K–32K 0.869、32K–262K 0.881；W8 32K–262K 0.960、262K 以上 0.988；W2、W4 0.99–1.01。

平滑（`smooth/`，performance_metrics.py），v4-1025h → 这一轮：

| 模式 | 相邻 p95 | 相邻最大 | 倍频程起伏 |
|---|---|---|---|
| W2 | 0.117 → 0.120 | 0.229 → 0.223 | 0.657 → 0.643 |
| W4 | 0.129 → 0.119 | 0.247 → 0.278 | 0.544 → 0.536 |
| W8 | 0.097 → 0.101 | 0.601 → 0.338 | 0.589 → 0.614 |
| W16 | 0.125 → 0.082 | 0.452 → 0.343 | 0.546 → 0.556 |

还在的：
- W8 177505 → 185364 ×1.36（原来 ×1.74）；W8 n 370K–420K 是 mul 的 1.15。
- 4277 → 4467 在 W8、W16 ×1.39，2332 → 2435 ×1.30，23170 → 24196 ×1.26：PQ16 环和折回的交界。
- 400K 以上 W8、W16 的 Bailey 中间积是 mul 的 1.07–1.14（探针里 Bailey 中间积 ÷ Bailey 乘积 1.05–1.10）。

## 4. 卫生

- W16 的第一次和第二次运行开始时这个会话自己的进程在计时 CPU 上（10%），两个都标了 invalid；等 30 秒再跑的那次 ok。W8 多跑了一次（我把标记看错了宽度），两次都 ok，曲线用最新的。其余 ok。

## 5. 记录

- 驱动 `driver-identity-i/j/k.json`（code 9e5d4d2c4a0f2a43、dadc60b538b7578f、a0b75c9acf6952c9），规格 `ref-j-w*.json`、`ref-k-w*.json`（`mkspec.py`；v4-1025i 的规格被 j 覆盖了，i 和 j 只差库），日志 `run-*-w*.log`，比较 `compare-jk.txt`，平滑 `smooth/`。

链接：
- [W2、W4：v4-1025k ÷ mul n × n](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mulmid%3Alibsbn%3Av4-1025k%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%3Av4-1024u%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh-w2%22%2C%22fresh-w4%22%5D%2C%22rel%22%3Atrue%7D)
- [W8、W16：v4-1025j ÷ mul n × n](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mulmid%3Alibsbn%3Av4-1025j%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%3Av4-1024u%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh-w8%22%2C%22fresh-w16%22%5D%2C%22rel%22%3Atrue%7D)
- [W8、W16：v4-1025j ÷ v4-1025h](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mulmid%3Alibsbn%3Av4-1025j%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mulmid%3Alibsbn%3Av4-1025h%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh-w8%22%2C%22fresh-w16%22%5D%2C%22rel%22%3Atrue%7D)
- [W8、W16 曲线：v4-1025j、v4-1025h、mul，带算法](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mulmid%3Alibsbn%3Av4-1025j%22%7D%2C%7B%22k%22%3A%22mulmid%3Alibsbn%3Av4-1025h%22%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%3Av4-1024u%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh-w8%22%2C%22fresh-w16%22%5D%2C%22ann%22%3A%22algorithm%22%7D)
