# fp root x^(1/n) 与 pow x^y：门、变异、路线切换、bh（2026-11-06）

主人 2026-11-06："ok，开始做0,1两步"（路线图阶段 0 第 3 项）。证明：`docs/proofs/fp-pow.md`；代码 `src/plan/fpow.cpp`。

## 文件

- `mutate.py`、`mutate_root.txt`、`mutate_pow.py`、`mutate_pow.txt`：组合路线的变异（fp-pow.md §6、§10）。
- `route_probe.cpp`、`route.sh`、`route_out2.txt`、`route_out3.txt`：两条路线（exp/log 与 Newton 倒数根）强制交错计时，锁频
  CPU 3 4.55 GHz；`route_out2.txt` 是 k ≤ 180 的 19 个 n × 18 个 k（定出 `fp_root_route_default` 的分界），`route_out3.txt` 是
  k = 181..16384 的 6 个 n（Newton 0.03..0.68，所以不设上限）。
- `run.sh`、`segs.txt`、`segs_redo.txt`、`segs_newton.txt`：bh 计时（fpbench 的 froot7、fpow 行，harness v4-fpbench-2，hot，
  `bench/runs/2026-11-05_log_large/retry.py` 等 CPU 3/19 安静、看卫生、不合格的打 +invalid 重跑）。计时程序用完即删。

## bh

| 版本 | 库 | 内容 |
|---|---|---|
| v4-1106h | cadca1a71fb57e8b | root：k ≤ 180 Newton（内联）、以上 exp/log；pow：二进制幂 / exp(y log x) |
| v4-1106i | fc6bcc9b430ca49e | root：Newton 到所有 k（y·D 一律按相对精度：k 5..64 慢 12..16 %） |
| v4-1106j | fdf192446879056c | root：y·D 在内联范围内恢复绝对精度（当前） |

froot7（x ∈ [2⁶³, 2⁶⁴)，n = 7）v4-1106j ÷ 对手：

| 带（k） | 1–4 | 5–16 | 17–64 | 65–180 | 181–512 | 513–2048 | 2049–8192 | 8193–16384 |
|---|---|---|---|---|---|---|---|---|
| ÷ MPFR | 0.98 | 0.90 | 0.61 | 0.31 | 0.25 | 0.20 | 0.15 | – |
| ÷ arb | 0.95 | 0.87 | 0.60 | 0.31 | 0.25 | 0.20 | 0.15 | 0.15 |
| ÷ v4-1106h | 1.01 | 1.03 | 1.01 | 1.00 | 0.27 | 0.14 | 0.08 | 0.05 |

fpow（x、y ∈ [1/2, 1)）v4-1106h ÷ MPFR：0.07..0.21；÷ arb：k 1–4 1.40，5–16 0.79，17–64 0.30，65–512 0.18，以上 0.21..0.39。
小 k 落后 arb 是 limb 粒度的保护位（log 在 k + 2、exp 在 k + 3 个 limb）加 `pow_top` 的 libm（约 19 %）。

页面：
- [froot7](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22froot7%3Alibsbn%3Av4-1106j%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22froot7%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22froot7%3Ampfr%3Adefault%22%7D%2C%7B%22k%22%3A%22froot7%3Alibsbn%3Av4-1106h%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C180%5D%2C%5B181%2C512%5D%2C%5B513%2C2048%5D%2C%5B2049%2C8192%5D%2C%5B8193%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)
- [fpow](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22fpow%3Alibsbn%3Av4-1106h%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22fpow%3Aflint%2Farb%3A3.7-dev%22%7D%2C%7B%22k%22%3A%22fpow%3Ampfr%3Adefault%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C180%5D%2C%5B181%2C512%5D%2C%5B513%2C2048%5D%2C%5B2049%2C8192%5D%2C%5B8193%2C16384%5D%5D%2C%22rel%22%3Atrue%7D)

## 陷阱

- 对手的 pow 段（MPFR 512..8192、arb 512..2048 和 11586..16384）一个进程太长，非自愿上下文切换 > 100，卫生不过；拆细（`segs_redo.txt`）后全部通过。
- 只为大 k 能报价而把 y·D 改成相对精度，小 k 也跟着变慢：实际的 D 比它的界小很多，按界取相对精度多算了好几个 limb。
