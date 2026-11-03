# γ 的设计推导：核对和模型（`docs/design/gamma.md`）

| 文件 | 内容 |
|---|---|
| `recursion.py`、`recursion.txt` | 带调和数二分的 4 量递推（第 2.2 节）。90 棵切点随机的树，每个节点都和直接求和的有理数精确相等。 |
| `bm_error.py`、`bm_error.txt` | Brent–McMillan 对 mpmath 的误差，n = 1–60（第 1 节）。不加修正 → −π e^{−4n}；加修正 ≈ 1.04 e^{−8n}/√n。 |
| `lcm_sizes.py`、`lcm_sizes.txt` | 10^7 位那棵树里，调和分母 lcm 对乘积的大小，由筛精确算出（第 2.4 节）。 |
| `split_model.py`、`split_model.txt` | 节点大小的闭式、各节点需要的精度、合并的变换代价。先用精确 B 的探针校验（`../2026-11-04_gamma_probe`，误差约 5 %），再比较截断方式和团队切法（第 3.4、4 节）。 |

都是 Python，在 CPU 2–5 上跑，不计时。
