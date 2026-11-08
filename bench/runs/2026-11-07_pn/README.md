# 2026-11-07 p(n) 对 FLINT 3.7（pnbench v4-pnbench-1，bh v4-1107s）

设计 `docs/design/partitions.md`，证明 `docs/proofs/partitions.md`。

- **驱动：** `bench/ndjson/pnbench.cpp`（bh NDJSON，`config/bench.json` 的 ndjson `pnbench`）。
  - FLINT 的行由 `bench/ndjson/pncomp.c` 提供，构建时给 `PNBENCH_COMP_INCLUDE=<flint>/include:<gmp>/include` 和 `PNBENCH_COMP_LINK=<flint>/lib/libflint.a:<libmpfr.a>:<gmp>/lib/libgmp.a`。用的是 libsbn_v3 实验目录里的 FLINT 3.7.0-dev 与 GMP 6.3.0（zen3）安装。
  - 一次调用：
    - v4：在 region 的余量里 pn_query，再 pn_execute，一个 rank；
    - FLINT：partitions_fmpz_fmpz，一个线程。
  - 同一进程里两边按点交替，奇偶点轮换先后。
  - v4 的 facts：各阶段的纳秒数、项数、非零项、距离、报价。
- **运行：** W1，CPU 3，库 `a5ce1fd6435e704d`（066cbf58）。
  - 参数：SAMPLES=3，TMIN=2e7，n 从 2¹¹ 到 2³²，1/16 倍频程，一个布局；约 34 s。
  - hygiene：391 次非自愿切换，没有别的标记。
- **结果（v4 ÷ FLINT，按 n 的倍频程带，逐点同进程配对）：**

  | n | 2¹¹–2¹⁴ | 2¹⁴–2¹⁸ | 2¹⁸–2²² | 2²²–2²⁶ | 2²⁶–2³⁰ | 2³⁰–2³² |
  |---|---|---|---|---|---|---|
  | v4/FLINT | 0.759 | 0.665 | 0.645 | 0.616 | 0.560 | 0.502 |

  - 更大的 n 不在这次的网格里，只有单 CPU 探针的数，结果与 FLINT 逐位相同：

    | n | 10¹¹ | 10¹² | 10¹³ |
    |---|---|---|---|
    | v4/FLINT | 0.28 | 0.25 | 0.32 |

  - 小 n 的时间几乎全在阶段 C 的小项上，每项约 400 ns，是十几次 1–2 limb 的 fp 调用。这是 double/S 层尾部那项优化的对象（设计 4.5）。
- **页面：**
  http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22partitions%3Alibsbn%3Av4-1107s%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22partitions%3Aflint%3A3.7.0-dev-gmpzen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B2048%2C16383%5D%2C%5B16384%2C262143%5D%2C%5B262144%2C4194303%5D%2C%5B4194304%2C67108863%5D%2C%5B67108864%2C1073741823%5D%2C%5B1073741824%2C4294967296%5D%5D%2C%22rel%22%3Atrue%7D
