# 2026-11-07 最小的运算对 GMP mpn（addbench，bh v4-1107p）

契约 01"1–4 limb 的 mul、add 不慢于 GMP mpn"（checks.md 01-1）。

- **驱动：** `bench/ndjson/addbench.cpp`（bh NDJSON，harness v4-addbench-1；`config/bench.json` 的 ndjson `addbench`）。
  - GMP 6.3.0（zen3 构建）经 `addcomp.c` 链入（comp_env，`ADDBENCH_COMP_INCLUDE` / `ADDBENCH_COMP_LINK`）。
  - 同一进程、同一批操作数、交替测：add_n、sub_n（字内核）；mul、sqr（公开的一次调用 n×n，对 mpn_mul / mpn_sqr）；n = 1..16。
  - 两边都经各自编译单元里的一次调用（`addv4.cpp`、`addcomp.c`），调用点相同。
  - APERF 周期，每批约 50 万周期，取 7 批的中位数。
- **教训：**
  - 第一版里 v4 一侧内联、直接调用内核，GMP 一侧经 C 垫片，add_n 测得慢 3–21%。
  - 单独的探针显示 `core::add_n`、`sbn4_add_n`、`sbn4_add_nc` 完全一样快，差别来自调用点。我们的 add_n 本来就是 GMP 6.3.0 的汇编（`src/core/x86_64/IMPORTS.json`）。
  - 在 4–6 周期一次的紧循环里，每个进程的结果按对齐落在 5、6、7 周期几个峰上，两边都这样。要用对称的调用点，并用多个进程取中位数。
  - 那几次运行在 bh 里已标为 hidden。
- **运行（W1，CPU 3，库 `4dbf8dc0ff820600`）：** 9 个进程（3 个布局各 3 次），`ratios.py` → `ratios-shim9.txt`（v4 ÷ GMP，每个 n 取各进程中位数）：
  - add_n：1–4 limb 为 1.01、1.00、1.00、0.98，5–16 limb 为 0.97–1.02（同一份代码，在噪声以内）；
  - sub_n：0.86–1.01；
  - mul：1–4 limb 为 0.72、0.83、0.61、0.62，到 16 limb 降到 0.40；
  - sqr：1–4 limb 为 0.64、0.79、0.78、0.62，到 16 limb 降到 0.56。
- **页面：** http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22add_n%3Alibsbn%3Av4-1107p%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22add_n%3Agmp%2Fmpn%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22hot%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C16%5D%5D%2C%22rel%22%3Atrue%7D
