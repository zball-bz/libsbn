# 小长度常数：v4 对 FLINT 3.7 和 MPFR 4.2（2026-11-04）

- `cmp.cpp`：W1，每次调用的时间（µs），7 批取最小，每批 ≥ 2 ms。
  - v4 q：constant_digits_query；
  - v4 val：constant_query + constant_execute（二进制，相对误差 2^-(3.32 d + 64)）；
  - v4 dig：bh 的 fresh 操作（query + 十进制位，每一位都有证明）；
  - flint：FLINT 3.7.0-dev 的 `_mp_real_const_*(res, err, n, cache = 0)`，从零算 floor(c 2^(64 n))；
  - mpfr：`mpfr_free_cache` 后 `mpfr_const_*`（e 用 `mpfr_exp(1)`，ζ(3) 用 `mpfr_zeta_ui(3)`）；mpfr+s 再加 `mpfr_get_str`。
- 编译：`clang++ -O2 -std=c++20 -Isrc -I<flint>/install/include -I<gmp zen3>/install/include ... cmp.cpp build/native/libsbn4.a <flint>/install/lib/libflint.a /usr/lib/x86_64-linux-gnu/libmpfr.a <gmp zen3>/install/lib/libgmp.a`。
  - flint = `libsbn_v3/experiments/.work/flint37_gmpzen3_2026-10-07`，gmp zen3 = `.../gmp630_zen3_2026-10-07`。
  - 二进制不保留。
- 计时用 `bench/runs/2026-11-02_1e9/longpin.py 3`：钉频 4.55 GHz，两把锁。
- 注意：FLINT 的 γ 在 n + 1 < 54 limb（约 980 位以下）时直接读 arb 的 3456 位表（`mp_real/const_euler.c`），那几行不是计算。

| 文件 | 内容 |
|---|---|
| `cmp.txt` | 50 到 10^5 位：6 个常数 × v4 / FLINT / MPFR |
| `classes.txt` | v4 执行和 query 的 perf 分类（`px.cpp` 循环，`cls.py` 分类）：界 / 规划 / 其余 |

结论（详见对话里的报告）：
- 10^4 位以上 v4 是 FLINT 的 0.30–0.83；
- 和 FLINT 的交叉点：e、γ 约 1500 位，Catalan 约 2000，log 2 约 3000，ζ(3) 约 5000，π 约 7000；
- 1000 位以下 v4 慢 1.2–20 倍（ζ(3) 200 位最差），主要是固定开销：
  - query 9–100 µs；
  - 执行时又重算一遍位数界（100 位时占执行的 41–82 %）；
  - 两者都花在 bit_sweep、log2_linear_sum 和 libm 的 log 上。
