# fp 运算和 y-cruncher 比（2026-10-26）

主人："please compare with y-cruncher fdiv/rsqrt/etc I think y-cruncher has good impl for those floating point ops"。

## 1. 怎么比

**同一个进程、同一套计时循环。** fpbench（`bench/ndjson/fpbench.cpp`，harness v4-fpbench-2）整个编成共享库，注入
y-cruncher 自己的进程里跑：y-cruncher 的行和 v4 的行用同一组操作数（fpbench 的池，每轮换最高两个 limb）、同一个
hot 循环（32 个槽，k > 512 时 max(2, 16384/k) 个；APERF 周期；best of 3），按 bh 的种子打乱顺序交替。
所以 v4 ÷ y-cruncher 是同进程的配对比值，不是跨次比较。

- **y-cruncher**：0.8.7.9547 的 Zen 5 二进制 `24-ZN5 ~ Komari`（sha256 `828c5e5a…bb23`），和 2026-10-21 的乘法比较是同一个文件。
  只调用它自己的入口，不含它的实现（入口地址和参数布局取自以前的适配器：libsbn_v3 experiments 的
  `bench/refs/yc_divrem.cpp`、`bench/probes/yc_newton_2026-09-09/helper.c`，和 `../2026-10-21_yc_mul/yc_mul.cpp`）：

  | bh 方法 | y-cruncher 的入口 | 精度 |
  |---|---|---|
  | inv | BigFloat 倒数 `0xa7e6f0`（构造）/ `0xa7e800`（运行） | k 字 |
  | fdiv | BigFloat 除法 `0x519f40` / `0x51a0e0` | k 字 |
  | rsqrt | BigFloat 平方根倒数 `0x6bc220` / `0x6bc380` | k 字 |
  | fsqrt | 没有单独的入口：x 乘 rsqrt(x)（BigFloat 乘法），ver 标成 `0.8.7.9547-zn5-rsqrt-mul` | k 字 |
  | fmul | BigFloat 乘法 `0x481b50`（操作数截到 k + 2 字，积保留 k + 2 字） | k 字 |

- **每次计时的调用**：一次完整的运算，计划的构造和运行都在计时里（warm_engine_fresh_call：y-cruncher 的根表在 helper
  接手前就建好了，和 v4 的 PQ16/NTT48 表是静态数据一样）。它的数学内存池（ctx[5]、ctx[6]）、工作区和输出在计时外按
  计划报的大小分配（页对齐，见 §3）。
- **v4**：v4-1026p 的代码（合并进 main 的），但编成位置无关（`tools/build.py lib --variant pic`），所以 ver 标
  `v4-1026p-pic`。和普通构建的 v4-1026p 跨次比较见 §2。
- **校验**：每个 (运算, k) 计时前，在两个槽上比较 y-cruncher 和 v4 的结果，差要 < 2^(leps + 6)（v4 保证 2^leps，
  y-cruncher 保证它第 k 个字的几个单位）。不过就终止。这同时验证了精度的对应（k 字 ↔ fpbench 的 leps）。
- **线程**：W1。bh 把启动器钉在 CPU 3，gdb 和 y-cruncher 继承；helper 把 y-cruncher 进程的所有线程都设成同一个 CPU 集。

**文件**：`yc_fp.cpp`（行、准备和校验、入口）、`launcher.py`（bh 运行的进程：内嵌 gdb 脚本，在 y-cruncher 第一次调用
`0x730020` 时停下，dlopen helper，把 rip 改到 `yc_fp_entry`，脱离；等进程结束，转发 NDJSON）、`build.py`（PIC 库 +
fpbench + 适配器 → 一个 .so，写 identity.json；二进制计时后不留）、`run_yc_fp.sh`（build / w1）。fpbench 加了
外部行的挂钩 `bench/ndjson/fpb_ext.h`（弱符号，没有适配器时 fpbench 不变）。

## 2. 结果（W1 hot，v4 ÷ y-cruncher，同进程配对，< 1 = v4 快）

| 方法 | 1..16 | 17..128 | 129..512 | 513..4K | 4K..32K | 32K..256K | 256K..1M |
|---|---|---|---|---|---|---|---|
| inv | 0.069 | 0.088 | 0.279 | 0.780 | 0.894 | 0.766 | 0.710 |
| fdiv | 0.093 | 0.120 | 0.327 | 0.835 | 0.902 | 0.770 | 0.723 |
| rsqrt | 0.068 | 0.091 | 0.272 | 0.671 | 0.725 | 0.625 | 0.599 |
| fsqrt（YC：x · rsqrt） | 0.074 | 0.103 | 0.185 | 0.494 | 0.495 | 0.441 | 0.447 |
| fmul | 0.412 | 0.336 | 0.799 | 0.997 | 0.780 | 0.738 | 0.767 |

- y-cruncher 赢的点：inv 5312..15024 中的 13 个（最多 6597 +10.7 %、6889 +9.4 %），fdiv 2774..15024 中的 18 个（最多
  6889 +15.8 %、6597 +13.8 %），fmul 378..7512 中的 31 个（最多 3298 / 3444 +22 %）；rsqrt、fsqrt 没有。
- 以各自的乘法为单位（op ÷ 同一个 k 的 fmul，同一个库）：

  | k | inv v4 / YC | fdiv v4 / YC | rsqrt v4 / YC |
  |---|---|---|---|
  | 512 | 1.24 / 2.55 | 1.69 / 3.18 | 1.76 / 4.27 |
  | 4096 | 1.60 / 1.90 | 2.16 / 2.44 | 2.58 / 3.20 |
  | 16384 | 1.57 / 1.53 | 2.08 / 2.06 | 2.49 / 2.59 |
  | 65536 | 1.35 / 1.22 | 1.79 / 1.60 | 2.16 / 2.20 |
  | 262144 | 1.51 / 1.58 | 2.03 / 2.07 | 2.14 / 2.64 |
  | 1048576 | 1.58 / 2.14 | 2.08 / 2.77 | 2.22 / 3.40 |

  y-cruncher 的倒数在 7.8K..15K 只要它自己乘法的 0.93–1.14 倍（我们 1.26–1.63），64K 1.22（我们 1.35）。一半是因为它的
  乘法在那里贵（我们的 fmul 是它的 0.59–0.85）：它的 Newton 的内层积是半长，落在便宜的变换上。按绝对时间，我们在 5K..15K
  的 inv / fdiv 和它打平到慢 16 %，其余都快。
- PIC 的代价：v4-1026p-pic ÷ 普通构建的 v4-1026p（跨次）1.000..1.020（rsqrt 4K..64K 最多 2 %），所以同进程里的 v4 代表
  v4-1026p。
- 没测：W16（y-cruncher 的 -TD:16，fpbench 的团队），k > 2^20（预算：y-cruncher 每个方法 < 2 分钟；这次整个进程 177 s）。
- 收据：bh run 6c622368（一个进程 177 s，2722 条；被动上下文切换 2078 次：y-cruncher 的其它线程钉在同一个 CPU 上，
  2026-10-21 的乘法比较也一样）；9cdddaed 是启动器找不到 gdb 脚本的失败，标 invalid。helper sha256
  `9d8b4f05…0b9c`（之后只改了 yc_fp.cpp 的注释换行），PIC 库 `c41f5bcc231df836`。

## 3. 坑

- y-cruncher 的输出和工作区必须页对齐：用 16 字节对齐的 std::vector 时，它按自己的对齐切缓冲区，随拿到的地址
  "BufferTooSmallException … LinearWordBuffer::cut_from_bottom() Buffer Size 0 Required 16"，看起来和点的顺序有关
  （"8 20" 失败、"20 8" 成功）。以前的适配器都用 mmap 的页，所以没遇到。
- fpbench 的 fdiv 在 k = 1 时 leps = 2：允许的误差比商还大，v4 返回 0 是合法的。校验要按 2^leps 比，不能按 limb 比。
- bh 运行的是启动器的一份拷贝（在 run 目录里），所以 gdb 脚本内嵌在 launcher.py 里，而不是放在旁边的文件。
