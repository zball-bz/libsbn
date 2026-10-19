# 调用接口开销：v4 plan::mul 对 GMP mpn_mul（2026-10-19）

所有者问："我们的界面调用开销是否比 GMP 高？"

## 方法

`callcost.cpp` 在同一个进程里交替计时四种调用（hot，16 组操作数轮流，每个 n 交错 9 轮，每轮约 20 us，取中位数）：

- v4 call：`plan::mul(reg.stack(), ...)`，服务入口。
- v4 kernel：路由最终调用的核，直接调。乘法 ≤ 8 limb 是 `mul_small` 表，9..245 是 `core::mul_u52`；平方 ≤ 8 是 `sqr_fixed`，9..12 是 `core::sqr_basecase`，13.. 是 `core::sqr_u52`。
- GMP call：`mpn_mul` / `mpn_sqr`。
- GMP kernel：`__gmpn_mul_basecase`（n < 20）/ `__gmpn_sqr_basecase`（n < 32），即 zen3 构建下 `mpn_mul` / `mpn_sqr` 在这些尺寸实际调用的核（gmp-mparam.h：MUL_TOOM22_THRESHOLD 20，SQR_TOOM2_THRESHOLD 32）。

接口开销 = call − kernel。

身份：
- libsbn4.a `7a39a8aa4855b994`（112c54a）。
- GMP 6.3.0 zen3 静态库：`/home/dev/bigint/libsbn_v3/experiments/.work/gmp630_zen3_2026-10-07/install`。
- 探针二进制 sha256 前 16 位 `b2f30ce2b3770a18`（不保留）。
- 运行：`bh run --local`（本地 home，不上传），CPU 12，4 个进程，每个进程前降温，运行 `8ee0efc3-1032-4ffb-aa85-44b8bdfd49f9`，hygiene ok。
- 原始数据：`p*.ndjson.xz`；表格：`summary.txt`（由 `summ.py` 生成，取 4 个进程的中位数）。

## 结果（ns/次）

| n | v4 接口开销 | GMP 接口开销 | v4 call ÷ GMP call |
|---|---|---|---|
| mul 1..8 | −0.25..0.07（测不出） | 0.76..1.38 | 0.54..0.78 |
| mul 9..19 | 3.5..5.4 | 1.4..1.8 | 0.37..0.94 |
| mul 20..245 | 1.3..10（多数 2.6..3.5） | （toom，没有单独的核可比） | 0.25..0.38 |
| sqr 1..8 | 0.00..0.02 | 0.36..1.10 | 0.55..1.09 |
| sqr 9..12（基例） | 1.3..1.6 | 0.25..0.37 | 0.83..0.89 |
| sqr 13..31（u52） | 2.2..3.3 | 0.17..0.38 | 0.37..0.79 |

- 8 limb 以内：v4 的内联派发没有可测的开销；GMP 要经过 `mpn_mul → mpn_mul_n → mpn_mul_basecase` 两层调用，多 0.7..1.4 ns。
- 9 limb 起：v4 比 GMP 高。乘法高 2..3.5 ns，平方高 1..3 ns。在 9 limb，这部分开销占整个调用的 15 %（30.7 ns 里有 4.5 ns），v4 也只是 GMP 的 0.94。

## 原因（反汇编 `plan::mul_routed`）

- PQ16 和 NTT48 两条路径和 S 层写在同一个函数里，所以每次调用都要压 6 个 callee-saved 寄存器，再开 0x78 字节的栈帧。
- 这个函数有 7 个参数（6 个加上隐藏的 sret 指针），bn 要经过栈传。
- `status` 有 24 字节，只能经内存返回。
- S 层本身的判断只有几次比较。

## 修正（abd91d3）

两边都在 245 limb 以内的形状（这样的形状一定落在 S 层，平方也是）改走一个外部函数 `plan::mul_s`：
- 5 个参数都在寄存器里，没有栈帧；
- 选好核（基例或 u52）以后用尾调用跳过去；
- S 层的判断 `route_mul_s` 和 `route_mul` 共用，两边不会分叉。

8×8 以内的内联路径不变。

同一个探针重测（`after/`，运行 `a4286858-93f8-4af7-959f-d9df8ac20f76`，libsbn4.a `fce268c8788468c5`，探针 `b2d4b11f2637a2ff`，hygiene ok），接口开销（ns/次）：

| n | v4 修正前 | v4 修正后 | GMP |
|---|---|---|---|
| mul 9..24 | 3.5..5.4 | 0.9..2.4（多数 1.0..1.5） | 1.2..1.6 |
| sqr 9..12（基例） | 1.3..1.6 | 0.2..0.3 | 0.25..0.37 |
| sqr 13..24（u52） | 2.2..3.3 | 0.6..1.2 | 0.2..0.3 |

v4 call ÷ GMP call 在 9 limb 从 0.94 变成 0.85，10 limb 从 0.85 变成 0.78。

试过但没有采用的两种写法（bh 会话 mul-v4_call，`sessions/mul-v4_call.bhs.tar.xz`）：
- 把 S 层的核调用整个强制内联进 `plan::mul`（1.2、1.4）：9..12 limb 快 10..12 %，但小的不对称形状慢 4..49 %，因为调用方循环的代码生成变了；
- 返回 bool、带栈帧的 `mul_s`（1.3）：收益只有一半。
