# GCD、扩展 GCD、Jacobi 的移植（2026-10-31）

主人 2026-10-31："可以合并了，之后我们做一下gcd/exgcd/jacobi的移植吧"。分支 `gcd`（libsbn_v4-gcd，从 main 2713b49f）。
设计和结论见 `docs/design/gcd.md`。

## 版本

| 版本 | 代码 | 内容 |
|---|---|---|
| v4-1031d | 7a5a86910fcddc6d（drivers/perf_gcd_v4-1031d.json） | 第 1–6 步：v3 的字内核；GMP 结构的 HGCD（leaf 96、finish 768，普通乘积）；gcdext（GMP mpn_gcdext 的一行余因子，Lehmer 到 112 limb，HGCD 的 Lehmer 收尾 64）；Jacobi（HGCD + Möller 状态） |
| v4-1031e | e525d983589109d1（drivers/perf_gcd_v4-1031e.json） | gcdext 的一次调用：一个字直接 gcdext_1，112 limb 以内不查询（机器栈上 48 KiB 的帧）；gcd、jacobi 的代码和 1031d 一样，只测了 exgcd |

## bh（固定频率，W1 fresh）

规格在 `specs/`，`run_1031d.sh` 依次跑（quiet.py 之后，bh 的卫生检查拒绝时 retime.py 重测）：

| 规格 | 驱动 | 范围 |
|---|---|---|
| gcd / exgcd / jacobi-v4-1031d | perf_gcd_v4（bench/ops/gcd.cpp） | 1–92682 limb |
| gcd / exgcd / jacobi-libsbn-pinned | v3 夜间驱动 perf_gcd_gmpzen3、perf_jacobi_gmpzen3（main-1008，c92ff6a9） | 1–92682 |
| gcd / exgcd / jacobi-gmp-pinned | 同上的 GMP 6.3.0 zen3（ea7e418c） | 1–23170 |

v3 和 GMP 10-17 的数据是睿频下测的，这里在固定频率下重测（同 radix、div 的做法，标签 pinned-reference）。

适配器的输入和 v3 的一样：两个操作数各 x 个 limb，随机，最高位置 1；jacobi 的 n 是奇数。输出检查（无 GMP 参照）：
每个输入在计时外做一次证书：sbn4::gcdext 的 (g, x, y) 满足 x a + y b = g（三个素数下）且 g | a、g | b（sbn4::divrem），
所以 g = gcd(a, b)；每次计时后逐 limb 比 g，exgcd 再查恒等式；jacobi 和另一组开关（leaf 16、finish 40；4096 limb 以上
leaf 48、finish 256）算出的符号比。

第一批（run_1031d.sh，9 个规格都过了卫生检查）发现参照的条件不同：从 10-17 夜间规格拷来的 v3 / GMP 规格每个点只用一组
输入（`inputs: 1`），同一对数反复算，分支预测器记住了整串 Lehmer 商；v4 的规格用 bh 的默认（512 limb 以内 16 组，4096 以内
4 组，再往上 1 组）。所以 v3 在 54–512 limb 显得快 1.5 倍（从 IFMA 行开始的 48 limb 起，到 1024 limb 回到持平）；直接的
交替探测里两者相同。第二批（run_1031e.sh）用默认的输入组数重测参照（规格 *-pinned-auto）。

第一批里不受这个影响的大尺寸（v4-1031d ÷ v3 main-1008，同频）：

| 段（limb） | gcd | exgcd | jacobi |
|---|---|---|---|
| 4097–16384 | 0.837 | 1.022 | 0.840 |
| 16385–32768 | 0.921 | 1.152 | 0.919 |
| 32769–92682 | 0.999 | 1.243 | 0.996 |

和 GMP 6.3.0（同频）：gcd 513–4096 0.462、4097–23170 0.305；exgcd 0.373、0.251；jacobi 0.475、0.315。

第二批（run_1031e.sh，7 个规格都过了卫生检查；第一批的 6 个参照运行已标 hidden）。同频、同样的输入组数：

| 段（limb） | 1–2 | 3–8 | 9–64 | 65–512 | 513–4096 | 4097–16384 | 16385–32768 | 32769–92682 |
|---|---|---|---|---|---|---|---|---|
| gcd v4-1031d ÷ v3 | 1.024 | 0.996 | 0.997 | 1.005 | 0.901 | 0.817 | 0.909 | 0.988 |
| exgcd v4-1031e ÷ v3 | 0.724 | 0.914 | 0.908 | 0.921 | 0.914 | 1.020 | 1.151 | 1.240 |
| jacobi v4-1031d ÷ v3 | 0.939 | 0.974 | 1.001 | 1.016 | 0.902 | 0.842 | 0.919 | 0.994 |
| gcd ÷ GMP | 1.333 | 0.800 | 0.670 | 0.643 | 0.460 | 0.320 | 0.282（到 23170） | |
| exgcd ÷ GMP | 0.926 | 0.863 | 0.719 | 0.583 | 0.371 | 0.257 | 0.224 | |
| jacobi ÷ GMP | 1.637 | 0.845 | 0.705 | 0.683 | 0.469 | 0.323 | 0.280 | |

1–2 limb 对 GMP 慢是一次服务调用和裸 mpz 调用之比（v3 也是 1.30 / 1.71）。报价 ÷ v3（B/limb）：gcd、jacobi 1K 以上
0.48–0.57（1024 以内不用帧，0），exgcd 0.08–0.97。exgcd 的 v4 进程各有约 940 次非自愿上下文切换（1031d 时 1358–1778），
卫生检查通过，原因没查。

## 剖析（gcd_prof.cpp：plan/gcd.cpp 加阶段计时的副本，一个 CPU）

| | 调整 | 合成 | 叶（头矩阵） | 除法步 | 余因子行 | 另一个余因子 |
|---|---|---|---|---|---|---|
| gcd 16384 | 33 % | 18 % | 41 % | 2 % | | |
| gcd 65536 | 38 % | 22 % | 35 % | 2 % | | |
| gcd 262144 | 44 % | 24 % | 28 % | 2 % | | |
| gcdext 65536 | 29 % | 18 % | 26 % | 2 % | 19 % | 4 % |

调整（四个乘积，a、b 的低段各用两次）和合成（八个乘积，每个元素用两次）在大尺寸占三分之二，这是 v3 的谱上点积针对的；
gcdext 另有余因子行的四个乘积（v3 的延迟列）。

## 探测（一个 CPU，同一组输入和 v3 交替，二进制不保留）

- gcdsmall_probe：小 GCD / Jacobi 和 v3 的 sbn3_gcd_small / sbn3_jacobi，3–1024 limb：gcd 0.990–1.017，jacobi
  0.973–1.026。
- gcdbig_probe：sbn4::gcd 和 sbn3_gcd，结果相同：1K–16K 0.85–0.91，32K 0.97，65K 1.02，131K 1.07；报价约 90 B/limb
  （v3 约 156）。
- extjac_probe：jacobi 1.5K–16K 0.86–0.92，65K 1.03；gcdext 16–64 limb 0.89–0.95，200–768 limb 曾到 1.93（全程
  Lehmer），改成 HGCD 后见下；4K–8K 持平，16K 1.08，65K 1.23。
- extfinish_probe：gcdext 的 Lehmer / HGCD 切换：HGCD（finish 64）在 128 limb 是 Lehmer 的 0.92，768 limb 0.49；
  finish 64 和 96 差 1 % 以内。
