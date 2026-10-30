# GCD、扩展 GCD、Jacobi 的移植（2026-10-31）

主人 2026-10-31："可以合并了，之后我们做一下gcd/exgcd/jacobi的移植吧"。分支 `gcd`（libsbn_v4-gcd，从 main 2713b49f）。
设计和结论见 `docs/design/gcd.md`。

## 版本

| 版本 | 代码 | 内容 |
|---|---|---|
| v4-1031d | 7a5a86910fcddc6d（drivers/perf_gcd_v4-1031d.json） | 第 1–6 步：v3 的字内核；GMP 结构的 HGCD（leaf 96、finish 768，普通乘积）；gcdext（GMP mpn_gcdext 的一行余因子，Lehmer 到 112 limb，HGCD 的 Lehmer 收尾 64）；Jacobi（HGCD + Möller 状态） |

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

结果：（待填）

## 探测（一个 CPU，同一组输入和 v3 交替，二进制不保留）

- gcdsmall_probe：小 GCD / Jacobi 和 v3 的 sbn3_gcd_small / sbn3_jacobi，3–1024 limb：gcd 0.990–1.017，jacobi
  0.973–1.026。
- gcdbig_probe：sbn4::gcd 和 sbn3_gcd，结果相同：1K–16K 0.85–0.91，32K 0.97，65K 1.02，131K 1.07；报价约 90 B/limb
  （v3 约 156）。
- extjac_probe：jacobi 1.5K–16K 0.86–0.92，65K 1.03；gcdext 16–64 limb 0.89–0.95，200–768 limb 曾到 1.93（全程
  Lehmer），改成 HGCD 后见下；4K–8K 持平，16K 1.08，65K 1.23。
- extfinish_probe：gcdext 的 Lehmer / HGCD 切换：HGCD（finish 64）在 128 limb 是 Lehmer 的 0.92，768 limb 0.49；
  finish 64 和 96 差 1 % 以内。
