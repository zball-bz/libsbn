# 整数开方：fsqrt_residue（2026-10-29）

主人 2026-10-29："先合并吧。之后我们做sqrt你怎么看？这个是否必须得mul back了？(fsqrt似乎不适合获得residue?)"，
随后"可以，开始吧"（对"照搬 fdiv_residue 的结构：fsqrt 加保护 limb 做判定，余数在环上、小尺寸用低半积，只在需要时算；
接口仿照除法"的回答）。

## 1. 做法

a 有 na 个 limb（最高 limb 非零），m = ⌈na/2⌉，s = ⌊√a⌋ 有 m 个 limb，r = a − s² ≤ 2s 有 m + 1 个 limb（最高 limb 0 或 1）。

- **估计**：fp 开方取 k = m + 1 个 limb，leps = −62（sqrt_need = ⌈na/2⌉ + 1），|z − √a| < 4/B；截到格点 B⁻¹
  （整数部分下面多一个保护 limb）后 √a ∈ [Z − 4/B, Z + 5/B)。
- **判定**（plan/residue.hpp guard_settle，和除法同一个）：保护 limb g ∈ [16, B − 17] 时 ⌊√a⌋ = ⌊Z⌋，而且 a 不是平方数。
  否则取最近的整数 sc，它有 m + 1 个 limb：√a 离 B^m 不到 16/B 时（a 的顶上全是 1）进位成 B^m。
- **余数**：r = a − sc²，|r| ≤ 2 sc + 1 ≤ 2B^m + 1 < B^(m+1)/2，所以 mod B^(m+1)（sc 的平方的低 m + 1 个 limb）或
  mod B^L − 1（环，L ≥ m + 1）就唯一确定 r，最高位就是符号。r < 0 时 s = sc − 1、r ← r + 2sc − 1：低积是
  (X + 2sc − 1) mod B^(m+1)，环是 (X + 2sc) mod B^(m+1)（plan/sqrt.cpp settle_root）。
- **要不要乘回（主人的问题）**：fsqrt 不给余数（Karp–Markstein 的最后一步里算过 a − s₀²，但那是半长的 s₀，不是整个
  余数），所以余数是一次平方：
  - sqrtrem 总要算（余数是输出）；
  - sqrt 只在保护 limb 判不了时算（随机输入约 2⁻⁵⁹ 的概率；平方数和它的邻居总要算）；
  - sqrtexact（调用方保证 a 是平方数）取最近的整数，不算。

  平方比除法的乘回便宜：只有一个操作数，PQ16 环上的平方是两次变换（core::mul_pq16_cyclic，a == b），不存谱。

## 2. 接口

`api/sqrt.hpp`（数值部分，0 ≤ r ≤ 2s）：
- `sqrtrem(e, s, r, a, na)`：s = ⌊√a⌋（m 个 limb），r = a − s²（m + 1 个 limb）。
- `sqrt(e, s, a, na)`：只要根；余数只在保护 limb 判不了时算。
- `sqrtexact(e, s, a, na)`：调用方保证 a 是平方数（否则 s 不确定）。

a 可以有前导零 limb，na ≥ 1；s、r 不和 a、彼此重叠。到 398 个 limb（plan::sqrt_small_max）为止不用帧、不会失败；更长的
走查询，帧不够时 insufficient（needed = 报价），s、r 不动。先规划后执行：plan::sqrt_query / sqrt_execute（contract 05：
查询纯函数、精确报价，执行不失败），sqrt_describe。

## 3. 方法

| 长度 na | 方法 | 余数 |
|---|---|---|
| ≤ 2 | word：double 开方，128 位上一步 Newton，至多两步修正 | 寄存器里 |
| 3、4 | word：先规格化 A = a·4^c，顶上两个 limb 的字开方 (s₁, r₁)，再做一步 Zimmermann（Karatsuba 开方）：q = ⌊(r₁B + A₁)/(2s₁)⌋（q ≥ B 时根就是 s₁B + B − 1），t = (s₁B + q) >> c，用 a − t² 至多退一步 | a − t² 直接算 |
| 5 … 398（一次调用） | S 级内核的 fp 开方（内联），不查询、不用帧 | sc 的平方取低 m + 1 个 limb：u52 低积到 160 个 limb，以上按 sqrlo 表，帧在机器栈上的 4 KB 里 |
| 其余（single） | fp 开方的路由（S 级内核到 512、km、km_root…） | m + 1 < 600：sqrlo（plan::mullo）；以上 PQ16 环上的平方；没有 PQ16 形状装得下时（约 10 万 limb 起）NTT48 Flat 环上的平方 |

Zimmermann 的一步：P. Zimmermann, "Karatsuba Square Root", INRIA RR-3805, 1999（自己写的代码，没有用 GMP 的）。

## 4. 共享模块 plan/residue

除法的余数引擎和判定原样搬进 `plan/residue.{hpp,cpp}`：grid_limbs、guard_settle，residue_plan（低积 / PQ16 环 /
NTT48 环），residue_prepare / residue_of 和三个报价函数。开方加了"平方"计划：PQ16 环不做 v 的正变换也不存谱，直接
core::mul_pq16_cyclic（团队宽度时 mul_pq16_cyclic_team）；NTT48 环按平方查询（ntt48_query_ring 多了 square 参数，默认
false）。除法的计划、检查和计数都不变（div_gate：3402 例，277772 项检查）。

## 5. 实测（固定频率 4.55 GHz，`bench/runs/2026-10-29_sqrt/probe.cpp`，每次调用含查询和执行）

对 fsqrt（同长度 m + 1 个 limb 的 fp 开方本身）的倍数，几何平均（最大），res2.tsv：

| na | sqrt（只要根） | sqrtrem |
|---|---|---|
| 3–64 | 1.10（1.19） | 1.47（1.69） |
| 65–512 | 1.05（1.12） | 1.45（1.63） |
| 513–4096 | 1.07（1.20） | 1.44（1.74） |
| 4097–65536 | 1.02（1.06） | 1.27（1.31） |
| 65537–140000 | 1.02（1.04） | 1.27（1.29） |
| 140001–524288 | 1.02（1.05） | 1.27（1.32） |

（res2 量的时候环的门槛还是 384、na 3 和 4 还没有 word；这两处后来按下面的数改了。）

- **环上的平方**：比原来"存 v 的谱再乘 u"（三次变换）少 5–10 %：大尺寸 sqrtrem/fsqrt 从约 1.37 降到 1.27（res.tsv →
  res2.tsv）。
- **低积和环的分界**：431–513 个 limb 低积快 2–4 %，610 持平，725 起环快 2–7 %（pts5.tsv：na 1024 低 9.28 µs、环
  9.46；1218 持平；1448 环 17.63、低 17.79）→ sqrt_ring_min = 600。PQ16 形状装不下时 NTT48 环的平方是低积的 0.84–0.94。
- **小尺寸**（pts5.tsv）：na 1、2：sqrtrem 4.3、7.5 ns；na 3、4（Zimmermann 一步）：sqrt 21 ns、sqrtrem 22 ns（原来 fp
  开方加低积 39、54 ns）；na 5–8：sqrt 42–52 ns，sqrtrem 55–66 ns。不用帧的路径（small4.tsv 对 small.tsv）：na 3–64
  的 sqrtrem 从 fsqrt 的 1.6–2.5 倍降到 1.3–1.6 倍。
- **余数的平方在 192–398 个 limb 最贵**：fsqrt 的 0.4–0.6（sqrlo 的 97–200 limb）。
- **Zimmermann 递推到 16 个 limb（主人 10-29："都做了"）**：一般的递推（顶上一半的根和余数递归求，q 和余数 u 用
  128/64、3/2 字除法或学校法，R = uβ + A₀ − q²，规格化后 t = S >> c）。kara_ab2.tsv（两个库交替 ABAB，一次调用接口）
  对 fp 路径：sqrtrem na 3、4 是 0.77、0.63，na 5–16 是 1.0–1.44 倍；sqrt na 5–16 是 1.16–1.81 倍。na 4 上一般递推
  34 ns，专门的两 limb 一步 22 ns（一般长度的记账、间接调用和最后的平方）。GMP 自己的 dc_sqrtrem 在 na 6–16 和我们的
  fp 路径差不多（第 5 节末的粗比），这一段 Karatsuba 递推不再有收益：只保留 na 3、4 的一步，一般递推的代码没有留下。

### bh：和 GMP 6.3.0（zen3 构建）比（10-29 晚，主人："都做了"）

bh 的 sqrtrem / sqrt / sqrtexact（bh 分支 sqrt-ops），x = 被开方数的 limb 数，W1，固定频率 4.55 GHz，1/16 倍频程到 2^20，
每点 3 个进程。我们：perf_sqrt_v4（bench/ops/sqrt.cpp）；GMP：同一个 harness 上的 mpn_sqrtrem
（bench/runs/2026-10-29_sqrt/gmp_sqrt.cpp，sqrt、sqrtexact 用 rp = NULL；GMP 没有只对平方数的开方）。输入和检查相同。
版本 v4-1029i（code 40cb889c），sqrtrem 后来是 v4-1029j（6f1757ba：余数的平方到 5 个 limb 用 basecase 平方内核）。

| na | sqrtrem | sqrt | sqrtexact |
|---|---|---|---|
| 1–4 | 0.75 | 0.78 | 0.71 |
| 5–16 | 0.84 | 0.73 | 0.65 |
| 17–64 | 0.64 | 0.61 | 0.48 |
| 65–256 | 0.53 | 0.58 | 0.37 |
| 257–1024 | 0.31 | 0.29 | 0.18 |
| 1025–4096 | 0.25 | 0.28 | 0.18 |
| 4097–16384 | 0.16 | 0.17 | 0.12 |
| 16385–65536 | 0.13 | 0.13 | 0.10 |
| 65537–262144 | 0.13 | 0.13 | 0.10 |
| 262145–1048576 | 0.15 | 0.15 | 0.11 |

（我们 ÷ GMP，跨次比较，几何平均。）逐点：sqrt、sqrtexact 没有输的点；sqrtrem 只在 na 6、8 输（1.05、1.10；v4-1029i
时 6、7、8 是 1.23、1.03、1.16）。GMP 自己：sqrtrem ÷ sqrt 1.07–1.50，我们 sqrt ÷ sqrtrem 0.64–0.96（余数在大尺寸占
sqrtrem 的 20 %）。sqrtexact ≈ sqrt（0.95–1.03）。

**na 5–8 的余数平方**：u52 低积换成 core::sqr_fixed（ab.py 成对随机布局，5 轮，ab_fixed）：sqrtrem 在 5、6 个 limb
0.876、0.859，7、8 是 0.96，9–24 在 ±2 % 内，所以只用到根 5 个 limb。不同构建之间同一路径会差到 14 %（代码布局；na 16 和
na 4 上看到），所以这里的判断只用成对布局的 A/B。

**平滑**（performance_metrics.py，curve_*.json / metrics_*.json）：相邻步长 p95 sqrtrem 0.060、sqrt 0.063、sqrtexact
0.054（GMP 0.149）；最大的台阶在方法和路由的切换：na 2→3 和 4→5（字开方 → 一步 Zimmermann → fp 开方，na 4 是 27 ns、
na 5 是 46–54 ns；na 5 对 GMP 仍是 0.86），fsqrt 的 S 内核在 k 54/55 和 60 附近（na 103→108 降，117→123 升 21 %），
fsqrt 的路由在 k ≈ 600（na 1166→1272 两步各 +18–20 %），sqrtrem 在 2^18（环）+16 %。前两类以外都是 fsqrt 本身的台阶。

## 6. 门（tests/gate/sqrt_gate.cpp，1.8 s）

s² + r = a、0 ≤ r ≤ 2s 精确判定（根 500 limb 以内用参考乘法，以上模两个新素数）。
- **强制方法**：每种方法（word 到 4 个 limb，single 任何长度）× 每种余数（规则的、低积、环），包括环门槛两侧、
  NTT48 环（115001 个 limb 的根）。
- **输入**：随机（8 种填充：全 1 即 B^(2m) − 1，最近的整数进位到 B^m；B 的幂）、平方数 t²（sqrtexact）、t² − 1 和
  t² + 2t（最大余数）、t² ± d（d < B^j，从判不了的区间到它外面）；两个 limb 的根的 t² − 2 … t² + 2、t² + 2t 4000 组，
  对照 single。
- **帧与接口**：帧正好等于报价、末端是 PROT_NONE 页，不分配内存，帧复原；报价少一个字节时 insufficient 且 needed 正好
  等于报价。一次调用接口带前导零 limb；团队宽度 4。
- **变异**：检查器抓到每个例子上根加 1 和余数加 1；故意改坏的五处修正（低积和环的 −1、判定、q 的截断、退一步）都被抓到。

## 7. 以后可做

- na 6、8 的 sqrtrem 还慢 GMP 5–10 %：run_small 的固定开销（保护 limb 的格点、判定、拷贝约 5 ns）和余数的平方
  （低半）还能省几 ns。
- fsqrt 的台阶（S 内核 k 54/55、60 附近，路由 k ≈ 600）也在整数开方的曲线上。
- na 5–10 的余数：fp 开方之外的那次平方（sqrlo 5–6 limb）占 sqrtrem 的 0.25–0.3；fp 内核最后一步若能顺带给出余数，
  这一段才有明显的收益。
- 192–398 个 limb 的余数平方（sqrlo）。
- 团队（MT）上的开方没有量。
