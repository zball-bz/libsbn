# log(n)（n 是一个字以内的整数）：算法调研（2026-11-03）

主人 2026-11-03："做Log(n)（n 小(limb-size)整数）的公式生成和优化代码……你先调研2的算法"

只是调研，没有写代码。y-cruncher 只做了静态字符串检查，并以 10^4 位运行它的 log(n) 看它选的公式（每次几毫秒；它的二进制没有改动、没有挂钩）。

## 1. y-cruncher 怎么做

**文档**（formulas.html、custom_formulas_list.html、binary-splitting-library.html）：
- 从 v0.6.1 起，任意小整数的 log 用 Machin 型公式："table-lookup along with a branch-and-bound search on several argument reduction formulas"。
- 整数参数的范围写的是 [2, 2^32)。实测 2^31 − 1 可以，3000000019、4292870399、4294967291 都报 InvalidParametersException。
- log 2、log 3、log 5 有专门的公式（log 2 默认 Zuniga 2024-ii），不走 Machin。
- ArcCoth 是 CommonP2B3 级数，代价按 4 / log(x²) 计。非整数的 log 用 AGM，文档说"very slow"。

**二进制里的名字**（`strings`）：
- `LogMachinFormula::find_formula()`；
- `Primary Machin-like Formula (`、`Secondary Machin-like Formula (`；
- `ArcCoth_BSR_End_small()`、`ArcCoth_BSR_End_large()`、`ArcCoth_BSR_End_PQR2()`：小 x、大 x 各有专门的叶端；
- `FormulaS_ArcCoth_uW()`。

**它选的公式**（`yc_terms.txt`）：10^4 位时每个级数的项数是 余量 × 10^4 / (2 log₁₀ x)。余量 1.016 由 x = 251 定，由此反推 x，再用 x ± 1 的分解确认：

| n | 级数 | x |
|---|---|---|
| 7 | 4 | 251、449、4801、8749（{2,3,5,7} 的公式） |
| 11 | 4 | 65、485、769、19601（{2,3,5,7,11} 上 4 个关系，张成里有 log 11） |
| 13、17、97 | 5 | 上面的 4 个 + 8191、11663、18817（x² − 1 = 7-光滑 × p^e） |
| 101、1009 | 5 | 4 个 + 1009（1010 = 2·5·101）、2017（2018 = 2·1009） |
| 65537 | 4 | 26、4801、8749（log 2）+ 131073 = 2p − 1 |
| 2^31 − 1 | 4 | 26、4801、8749 + 2^32 − 1 |
| 1000003 | 6 | {2,3,5,7} 的 4 个 + 2000007（2000008 = 2³·53²·89）+ 500001（500000 = 2⁵·5⁶，500002 = 2·53²·89） |
| 999999937 | 8 | 4 个 + 4 个 x 约 2.4·10^7 到 9.5·10^8 的项（p − 1 = 2⁶·3²·13·83·1609，p + 1 = 2·7²·10204081） |

- 结构：一个基表（log 2 的 3 项，或 {2,3,5,7} 的 4 项），每个大素数 p 加一个 x ≈ 2p 的 acoth 项（log p = log(p ∓ 1) ± 2 acoth(2p ∓ 1)），对 p ± 1 的大因子递归。
- 只用 acoth 级数。每个级数做完立即一次大除法（输出里每个 Series 后都有 Large Division）。
- 我写的 `machin-secondary` 这个名字它没认，打印的还是 Primary，所以副公式没看到。

## 2. 文献里的两条路线

**Machin 型 acoth 公式**（Johansson 2022，arXiv:2207.02501）：
- 2 atanh(1/x) = log((x+1)/(x−1))，所以候选 x 是 x² − 1 为 P-光滑的整数。
- Størmer 定理保证这样的 x 有限多。Lehmer 1964 把问题化成 Pell 方程。Luca–Najman 给出了全部 97-光滑的 x：16223 个，最大 19182937474703818751 ≈ 2^64.06。Conrey–Holmstrom–McLaughlin 2013 的启发式 20 分钟找到 100-光滑的 13333 个（少 37 个），200-光滑的 346192 个。
- 选法：x 从大到小扫，指数向量线性无关就收下，凑满 n 个求逆。Lehmer 测度 μ = Σ 1/log₁₀ x：{2,3,5,7} 的 {251, 449, 4801, 8749} 是 1.319（比 {2}、{2,3}、{2,3,5} 都低）；只要 log 2 时 {26, 4801, 8749} 是 1.232。
- 他明说 μ 高估了大 x 的好处："dominated by the top-level multiplications which are independent of the number of leaf nodes"。

**Zuniga 的 Ramanujan 型级数**（arXiv:2506.08245、2506.10321，2025）：
- log(u/v) 的一个级数，项比 ρ = (u−v)⁶ / (108 u² v² (u+v)²)，多项式 2 次。形状正是我们 `log2_zuniga` 的形状：Q = c(6k−1)(6k−5)，R = c'·k(2k−1)，P 线性。
- 同一个关系 (x+1)/(x−1) 用它，每项约 6 log₁₀ x 位，acoth 是 2 log₁₀ x。按 4d / ln(1/ρ) 的模型代价是 acoth 的约 2/3。
- 单个素数的做法：log p = (a log 2 + log(p^b / 2^a)) / b，取 p^b / 2^a 靠近 1。y-cruncher 自带的样例公式就是这样，例如 log 7 = 3 log 2 − S(7/8)，代价 0.4408 + 0.9679 = 1.409。
- 多个 log 一起：在 b 位以内暴力或 LLL 搜关系。
- log(10) 的 2·10^12 位纪录（Milla，2025-06）用的是他的双级数。

## 3. 代价模型

- y-cruncher、Zuniga 的 Cs = 4d / ln(1/ρ)，是渐近模型：假定节点的位长被多项式部分主导。
- 按位长粗算，acoth(x) 每层的总位长约 N·(2 + 1.5 log₂ n / log₂ x)，n = N / (2 log₂ x) 是项数：
  - 第一部分（x 的幂，约 2N）不随 x 变，是每个级数的底价；
  - 第二部分才是模型算的。
  - x = 251、10^9 位时第二部分约 5.2，x = 2^32 时约 1.1。所以大 x 的项不便宜，项数要少（Johansson 的说法）。
- 分子常数也算在底价里：(位数(c_Q) + 位数(c_R)) / log₂(c_Q / c_R)。所以 u − v 大的关系很贵：例如 p 附近最近的光滑数，d ≈ 2^47 时约 6.5 倍底价。光滑关系要用 u − v 很小的（x ± 1 型）。
- 约分会进一步改变多项式部分的代价（Zuniga 型的 k(2k−1)、(6k−1)(6k−5) 跨项有公因子）。所以排名应当用我们引擎自己的估计（account：同一棵树的乘积代价、约分、除法），不用 μ 或 Cs。

## 4. 建议的生成算法

1. 分解 n（< 2^64）：试除 + Pollard–Brent ρ + 64 位确定性 Miller–Rabin。
2. 关系池：
   - 小素数：97-光滑 x² − 1 的表（可离线重算；只存选出来的公式或者表本身，约 16223 × 16 字节）；
   - 大素数 q：x = 2q ∓ 1、2q² − 1、kq ± 1（k 小）等 u − v 小的关系，对新出现的大因子递归（y-cruncher 的分支定界）；
   - 可选：LLL 搜几个大素数一起的关系。
3. 选集合：目标是 n 的指数向量落在所选关系的张成里（不需要每个 log p，例如 log 2 用 3 个关系、log 11 用 4 个）。先用便宜的模型（底价 + 多项式部分）剪枝，前几名用引擎的 account 在目标位数下定。
4. 每个关系选级数：acoth(x) 或 Zuniga 型（同一个关系，2 次多项式，约 2/3 的项数），按代价选。log 2 有现成的 Zuniga 2024-ii。
5. 输出：一组 (series_term, 有理系数)，交给常数层现有的多分量机制（像 `log2_machin`）。两组互不相交的关系就是主、副公式（验证用）。

## 5. 对引擎的要求（和第 1 件事——整理架构、叶层后端化——有关）

- 常数超过 64 位：x = 2p ± 1 到 2^65，2p² − 1 到 2^129；Zuniga 型对 64 位的 u、v 有 108 u²v²(u+v)² ≈ 2^390。现在 `cofactor` 和 α 都是 uint64。
- a(k) 的系数超过 int64：Zuniga 型 P 的系数约 u⁴ ≈ 2^256。差分表从模 2^(64W) 的系数起表，本来就能接受大系数；直接路径和 `diff_part_bits` 要改。
- 4–8 个独立级数：可以分到团队的不同部分上同时跑（y-cruncher 是一个接一个），每个级数一次除法。
- y-cruncher 对 acoth 的小 x、大 x 有专门的叶端。我们的精确叶批是通用的，大 x 时叶部分宽度上去，差分表照样适用。

## 6. 下一步要先量的

- 我们引擎里 acoth(x) 和 Zuniga 型级数在 10^8–10^9 位时的实际代价随 x 怎么变（底价、多项式部分、约分），用来定代价模型。
- 用它比较：同一个关系用 acoth 还是 Zuniga 型；log 7、log 11、log 1000003 按 y-cruncher 的公式和按我们生成的公式。

## 7. 文件

- `yc_terms.txt`：y-cruncher 每个 n 的级数项数（10^4 位，单线程）；`yc_run.cfg`：用的配置（Argument、Algorithm 每次替换）。
