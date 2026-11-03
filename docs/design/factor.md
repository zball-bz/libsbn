# 分解：小整数先做，通用库留好位置

状态：2026-11-03 起草。

主人 2026-11-03：
- "先做小整数的分解；通用分解库我觉得在完成fp特殊函数的实现以后再回头做（或者找一个空闲时间做）。所以接口空间要给到"
- "之后要做ECM的话，因为优化问题（需求多项式多点求值），我们还需要一个多项式库，是不是也放在nt底下，还是单独做poly？factor正常情况下放在nt底下是合理的，但是factor本身是个大项目"
- 定长模环的 N 上限 16（1024 位）"够了"
- "感觉可以马上做，因为Hurchalla做了一个specialized ECM for <=128bit number。我们可以把这个界缩紧一点，做<=104bit的factorization，这个应该基本上可以cover所有库里自己的需求了。"

参考：
- 主人以前的 libfact（zfactor）：定长 `UInt<N>`、按 N 生成的 ADX CIOS、Edwards ECM、多项式第二阶段（用 FLINT）、BPSW、SIQS 骨架。
- Hurchalla 的 EPR：到 128 位；大的用 ECM，较小的用 ρ-Brent，前面试除，判素用确定性 Miller–Rabin 加哈希表。ECM 源自 Buhrow 的 micro-ECM，用 Montgomery 曲线、Suyama σ、只算 x 的 PRAC 链。B1 按位数取 47–205，B2 = 25·B1，第二阶段小步大步，D = 60。全是标量。

## 1. 放在哪

| 目录 | 内容 | 层 |
|---|---|---|
| `nt/` | 字的数论：u64 的 Montgomery、104 位以内的 8 道 IFMA 模环、判素、**104 位以内的分解**、光滑判定、模 p 开方、多项式求根、筛法 | core 之上、plan 之下 |
| `poly/`（以后） | 多项式库：Z、Z/pZ（字素数）、Z/nZ（n 为 N limb）上的乘法、子乘积树、多点求值、插值、幂级数 | plan 之上，和 series 同级 |
| `core/mont/`（以后） | N limb（N ≤ 16）的模环内核 | core |
| `factor/`（以后） | 通用分解：ρ、p−1、p+1、ECM（含多项式第二阶段）、SIQS、选方法的策略；用 nt、core/mont、poly 和 plan 的乘法 | plan 之上 |

多项式库单独做，原因：
- 它的乘法要用 plan 层的大整数乘法（Kronecker 代入）和 NTT48 的存储频谱，所以只能在 plan 之上，不能放进 nt。
- 用它的不只是 ECM，还有 p−1 的第二阶段，以后可能还有 fp 特殊函数里的级数和多项式运算。

通用分解也单独做（`factor/`）；104 位以内的放在 nt 里，因为它全是字的运算，库里其他地方（log(n) 的生成器、series 的常数）都要直接用。

## 2. 接口（给通用库留位置）

**现在做的**（`nt/factor.hpp`，S 级：只用栈，不会失败）：
- `unsigned factor_word(u128 n, word_factor *out)`：n < 2^104。
  - 返回不同素因子的个数，按素数从小到大写进 `out`。
  - 每项 {p, e, proof}。
  - 最多 22 项：前 23 个素数之积已超过 2^104。
- `void factor_words(const u128 *n, size_t count, word_factor *out, unsigned *counts)`：批量。8 道放不同的 n，吞吐量更高；以后 SIQS、NFS 的余因子分解和 log(n) 的关系搜索都用得上。
- `bool is_prime_word(u128 n, proof *how)`。

**共用的类型**（通用库以后照用）：`enum class proof { proven, probable, composite_unfactored }`。
- proven：n < 3.3·10^24 时由确定性 Miller–Rabin 证明（前 13 个素数作基，Sorenson–Webster）。
- probable：更大时只有 BPSW。
- composite_unfactored：只有通用库在给定的工作量内分不完时会出现。

**以后通用库的接口**（名字先占住）：
- `factor::factor_query(limbs, effort, limits, plan)`：纯函数，报价精确。
- `factor::factor_execute(plan, exec, n, out)`：在帧和团队上执行。
- 结果的大因子放在调用者给的 limb 存储里，项里记 offset 和长度。

## 3. 内核

1. **u64 的 Montgomery**（`nt/word.hpp`，标量）：
   - 上下文 {n, n′, R² mod n}；mul、sqr、redc，正逆元的 REDC 变体（只要一次比较）；
   - 带窗口的乘方。
   - 现有的 `mulmod`、`powmod` 用 u128 取模，每次要一条除法，判素会改用这里的 Montgomery。
2. **8 道 IFMA 模环**（接口 `nt/backend.hpp`，实现 `nt/avx512/lanes.hpp`）：
   - 2^52 基数，D = 1 位（n < 2^52）或 2 位（n < 2^104）；
   - 每道有自己的模数和 n′，所以"同一个 n 的 8 条曲线"和"8 个不同的 n"共用同一套内核；
   - 运算：mul、sqr、加、减、按掩码选择、判零、相等比较、进出 Montgomery 形式。
   - 惰性约简的范围和留出的空位在实现时按证明定。
   - 另有一个可移植的标量参照实现：门用它对照；以后没有 IFMA 的目标也先用它。
3. **整除测试**：用逆元乘法判断是否整除（Warren、Mayer 的做法）；u128 以内，8 个素数一组。
4. **u128 的整数开方、开 k 次方根**（排除完全幂）、u64/u128 的 gcd。
5. **ECM 的曲线运算**：只算 x 的 xDBL（2M + 2S + 1 次乘常数）、xADD（4M + 2S）、阶梯和 PRAC 链。写在 8 道模环的接口之上，代码本身可移植。

## 4. 算法（n < 2^104）

1. 试除到一个小界（按测量定，约 2^10 量级），剥 2 的幂。
2. 判素：
   - n < 2^64：确定性 MR，7 个基放在 8 道里一趟乘方做完；
   - n < 3.3·10^24（2^81.5）：前 13 个素数作基，分两趟（Sorenson–Webster；前 12 个只到 3.19·10^23，即 2^78.1）；
   - 更大：BPSW（基 2 的 MR 加强 Lucas）。
3. 排除完全幂。
4. 分裂：
   - 较小的 n 用 ρ-Brent（加 EPR 的"先空跑一段"，两条序列交替）或 Lehman；
   - 较大的 n 用 ECM：8 道是同一个 n 的 8 条曲线，Montgomery 曲线加 Suyama σ，第一阶段用预先算好的 PRAC 链（生成器在 `tools/nt/`，产物进 `nt/gen/`），第二阶段小步大步。
   - 分界、每个位数的 B1/B2/曲线数，先用 micro-ECM 的表起步，再按测量调。
5. 对分出的两部分递归。

**开关**（所有已知的优化一开始就做，开关加探针）：
- 曲线：Montgomery 对 Edwards；
- 第一阶段：PRAC 对阶梯；
- 第二阶段的 D；
- 小 n 的方法：ρ、Lehman、SQUFOF；
- 8 道 IFMA 对标量。

## 5. 验证和对比

**门**：
- 每个结果的乘积等于 n，每个因子判素正确。
- 输入覆盖：
  - 每个位数的平衡半素数（最难的情况）；
  - 随机数；
  - 素数的幂；
  - Carmichael 数和强伪素数（判素的反例）；
  - 2^104 附近的边界。
- 8 道和标量参照逐位相同。

**基准**（bh 新运算 factor_word）：
- 每个位数（16–104，按 1/16 倍频程）上平衡半素数和随机数每个 n 的平均时间，以及批量的吞吐量。
- 对手：EPR（hurchalla/factoring）、yafu 的 micro-ECM、FLINT 的 `n_factor`、PARI。

## 6. 顺序

1. u64 的 Montgomery 和判素（替换 `powmod` 的取模），加门。
2. 8 道 IFMA 模环（D = 1、2）和标量参照，加门。
3. 判素（8 个基、8 个候选）和 `is_prime_word`。
4. 试除、完全幂、ρ、ECM、`factor_word`、`factor_words`，加门。
5. 和 EPR、micro-ECM 比较，按测量调参数和分界；上 bh。
6. 接进 log(n) 的生成器：分解 n 和 p±1，以及关系搜索时的批量判定。
