# 谱（变换）接口：一个操作数的正变换算一次、用多次

状态：2026-10-26 第 1–3 项完成（PQ16 存下的谱、计划层、inv 的 newton_spec 级，v4-1026j，§6），第 4 项的 div / sqrt KM 完成
（km_spec，v4-1026k，§6）；rsqrt 的 Halley 级、第 5–6 项待做。主人（fp-large §6.5）："Please make a proper spectrum(transform) API for this. I'm too dumb to figure
out the details, but you can reference y-cruncher for this." 计划的第 5 步（`fp-large.md` §5.2、§7）。

## 1. 参照和出发点

- **y-cruncher**（numberworld.org/y-cruncher/internals/multiplication.html）：所有乘法算法都实现一个"只做变换"的接口
  （基例、Karatsuba 假装实现，有一点开销），高层代码借它复用变换而不破坏封装；算法放在按处理器调过的表里，各有启用阈值；
  "要有逻辑判断复用值不值得"，"变换长度差太多就什么也省不下"；A 乘 B 和 C 省一次正变换，约 16.6 %（逆变换比正变换贵，
  实际少一点）。倒数复用 rn 的正变换：中间积把卷积缩短 1/3 之后，两个积的长度相同。YMP 的公开接口（ymp/LowLevel.h）只有
  整个积和部分积 [s, e)（s ≠ 0 时最低位 ±1），只做变换的接口"还不够好用，没有开放"。
- **v3**：PQ16 有 `forward_spectrum` / `apply_spectrum`（缓存的谱当保留的操作数）、环的缓存谱、低位前缀和尾部窗口
  （`libsbn_v3/src/instances/x86v4ifma/pq16.cpp`），NTT48 有拆开的 Flat 辅助函数和 MAC2；公开接口是一整套请求 / 描述符
  （`sbn3/product.h`：MUL/SQR/TMP/MAC2/LOW/HIGH、谱描述符、代、印章、绑定）。v4 移植时把这些都去掉了
  （`core/pq16/avx512/pq16.cpp`："no cached spectrum, no prefix or tail mode"；`core/ntt48/avx512/instance.hpp`），v3 的问题之一正是接口太重。
- **v4 的现状**（2026-10-26 读码）：PQ16 三条路径（`pq16_mul_core` + `pq16_conv_emit`、`ct_multiply`、`vx_multiply`，以及它们的环
  `cyclic_multiply`）都是"b 的正变换 → a 的正变换 → 点乘（吃掉 a、保留 b，融合在逆变换的叶子里）→ 逆变换 → emit"；正变换只依赖
  形状和操作数，线性积和环积用同一个正变换。NTT48 的正变换依赖整个计划（T、np、长度、折进一侧的比例），Flat 每个素数在 cache 里
  一次做完，存下来是 np·48 B 每个槽（约是积的 2.1 倍）；三元乘积放不进 CRT 的容量（3T 超过 48np）。

## 2. 接口（v4 的样子：计划值、查询、执行，帧来自 exec，契约 05）

只做 y-cruncher 意义上最小的那一种：**一个操作数存成谱，另一个操作数每次新算**（v3 的 apply_spectrum），线性积或环积，
emit 整个结果或者一个窗口。不做谱上的累加（PQ16 的点乘融合在逆变换里、包络没量过；NTT48 要另算 CRT 容量），不做三元乘积。

实现（`src/plan/spectrum.hpp`；核心 `src/core/pq16/pq16.hpp` 的 `pq16_forward` / `pq16_apply`）：

```cpp
namespace sbn4::plan {
enum class spectrum_kind : uint8_t { pq16 = 1 };   // 以后：ntt48_flat
struct spectrum_use { uint64_t an, bn; bool ring; };   // a（新算的，an 个 limb）乘存下的 b（bn 个 limb），环或线性
struct spectrum_plan {                // 计划值：48 B，类型固定、每个字节有定义
    uint64_t ring;                    // 变换的环长 L（limb）：环积 mod B^L − 1；an + bn <= L 的积就是线性积
    uint64_t spectrum_bytes;          // 一个存下的谱（页内偏移算在内）
    uint64_t table_bytes;             // 形状的表，一次 take（同一个计划的所有谱共用）
    uint64_t apply_bytes;             // 一次应用的帧，查过的用法里最大的
    uint32_t nfull, branch; uint8_t radix, recipe, bits, balanced, kind, reserved[3];
};
// 查询（纯的）：包络里点数最少、环至少 ring 个 limb、接受每一个用法的形状（同点数里按代价模型最便宜的）；没有就 unsupported。
status spectrum_query(uint64_t ring, const spectrum_use *uses, unsigned nuses, spectrum_plan &);
const core::pq16::Tables *spectrum_tables(const spectrum_plan &, frame &f);   // 表：一次 take，执行期间只读
void spectrum_forward(const spectrum_plan &, const core::pq16::Tables *, void *spec, const limb *b, size_t bn);
// r = a × b（线性：an + bn 个 limb）或 a × b mod (B^L − 1)（环：L 个 limb，规范），b 是存下的谱（不变）；和同一形状的
// mul_pq16 / mul_pq16_cyclic 逐位相同；草稿来自 e.stack（apply_bytes，退回）。
void spectrum_apply(const spectrum_plan &, const core::pq16::Tables *, const exec &e, limb *r, const limb *a, size_t an,
                    const void *spec, size_t bn, bool ring);
mul_info spectrum_describe(const spectrum_plan &);   // mul_describe 的说法：PQ16 fold、环、宽度 1
}
```

- **兜底**：没有 direct 这一种。用谱是每一级的方法（§4），查询说 unsupported（PQ16 不接受、残差精确、团队宽度 > 1）时那一级就是
  原来的方法，阶梯的代码两条路径都留着。
- **窗口**：PQ16 的 emit 是最便宜的一段（N = 16384 时 emit + 进位占乘法的 12 %），窗口省不了多少；先 emit 整个结果，
  阶梯自己取窗口（和现在的 mulmid 一样）。以后要省 fmul 高半的拷贝（262K–1M 上 3–8 %），再给 emit 加"只写 [lo, hi)"。
- **包络**：每一次应用都要满足它自己那一对的准入（`pq16_supported(shape, an, bn)`，环积用环的准入），和新算的积一样；
  存下的谱和新算的谱逐位相同，所以不需要新的扫描。查询时把用到的每一对都查一遍。
- **页内偏移**：引擎的两个谱放在页内 2048 / 2304（4K 别名，最多 7 %）；存下的谱按 2304 放（它是"b"的位置），新算的 a 按 2048。

## 3. 用户（fp 阶梯；`fp-large.md` §5.2）和估计的收益

| 用户 | 一级里的积 | 复用 | 估计 |
|---|---|---|---|
| inv 的 Newton 级 | 残差（[b_K, 0] × X，环）+ 修正（X × F_w，线性） | X 的谱用两次（两个积在同一个环长里：残差要 L >= K + 1，修正 n + kt = K <= L） | 6 次变换 → 5 次，−10..−15 %（量到：环紧的尺寸整次 −5..−14 %，§6） |
| div 的 KM | q₀ = a y、t = y r | y 的谱用两次 | −5..−8 % |
| sqrt 的 KM | s₀ = x y、t = y r/2 | y 的谱用两次 | −5..−8 % |
| rsqrt 的 Halley 级 | S = Y²、修正 Y × C_w | Y 的谱（平方要拷一份） | 小（两个积的长度差 1.5 倍） |
| fmul / fsqr | 高半 | 窗口 emit（以后） | 262K–1M 上 3–8 %，W16 的加速比 |

修正用整个 X（不截成顶上 kt 个 limb）：积 X × F_w 精确，误差界只会变好（`docs/proofs/fp-large.md` 的 §2.3 少一项截断）。

## 4. 选择（主人：200 limb 以上按实测分派）

用不用谱是每一级的方法：inv 的路由加一个方法（`newton_spec`），调优在同样的网格上和 `newton` 比（同一个进程、同样的种子），
赢了才进表。形状由查询给：环至少 K + 1 个 limb、两个用法都准入的点数最少的形状（同点数里按 `native_cost`）。PQ16 以上（NTT48 的区间）先不用谱，等第二步。

## 5. 实现顺序

1. PQ16：`forward_spectrum` 和三条路径（含环）的"b 是存下的谱"版本（v3 的做法，v4 的代码只是跳过 b 的正变换、把谱当 b 传进去）；
   门禁：每个准入形状的线性积 / 环积 / 平方，谱的结果和 `mul_pq16` / `mul_pq16_cyclic` 逐位相同，b 的谱用多次不变。
2. 计划层 `plan/spectrum.hpp`：计划值、查询（形状 + 每一对的准入）、表、正变换、应用、direct 兜底；报价。
3. inv 的阶梯用谱（`newton_spec`），A/B（同一进程，强制方法），调优，bh。
4. div / sqrt 的 KM、rsqrt 的 Halley 级（值得的地方）。
5. NTT48 Flat 的谱（v3 的 `flat_prepare_fn` / `flat_program_apply48` 还编译在 v4 里，没用）：按实测看存取 np·48 B 每个槽的代价
   能不能被省下的正变换抵掉。
6. emit 窗口（fmul 的高半）。

每一步：门禁、同一进程的 A/B、提交；用户可见的方法变了就进 bh。

## 6. 结果（第 1–3 项，2026-10-26，v4-1026j）

- **PQ16**：三条路径（PFA 的 `pq16_mul_core` + emit、`ct_multiply`、`vx_multiply`）加一个 `cached` 参数：有存下的谱时跳过 b 的
  正变换，把谱当 b 传进点乘；环积走同一个正变换（PFA 的环自己做 a 的正变换再 emit 成环）。门禁 `pq16_spectrum_gate`：每三个准入
  形状一个（加上每种编码的最后一个，环到 70000 limb），b 的谱一次，三个伙伴，线性 417 个、环 417 个（344 个折回）和新算的积
  逐位相同，谱不变，0.11 s。
- **inv 的 newton_spec 级**（证明 `fp-large.md` §2.8）：X 的谱给残差（b_K × X 在环上，L ≥ K + 1）和修正（F_w × X，线性，
  n + kt = K）；一级 6 次变换 → 5 次。调优（同一进程，第一遍只有顶一级换方法）：环紧的地方整次调用 0.91–0.95，环比 K + 1 大
  20–25 % 的带（2^m、1.25·2^m、1.5·2^m、1.75·2^m 刚过去的地方）1.02–1.09。路由按每级尺寸选（23 个区间，570..98K 交替）。
- **bh**（W1 hot，和 v4-1026e / v4-1026g 跨次比较）：inv 513–1K 0.996、1K–4K 0.949、4K–16K 0.916、16K–64K 0.912、64K–128K 0.930、
  128K 以上 0.988（只有下面几级在 PQ16 里）；逐点 0.86–1.015。fdiv 0.97–0.99（倒数是它的一部分）。W16 不变（0.99–1.00：团队上不用谱）。
- **div / sqrt 的 km_spec**（证明 `fp-large.md` §4.1、§5.1）：y 的谱给 q₀ = a_h y（s₀ = x_h y）和修正 y R_w，两个线性积，
  环 ≥ 2h；两个积 6 次变换 → 5 次，残差的积不变。调优 26i（26h 上重调 div、sqrt）：同样的交替（div 595..72K、sqrt 999..72K 大部分
  是 km_spec）。bh（W1 hot，v4-1026k ÷ v4-1026j / v4-1026i）：fdiv 1K–4K 0.976、4K–16K 0.969、16K–64K 0.962、64K–128K 0.972；
  fsqrt 0.981、0.969、0.965、0.972；128K 以上 1.00；W16 不变。比估计的 −5..−8 % 少：两个高半积只占这一级的约 40 %（倒数 /
  平方根倒数占一半）。
- **折回（5c，v4-1026l）**：用法分三种（`spectrum_mode`）：linear（整个积；环短 k 个 limb 时 mullo 补低位、`fold_bnm1`，精确）、
  ring（环上的积）、middle（中间积的窗口；环短时走 `mulmid_fold_window`：把 mulmid 的 PQ16 折回的拼装拆成回调，环上的积由
  存下的谱给）。形状不靠代价模型选（第一次试了一个模型：小尺寸的折回拼装被低估，<5K 全输），而是**取朴素积的路由在这个尺寸
  量出来的形状**（`mulmid_query` / `mul_query` 的 PQ16 环或折回）：调优已经比过"折回到小环"和"大一号的环"，谱沿用它的选择；
  路由不是 PQ16 时才用不折回的通用查询。门禁 `spectrum_gate`：环边界两侧每种用法、直接和折回，和参照积精确比较。
- **团队（5d，v4-1026m）**：PQ16 的团队路径（`core/pq16/avx512/mt.hpp` 的相位：skip_d 跳过 b 的正变换、D 用存下的谱；fwd_only 只做
  b 的正变换）给出 `pq16_forward_team`、`pq16_apply_team`，和单线程的逐位相同（`pq16_spectrum_gate`）。计划带宽度：取路由在
  这个宽度上的形状和 rank（形状在这个宽度上能拆时），团队上路由不是 PQ16 就不用谱。
- **bh（W1 hot，v4-1026m ÷ 步 5 之前的 v4-1026e / g / i）**：

  | 方法 | 513..1K | 1K..4K | 4K..16K | 16K..64K | 64K..128K | 128K..4M |
  |---|---|---|---|---|---|---|
  | inv | 0.968 | 0.912 | 0.884 | 0.878 | 0.897 | 0.985 |
  | fdiv | 0.993 | 0.946 | 0.924 | 0.912 | 0.913 | 0.991 |
  | fsqrt | 0.991 | 0.965 | 0.956 | 0.950 | 0.952 | 1.002 |

  W16（768..4K / 4K..16K / 16K..64K / 64K 以上）：inv 0.962 / 0.978 / 0.991 / 1.00，fdiv 0.972 / 0.958 / 0.967 / 1.00，fsqrt
  0.984 / 0.966 / 0.972 / 1.00。
- **NTT48（5e，v4-1026n）**：只有 Flat 有环，Bailey 没有；所以 NTT48 上两个积都走中间积：残差 [b_K, 0] × X、修正
  [F_w, 0^(K+1−kt)] × X，长边都补到 K + 1 个 limb，一个中间积计划（同样的几何）服务两次，X（短边）的正变换存下来
  （y-cruncher："中间积把卷积缩短 1/3 之后两个积的长度相同"）。KM 同样：(2h + 1) × h 的中间积，两个因子补零。修正的窗口带
  中间积的 c ∈ [−1, 1]，H 的误差变成 (−1, 3)，仍在 §2.4 的 3 以内（证明 §2.8、§4.1、§5.1）。
  - Flat：v3 留在乘积代码里的缓存边（`FlatCtx::cached[0]`，打包的 48 字节槽）：`ntt48_forward` 每个素数解码、正变换、补零，
    打包存下（团队上整个素数一个 rank）；应用时乘积跳过短边的解码和正变换。
  - Bailey：短边的行（带平面的比例）写进存下的 A 平面，再一遍 A 的列正变换（`acol_fn4`：tile 的 A 部分加 v3 的写回，不做积），
    原地写回 tile 收集的布局；应用时没有短边的行，tile 带 frontier[0]（A 已经做过列）。团队上行条和列块按 rank 认领。门禁过，
    但**不走**：W1 的路由到 4M 都是 Flat；W16 从约 400K 是 Bailey，那里同一进程顶一级 0.97–1.03，整次调用 0.96–1.2M 慢 7–12 %
    （两次测量都在）：多出来的一遍 A 平面的读写抵掉了省下的列计算（W16 受带宽限制）。团队上只在路由是 Flat 时用谱（v4-1026o）。
  - 计划：`spectrum_kind::ntt48`，计划里放一个 `ntt48_plan`（中间积的路由给的素数个数、布局和 rank），唯一的用法是这个中间积。
  - 门禁 `ntt48_spectrum_gate`：Flat 和 Bailey、4..10 个素数、inv 和 KM 的形状、单线程和 4 个 rank，存谱的应用和 `ntt48_execute`
    逐位相同，谱不变；fp 的三个门禁加了 k 131073、200001（W1 上 NTT48 的谱）。
  - 顺带修了乘积的报价（`ntt48_quote`）：折回表的环放不下时只报线性阶梯的最小值，比环自己的报价还大，报价少一个字节就要更多；
    现在报两者的较小者（fp_sqrt 门禁在 k 200001 上抓到的）。
