# 试点计时记录（2026-10-19 起）

每一步一节：规格、驱动身份、代码标识、bh 运行（uuid 只给代理和评审看）、页面链接、结论。原始重复数据在 bh 的归档 `~/.local/share/bh/archive/<uuid>.ndjson[.xz]`，这里不另存。

## 第 2 步：S 级标量基例（v4-1019）

- 规格：`bench/specs/mul-v4-basecase.json`（mul、sqr，1–64 limb，1/16 倍频程，W1 fresh，perfrun-v2，`--quiet` 后再 push）。
- 驱动：`build/native/bench/perf_mul_v4`，身份见同名 `.json`；库 `libsbn4.a` sha256 前 16 位 `d85eb2a52ea442b3`（= 规格里的 code）。驱动用完后移走，不保留。
- 标签：`mul|sqr : libsbn/diag : v4-1019`。`libsbn/diag` 是因为这是直接调用核心入口 `mul_basecase` / `sqr_basecase`，还没有路由。
- 运行：`c5898c27-da04-4c27-a953-f2a90cfcc904`，hygiene ok。前两次（`e6b5591b…`、`803fe95d…`）的 p1 与服务器处理上传重叠（server cpu 6 busy 100%），已标 `+invalid`；之后的运行一律 `--quiet`，跑完再 push。
- 页面：
  - mul 对 GMP mpn：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul%3Alibsbn%2Fdiag%3Av4-1019%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul%3Agmp%2Fmpn%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C32%5D%2C%5B33%2C64%5D%5D%2C%22rel%22%3Atrue%7D
  - sqr 对 GMP mpn：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22sqr%3Alibsbn%2Fdiag%3Av4-1019%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22sqr%3Agmp%2Fmpn%3A6.3.0-zen3%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C8%5D%2C%5B9%2C16%5D%2C%5B17%2C32%5D%2C%5B33%2C64%5D%5D%2C%22rel%22%3Atrue%7D

结果（v4 ÷ GMP mpn 6.3.0-zen3，fresh，CROSS：GMP 数据是 10-17 测的）：

| 段（limb） | 1–4 | 5–8 | 9–16 | 17–32 | 33–64 |
|---|---|---|---|---|---|
| mul | 0.973 | 0.978 | 0.966 | 1.314 | 1.574 |
| sqr | 0.893 | 0.958 | 1.034 | 2.308 | 2.646 |

- 逐点：mul 1 limb 0.78，**2 limb 1.14**，3–16 limb 0.96–1.01；sqr 1 limb 0.61，**3 limb 1.20**，4–14 limb 0.87–0.98，**15–16 limb 1.64**（超过 14 limb 后平方退回乘法基例）。
- 17 limb 以上输是预期的：GMP 在那里已经用 Karatsuba 和更好的平方基例，v4 的路由会在 16 limb 以上换成 u52（第 3 步）。
- 和 v3 的 fresh 服务调用（`main-1008`）比是 0.011–0.075，但两者不同类：v3 那边含查询、bind、unbind 的固定开销约 775 周期，这里是直接调用内核。有了路由以后再做同类比较。
- 待查：mul 2 limb 和 sqr 3 limb 各慢约 14% 和 20%，绝对值只有几个周期。路由做好后再看。

## 第 3 步：S 级 u52（v4-1019b）

- 规格：`bench/specs/mul-v4-u52.json`（mul、sqr，1–2048 limb，W1 fresh）；库 code `b6fe3fb990426728`；标签 `libsbn/diag:v4-1019b`（直接调用 `mul_u52`，还没有路由）。
- 移植对照：同一个驱动里加了 v3 的参照臂 `v3.u52`，它直接调用 v3 的内部入口 `u52::multiply`（调用者给 scratch），链接 v3 的库 `libsbn_v3/build/native/libsbn_v3.a`（sha256 前 16 位 `f7e6f24b6f442a15`，HEAD 4892c04 的构建）。规格 `bench/specs/mul-v3-u52kernel.json`，标签 `libsbn/diag:v3.u52kernel-1018`。
- 运行：v4 `d30938a3-de0c-4acd-8d24-27d4badd2702`，v3 参照 `d529ad4c-068c-42c5-a417-cad448cedbe9`，hygiene 都是 ok，都用 `--quiet` 跑完再 push。两次运行间隔几分钟，是 CROSS 比较。
- 页面：
  - mul：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul%3Alibsbn%2Fdiag%3Av4-1019b%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%2Fdiag%3Av3.u52kernel-1018%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C256%5D%2C%5B257%2C1024%5D%2C%5B1025%2C2048%5D%5D%2C%22rel%22%3Atrue%7D
  - sqr：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22sqr%3Alibsbn%2Fdiag%3Av4-1019b%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22sqr%3Alibsbn%2Fdiag%3Av3.u52kernel-1018%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C256%5D%2C%5B257%2C1024%5D%2C%5B1025%2C2048%5D%5D%2C%22rel%22%3Atrue%7D

| v4 ÷ v3 内核（limb） | 1–16 | 17–64 | 65–256 | 257–1024 | 1025–2048 |
|---|---|---|---|---|---|
| mul | 0.872 | 0.946 | 0.986 | 0.984 | 1.000 |
| sqr | 0.890 | 0.938 | 1.001 | 1.005 | 1.002 |

- 移植没有变慢。小尺寸 v4 略快：v3 的 Frame 包装有开销，而且 v3 构建没有定义 NDEBUG，u52 里的 `assert` 在 v3 中是开着的；v4 把它们改成只在 checked 构建里检查。
- 对 GMP mpn（CROSS）：mul 17–64 limb 0.31，65–256 limb 0.27，257–1024 limb 0.35，1025–2048 limb 0.42；sqr 依次 0.40、0.30、0.31、0.36。1–16 limb 输（1.35、1.93），那一段路由用标量基例。
- 对 v3 的 fresh 服务调用 `u52-1014`：1–64 limb 0.15–0.25（v3 那边有规划和 bind 的固定开销），257 limb 以上 v3 的服务改用 PQ16 和 NTT，所以那里的比值不是同类比较。
- 实测栈：2048×2048 时 284,856 B，声明的上界（公式 + 16 KiB）299,776 B。

## 第 4 步：M 级 PQ16（v4-1019c、v4-1019d）

- 规格：`bench/specs/mul-v4-pq16.json`（mul、sqr，每个操作数 128–24576 limb，也就是 M 级的范围 an+bn ≤ 49152）。同一个驱动里两个实现：
  - `v4.pq16`：每次调用都跑常数时间的阈值规则选形状，按闭式公式取 scratch，再相乘。表在计时之外预备一次，在内存区域里它们放在表段。
  - `v3.pq16`：同一形状，直接调用 v3 内部的 `pq16::multiply`，表也预备一次。
- 两个实现在同一次运行里，所以是 PAIRED 比较。
- 第一次运行 `d1b10883-49a4-4cf3-b1ec-b471e6ed78a1`（v4-1019c，code `ca68c2bc2561ef2f`）：v4/v3 为 1.013–1.060。原因是 v3 把 `pq16.cpp` 编成 -O3，v4 当时是 -O2。
- 改成 -O3 后重测 `dec51512-b01d-4337-8377-1eca1db79d19`（v4-1019d，code `4c047152e8468598`），hygiene ok。包络门禁确认 -O3 下 308 个形状的误差与记录逐位相同。

| v4 ÷ 对照（limb，每个操作数） | 128–512 | 513–2048 | 2049–8192 | 8193–24576 |
|---|---|---|---|---|
| mul ÷ v3 同形状内核（PAIRED） | 1.021 | 1.002 | 0.997 | 0.988 |
| sqr ÷ v3 同形状内核（PAIRED） | 1.022 | 1.000 | 1.001 | 0.993 |
| mul ÷ v3 服务 `main-1008`（CROSS，-O2 那次） | 0.544 | 0.837 | 1.042 | 1.106 |
| mul ÷ GMP mpn（CROSS，-O2 那次） | 0.290 | 0.181 | 0.150 | 0.159 |
| mul ÷ FLINT（CROSS，-O2 那次） | 0.143 | 0.146 | 0.232 | 0.295 |

- 128–512 limb 多出的 2% 是每次调用的规则：二分查找阈值表，构造形状，再查一次准入表。规则的输出按构造就是准入的形状，规则门禁也检查了这一点，所以 release 构建以后可以省掉这次准入查找。
- 和 v3 服务比，2049 limb 以上 v4 慢 4–11%：v3 的服务在那里选的形状，有一部分已被 v4 的包络拒绝（例如经典 M1 131072），而且 v3 在约 23–25k limb 以上改用 NTT。这要等第 5、6 步有了 NTT48 和路由，再做同类比较。
- 页面（mul，v4 对 v3 内核）：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul%3Alibsbn%2Fdiag%3Av4-1019d%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%2Fdiag%3Av3.pq16kernel-1018%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B128%2C512%5D%2C%5B513%2C2048%5D%2C%5B2049%2C8192%5D%2C%5B8193%2C24576%5D%5D%2C%22rel%22%3Atrue%7D

## 第 5 步：L 级 NTT48（v4-1019e）与它的规则（v4-1019g）

- 规格 `bench/specs/mul-v4-ntt48.json`：`v4.ntt48`（fresh：查询、预备表、执行）和 `v4.ntt48p`（诊断：表预备一次）。运行 `1076fd10-4f7b-4bda-b33d-293465dfb82f`，hygiene ok，code `8a043381e7a0e567`。
  - fresh ÷ 预备后（PAIRED）：1.000–1.010。每次调用预备表的成本可以忽略。
  - fresh ÷ v3 服务（CROSS）：16k–32k 1.62，32k–65k 1.46，65k–149k 1.06。65k 以下 v3 还在用 PQ16（含集中化形状）；v3 在 115k–149k 用 Bailey、6 或 7 个素数，而 v4 的体积规则选了 Flat、8 个素数、M2 = 2¹⁴。
- 规则候选（契约 05）：规格 `bench/specs/mul-v4-ntt48-candidates.json`，4–8 个素数 × Flat/Bailey 共 10 个候选，在 16384–524288 limb 的每个 1/16 倍频程点上按 fresh 调用计时。
  - 运行 `9a3c6bf3-cc09-4042-a38b-4d2e7c74f7b3` **作废**（已标 `+invalid`）：驱动 bug 让 10 个标签测的都是同一个候选。
  - 重测 `f0d11dde-1ffe-4d58-bb68-f250701adc24`（code `557f775547a9bf52`）。hygiene 有两条提示：p1 有 135 次非自愿切换；开始时 CPU 12 上有一个 codex 进程占 9%。所以这批数据只用于候选之间的相对比较，不当验收证据。
  - 结果：Flat 在全部尺寸上胜出，Bailey 一次也没进前五；16k–55k 是 5 个素数最快，往上 6、7、8 个交替领先（取决于 M2 的取整）。体积规则一律选 8 个素数，在部分尺寸上慢 2–13%。抽出的数据在 `bench/rules/ntt48-candidates-2026-10-19.json`，生成 `src/gen/ntt48_rule.hpp`（41 段阈值）。

## 第 6 步：路由与服务入口（v4-1019h，`libsbn` 标签）

- 路由阈值由 `tools/gen_route.py` 从各层实测曲线（`bench/rules/route-mul-2026-10-19.json`）的稳定交叉点生成：
  - mul：基例到 8，u52 到 245；
  - sqr：基例到 12，u52 到 347；
  - PQ16 到 an+bn = 49152（包络的上限），之上是 NTT48。
- 规格 `bench/specs/mul-v4-service.json`，`plan::mul`，全部临时空间来自内存区域的值栈，PQ16 和 NTT48 的表每次调用时预备。运行 `fcd148a4-97f8-44ac-a26a-a8cb1ec12e33`，hygiene ok，code `97540986cd9ca05d`。
- 页面（mul，对 v3 服务）：http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul%3Alibsbn%3Av4-1019h%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul%3Alibsbn%3Amain-1008%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22bands%22%3A%5B%5B1%2C4%5D%2C%5B5%2C16%5D%2C%5B17%2C64%5D%2C%5B65%2C256%5D%2C%5B257%2C1024%5D%2C%5B1025%2C4096%5D%2C%5B4097%2C16384%5D%2C%5B16385%2C65536%5D%2C%5B65537%2C149263%5D%5D%2C%22rel%22%3Atrue%7D

| v4 服务 ÷ 对照（fresh，CROSS） | 1–4 | 5–16 | 17–64 | 65–256 | 257–1k | 1k–4k | 4k–16k | 16k–65k | 65k–149k |
|---|---|---|---|---|---|---|---|---|---|
| mul ÷ v3 服务 `main-1008` | 0.016 | 0.052 | 0.137 | 0.407 | 0.789 | 0.940 | 1.125 | 1.334 | 1.028 |
| sqr ÷ v3 服务 `main-1008` | 0.011 | 0.036 | 0.103 | 0.280 | 0.712 | 0.941 | 1.078 | 1.383 | 1.097 |
| mul ÷ GMP mpn | 1.365 | 0.812 | 0.329 | 0.284 | 0.248 | 0.156 | 0.158 | 0.194 | 0.185 |
| mul ÷ FLINT | 1.956 | 0.984 | 0.359 | 0.261 | 0.104 | 0.194 | 0.275 | 0.396 | — |

fresh 曲线的台阶（相邻两点之比，乘法）：
- 24196→25268：×1.65（sqr ×1.87），M/L 交界；
- 16384→17109：×1.41；8192→8555：×1.34；4467→4664：×1.37；12098→12634：×1.27；318→332：×1.30。这些是 PQ16 的形状边界。

平滑检查不通过。
