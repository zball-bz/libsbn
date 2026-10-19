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
