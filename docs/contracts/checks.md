# 契约 01–05 的检查：清单与进度

主人 2026-11-07（阶段 1.6）："全部补齐再定稿"：01–05 的每条检查对所有运算都实现以后才定稿；乘法的 W16 验收"用现有数据"
（v4-1024u 对 v3 main-1008，不再计时）。扩展层（主人 2026-11-07）：每项至多 60 s、整层至多 10 min，手动跑
（`tools/build.py extended [--only NAME]`，config/extended.json，在基准锁下、构建 CPU 上，不与计时同时）；门禁仍 ≤ 5 s。

审计（2026-11-07，只读，两路并行）：46 条，已实现 11、部分 29、缺 6（不含外存 02-8、p(n) 04-7）。进度（2026-11-07，批 1–7 完成）：46 行中"已实现" 42 行；其余 4 行由主人定下随别处做：02-8（外存）、03-4 的 CRT 与输出、变换各遍（外存与契约 06）、04-7（阶段 2）、05-10（契约 08）。契约 01–05 于 2026-11-07 定稿。2026-11-07 新入口 partitions（p(n)，阶段 2）同样接入：ladder_gate（恰好报价的帧加保护页、阶梯、随机限额），query_gate，limits_gate（501 的边界），stack_gate（tier C，实测 198 KB，登记 320 KB），pn_gate（分配监视，高水位不超过报价）。下表随进度更新；"批"是
计划的顺序：1 构建期与静态检查，2 门禁的小缺口，3 扩展测试层与全部入口的规格数据，4 规划类检查，5 数值类检查，6 bh 指标，
7 W16 验收与定稿。

| # | 检查 | 现状（2026-11-07） | 还缺 | 批 |
|---|---|---|---|---|
| 01-1 | 1–4 limb 的 mul、add 不慢于 GMP mpn（bh） | 已实现（批 6）：bench/ndjson/addbench.cpp（bh v4-1107p，bench/runs/2026-11-07_addbench）：同进程交替、调用点对称，9 个进程：add_n 在 1–4 limb 为 GMP 的 1.01、1.00、1.00、0.98（同一份 GMP 6.3.0 汇编，噪声内），sub_n ≤ 1.01，mul 0.61–0.83，sqr 0.62–0.79（到 16 limb 0.40、0.56）；先前 perf_mul_v4 的 sqr 3 limb 1.022 是另一 harness 的旧数 | — | — |
| 01-2 | 查询加 prepare 在 bh 单独显示 | 已实现（批 6）：bench/ndjson/plantime.cpp（bh v4-1107p，bench/runs/2026-11-07_plantime）：15 个计划入口每个尺寸三种模式 query（本运算的计划层查询）、execute（执行，prepare 与按规则重算的子计划在内）、fresh（一次调用），bh 上同一方法的三条曲线；作业计划的 prepare / 释放（外存）随契约 06、07 | — | — |
| 01-3 | 分配监视 | 已实现（批 2）：gate::watched（tests/support/gate.hpp）；gcd、gcdext、jacobi、gcd_leaf、fp_pow、fp_rootn、fold、linear、div_short、radix_leaf 和 5 个 team 门禁补上（team 的工作线程一起算） | — | — |
| 01-4 | "上界 + 保护页"的栈上跑最大尺寸 | 已实现（批 3）：spec 新增 47 个组合入口（tier C：整数一次调用 14、fp 一次调用 26、常数与级数 4、筛 3），各有机器栈上界；stack_gate 在保护栈上逐个跑（门禁 1/2 倍频程到各自上限，1.07 s；扩展层到 4M limb、常数到 2^19，38 s），每个 tier C 入口必须有对应的跑法。顺带：spec 的 mul_ntt48 栈上界写的是 131072，但 9、10 个素数的 Flat 计划用到 145288 B（计划自己报的是 160 KiB），改成 163840，ntt48_gate 现在强制 np 4..10 的 Flat 和 Bailey 检查；PQ16 在扩展层到本级上限（平衡 55109 limb） | 球层、C++ 层的入口（契约 08） | — |
| 01-5 | canary、保护页、输入不变 | 已实现 | — | — |
| 01-6 | checked 构建断言非法别名，门禁覆盖原地入口 | 已实现（批 2）：common/overlap.hpp；checked 构建在字内核（add_n、sub_n、mul_1 只许与输入同址，addmul_1/2、submul_1 不许重叠）、三个 basecase、整数的一次调用入口（mul、sqr、mulmid、divrem 族、sqrtrem 族、gcd、gcdext、format、parse）和计划的 execute 上断言；alias_gate：原地入口（add_n/sub_n 的 r == a、r == b，mul_1 的 r == a）和允许输入互相重叠的入口（gcd、gcdext、jacobi）结果与分开时相同（所有构建），38 种非法重叠被拦下、对应的分开调用不被拦（checked 与 ASan）。顺带：断言查出 series 叶值的 a(k) 乘法把副本放在积的范围里（an >= 3 时重叠，靠内核的写入顺序才对），已改；gate::dies 的子进程不再写 core（systemd-coredump 每次约 0.25 s，alias_gate 9.9 s → 0.03 s） | — | — |
| 01-7 | 预备对象前后哈希；两个以上线程共享 | 已实现（批 2）：prepared_gate，15 种预备对象（乘积计划的 M、L 路由，中间积、除法、开方、gcd、进制两向、fp 除法、常数、素数筛的计划；PQ16 表、NTT48 表、存储的 PQ16 频谱及其表、exp 基）：先单独跑一次作参照，再在 4 个线程上同时各跑 2 轮（每个线程自己的 region），结果都等于参照，对象的哈希前后不变；native、checked、ASan、TSan（无报告）都过 | — | — |
| 01-8 | 首次调用前后进程映射不变 | 已实现（批 2）：maps_gate（新进程里 41 个首次调用：各级乘积、除法、开方、gcd、进制两向、中间积、fp 的 S 层与规划、ball、常数；/proc/self/maps 用 read 读进静态缓冲区，只略去 [stack]；植入一次 mmap 被抓住） | — | — |
| 01-9 | 关键结构的布局 static_assert | 已实现（批 1）：另加 fx、fxr（汇编按偏移读）、status、frame、team_view、exec、mag | — | — |
| 01-10 | 无线程本地状态 | 已实现（build.py check_tls） | — | — |
| 02-1 | 报价完整（恰好报价 + 保护页、栈、只给列出的表、分配监视） | 已实现（批 3）：coverage_gate 在每个网格点用恰好等于报价、后接 PROT_NONE 页的帧执行（除法、开方、gcd、进制两向；扩展层到 4M / 8M / 1M / 2M limb，乘积到 8M）；机器栈的报价是 spec 的 tier C 上界（stack_gate，01-4）；gcd 的分配监视在批 2（01-3） | fp 的大尺寸路线到各自上限（随 04-1） | — |
| 02-2 | 报价紧度（毒值扫描，报价/峰值进 bh） | 已实现（批 6，plantime 的 facts）：每个点在恰好等于报价的帧里执行（毒值填充），quote、peak（高水位）、touched（实写最高字节）、route 进 bh；没有一处峰值超过报价；偏松：gcdext 报价 ÷ 峰值中位 1.6–2.4、最大 4.8，π 中尺寸 1.65，小尺寸 divrem 1.76、parse 1.43 | 偏松的报价（gcdext、π）收紧是改进项，不是契约缺口 | — |
| 02-3 | 开工后不失败（随机形状与限额） | 已实现（批 4，与 05-4 同一门禁 ladder_gate）：16 类计划入口（乘积、平方、NTT48、中间积、除法三种 want、开方两种、gcd 族、进制两向、fp 的基本与函数路由、常数与级数、两种基、两种筛）各取随机形状、随机宽度（1 或 4），每条阶梯再取随机限额：在最低需要与首级之间的限额得到需要不超过它的最大一级、在恰好等于限额的帧里执行得到同一结果；高于首级得到首级；低于最低需要报 insufficient 和最低需要（门禁 304 个、扩展层 ladder_extended 1962 个随机限额） | — | — |
| 02-4 | 纯查询（两次、两个线程） | 已实现（批 2）：query_gate，165 次查询覆盖全部 30 种（各级乘积、中间积、ntt48、频谱、除法与开方的每种 want、gcd 族、进制两向、全部 fp 路由、级数、常数、调和和、两种基、两种筛）：两次在分配监视下、两次在两个线程上同时，计划逐字节相同、状态相同 | — | — |
| 02-5 | 每条上限一个边界用例，报对编号 | 已实现（批 2）：spec/entries.json 登记 43 条上限（编号、名字、值、种类：数学 / 范围 / 表示 / 前提，推导），生成 gen/entries.hpp 的 spec::limit_*；各模块的编号对它 static_assert；limits_gate 对每条：刚好在内成功（或报写明的压制它的上限），刚好在外报它的编号，代码里算出的界等于登记值；前提类（1、2）不由查询报告；102（被 101 压制）、312（随机 19847 个 n 都有公式）列出理由。顺带修了：组合查询（除法、开方、gcd 族、进制解析、级数、常数、调和和）里的乘积超出 NTT48 时 abort，现在报 101（plan::mul_rule::beyond）；radix_parse 的 32 位移位溢出（> 2^32 位时无限递归）；常数与调和和的拒绝原来一律报 305，现在各有编号（306–309、321–324）；素数筛终点登记值差 1 | — | — |
| 02-6 | 公开头文件只用一种状态类型（静态） | 已实现（批 1）：tools/check_layout.py（api、ball、cxx、region 的头文件不声明、不返回别的状态类型；decimal_status 在 core，内部） | — | — |
| 02-7 | abort 审计清单 | 已实现（批 1）：tools/abort_points.py 生成 docs/audit/abort-points.md（547 处：invariant 265、precondition 272、trap 10，按文件、不带行号），构建前 --check，没名字的 abort 点让构建失败；ud2、__builtin_trap、cxx 的 abort 都加了注释 | — | — |
| 02-8 | 作业失败注入 | 外存未开始 | — | 外存 |
| 03-1 | 覆盖（1/16 倍频程到最高一级上限，对参照） | 已实现（批 3）：coverage_gate（门禁 1.27 s：除法到 2^17、开方到 2^18、gcd 到 2^15、进制到 2^16；扩展层 coverage_div/sqrt/gcd/radix/mul 到 2^22 / 2^23 / 2^20 / 2^21 / 2^23 limb，10–23 s 各一）：每个点查询成功（没有空洞）、结果独立核对（除法 qb + r = a 模两个 61 位素数且 r < b；开方 s² + r = a 且 r ≤ 2s；gcd 整除两数且 xa + yb = g；进制往返；乘积模素数）；PQ16 到本级上限（pq16_extended） | 更大尺寸受内存与 60 s 所限（NTT48 上限 1.47e9 limb）；fp 大尺寸路线随 04-1 | — |
| 03-2 | checked 构建的范围断言；v3 k > 234 用例 | 已实现（批 2）：fp 的死亡测试原有（k > 512 被拦，k 235..512 在 S 层网格里对参照）；u52_gate 加死亡测试（mul_u52、sqr_u52、mullo_u52 过 2048，mulmid_u52 短边 < 4 或长边 > 8192，mulhigh 过 1024；到界处照常运行）；mul_pq16、mul_pq16_team、mul_pq16_cyclic 原来没有范围断言，补上（形状的线性容量 / 环长、scratch、别名），pq16_gate 加死亡测试（过容量一 limb、scratch 少一字节、环长加一；到界处照常运行） | — | — |
| 03-3 | 门禁读入口声明的界；fp 误差；CRT 最大项数 | 已实现（批 3）：入口的界由 spec/entries.json 生成，门禁读同一份（17 个原有门禁，加 stack_gate、limits_gate；u52_gate 的范围死亡测试改读 spec）；fp 门禁检查 \|误差\| < 2^leps；CRT：ntt48_crt_gate 对每个素数个数 4..10（Flat）在规划器 trunk 宽度下降前的最大平衡尺寸（86080 .. 180171 limb，m(2^T−1)² 最接近素数积）跑全 1 的乘积和平方，对参照 | — | — |
| 03-4 | 分块等价 | 线性内核（add、sub、mul_1、addmul_1、submul_1）的随机切分已查；team 与 pq16 分段对整块 | CRT 与输出、变换各遍的分块入口：主人 2026-11-07 定随外存和契约 06 一起做（阶段由 06 定）；现在 NTT48 的 CRT/输出只在内部分块（各 rank 的任务，emit_join 接进位） | 外存 |
| 03-5 | 正确性保证（证明文件、最坏输入子集与全集） | 已实现（批 3、批 5）：PQ16 的最坏输入全集在扩展层（pq16_envelope_full）；组合入口的论证（exact-integer.md #div #sqrt #gcd #radix #sieve #ntt，series.md）；spec 的 `uses` 规则。批 5 把标"未找到论证"的 17 处全部写出（三路并行，论证不靠引用）：Möller–Granlund 2/1、3/2 与倒数（#word，小基数模型穷举）、bdiv_q_u52 的 lane < 2⁵⁹、div_school 复核、块估计误差的统一说法（E ≤ 9 < 16）、root_two、NTT48 Flat 环、gcd 的三条引理（#hgcd，一个截断引理）、gcdext 余因子 |x| ≤ b/2g、Jacobi 由二次互反律、radix 叶的列和 < 2⁵⁶、块叶"精确或少 1"、field::split、omega_cap、ring_slots；级数链 (1 + 2⁻⁶³)^m < 2、binary64 半径、π 终端的二阶项、调和链的常数、constant_digits 返回几位。论证查出并改了代码：级数链把 D 截到 T 的房间（R_t < 规则 < R_d 时误差界不成立，探针未遇到）→ D 用自己的房间；乘积 log₂ 的 binary64 半径只够 28 项（结构上 32）→ 按项数取；radix 块叶的组内接缝缺 next = o − 1 一支（左片段精确、后缀借位穿过全 0，原来会终止进程，构造 208 万个值未触发）→ 规则补上、o = 0 时向左借 1。注释更正：constant_digits 的保证、GMP hgcd2 停在 33、guard_margin 的调用者误差至多 9/B。设计文档与代码对齐：div.md §1、gcd.md §5、radix.md §3.6、sieve.md §2、gamma.md 3.3 | — | — |
| 03-6 | 确定性 | 已实现 | — | — |
| 03-7 | 每个函数家族一份实现的清单 | 已实现（批 1）：config/families.json（19 个家族），tools/implementations.py 生成 docs/audit/implementations.md，构建前检查每个源文件恰好属于一个家族；layout.md 记的重复（series 自己的判素、模逆）已经没有 | — | — |
| 03-8 | 生成器构建前 --check | 已实现（批 1）：30 个；移植 tools/gen_pq_roots.py（逐字节重现 roots.hpp），列入 gen_radix_recip.py，新写 tools/gen_radix_bounds.py（radix 的 log2 表移到 gen/log2_bounds.hpp，值与 v3 相同） | — | — |
| 03-9 | CPU 检查返回 unsupported | 已实现 | — | — |
| 04-1 | fp 误差（1/16 倍频程、整数参照、边界指数、最短最长） | 已实现（批 5，四路按函数族）：每个入口在 S 层走 1/16 倍频程网格到 512（三角 95 点、双曲/root/pow 原为稀疏点或 1/4 倍频程），每个点所有输入种类（或轮流），1 limb 与 2k+ limb 的操作数；边界指数：输入与结果到 ±2⁵⁴、±2⁵⁵（基本运算 17 个共用指数含各奇偶与模 3 余数；exp/expm1 x 到 2⁶⁰、结果近 B^(±2⁵⁴)；log/log1p 的 ±2⁵⁴ 在 k 1..511 和 513；sin/cos/tan 大指数报上限 505、atan2 指数差 2²⁰/2⁵⁴；root 各余数、n 到 2⁶³+5；pow 结果近 B^(±2⁵⁵) 计算或报 510），超出格式的报登记的上限、不 abort；|误差| < 2^leps 处处严格（atan、asin、acos、atan2 在 leps ∈ [−8, 0] 原来只查分支），跳过的情形计数并检查种类。扩展层 12 项（1/16 倍频程从 513 起）：fp_mul 到 2²⁰（21 s）、inv 2²⁰（13 s）、div/sqrt/rsqrt/cbrt 2¹⁹（8–15 s，team 点每 4 个一次）、exp 与 log 到 16384（31、32 s）、三角到 8192（28 s）、双曲到 8192（27 s）、root 到 65536（22 s）、pow 到 32768（14 s）。查出并修了 13 处：cbrt 报价漏了 c² 为 2n−1 个 limb 的形状（k = 96785 执行越过报价）、cbrt 在 x.e 近 −2⁵⁵ 时 fp mul 的 leps 越界（各级改在缩放后的 x 上算）；exp/log 一次调用的别名断言在 need ≈ 2⁶⁰ 时指针溢出（checked）；三角 S 核只按 k 选、宽度 W 可超 512（asin 在 k = 450 SIGILL，sin/atan/atan2 读出表行之外：k 408..504 改按参数选，407 以下全是 S 核）、acos 的 1 − |x| 在 x 的网格上精确形成（x.e = −2²⁰ 时 MB 级 alloca）、atan2 的 S 核没有微小路径（栈随指数差增长）、tiny3 的缓冲随 x 长度增长；asinh 微小 x 的 s² 越出指数范围、asinh/acosh 巨大 x 的 s² 溢出（改 log s + log 2）、sinh/cosh 越过 limb 上限的别名断言溢出（改报 507）、root 在 x 近 ±2⁵⁴ 时 exp_top 的相对余量是几百 limb（精确的指数平移）、pow 在 |y ln x| ≥ 2⁴⁰ 时 exp 的网格低于结果（取出 B^J）、pow 整数次幂在 x.e = −2⁵⁴ 时中间平方的 leps 越界。参照：S 层基本运算全用参照内核；大尺寸与函数的参照在 schoolbook 以上用本库的整数 mul、divrem、sqrt（各有门禁）；exp_ref 新增 ln 2 的二分（Machin 型）与大 x 的约化，trig_ref 的 π 改二分（原来 90 万位要 27 s） | 主人 2026-11-07 定：exp、expm1、sinh、cosh 的结果指数越出格式时与 pow 一样拒绝，登记 511 fp_exp_format、512 fp_hyp_format（limits_gate 有边界用例）。exp_top 的相对 2⁻⁴⁰ 余量在 |x| ≳ 2⁴⁰ 时偏松（多算 limb，不影响正确）。双曲带基的重载只对不带基的比较 | — |
| 04-2 | 精确条件逐位相同 | 已实现 | — | — |
| 04-3 | ball 包含性对独立参照 | 已实现（批 5）：基本运算对精确整数（原有）；ball_elem_gate 的 17 个函数和 atan2、pow、root 改用独立参照（tests/support/ball_ref.hpp，不经本库 fp 函数）：exp（exp_ref：Taylor 与平方）、sin、cos、π（trig_ref：Machin、Taylor、折半）、log（新写：x = 2^k u，log u = −2 atanh((1 − u)/(1 + u)) 的级数，log 2 = Σ 1/(k 2^k)，每次取整都计数）给出严格区间；直接函数的区间落在 [M − R, M + R] 里，反函数用单调的逆在 M ± R 处夹逼（log：exp(M − R) ≤ x ≤ exp(M + R)；asin、acos、atan 对 ±π/2、π 先比；log、asinh、acosh、atanh 先用整数界排除远端），cbrt、root 用精确幂，tan、tanh 化成乘积比较，pow 取 y log x 两端的 exp，atan2 用 L、U 两个方向的半平面加 ±π 分支；ball 的 6 个常数对 MPFR 的 1200 位（tests/support/constant_prefixes.hpp，同一工具 --prefixes）。反向对照：每 8 个点把 ball 平移 2R，参照必须不接受。34774 个点、3076 个对照，原生 3.9 s（ASan 2.0、checked 2.9；消毒器下不跑 13000 位）。参照里的整数乘、除、开方用本库的 mul、divrem、sqrt（各有自己的门禁） | — | — |
| 04-4 | 半径紧度（bh） | 已实现（批 6）：ballbench v4-ballbench-4 的 fact tight（半径 ÷ 输入 ball 角点与中点上的最大真实误差，参照为同一运算高 128 位）与 bh 单位 radius/err（bench/runs/2026-11-07_ballbh）：精确输入 5–22（舍入界的保守度）；带半径时多数 1.00，偏松：atan2 约 2.9、sqrt 2.0、log1p 1.75、atan 1.5、sin/cos/sinh/cosh 1.3–1.6、pow、asinh 1.2–1.3 | 偏松的导数界收紧是改进项 | — |
| 04-5 | ball 不失败 | 已实现 | — | — |
| 04-6 | 常数对已知结果（SHA-256 或 BBP 尾部） | 已实现（批 5）：constant_digest_gate，两种独立对照：(1) 摘要：π、e、log 2、ζ(3)、Catalan、γ 和三个独立公式（π Machin、log 2 Machin、ζ(3) Amdeberhan–Zeilberger），以及 log n 生成器的 log 3、log 10、log 1009、log(2⁶¹ − 1)：十进制"整数.前 D 位小数"的 SHA-256 对 MPFR 4.2.2 的（tests/support/constant_digests.hpp，由 tools/refs/constant_digests.py 生成，MPFR 多算 30 位、截断处后 30 位全 0 或全 9 时拒绝）；(2) BBP 尾部：π、log 2（各两种公式）的 fp 值在界上方几个 limb 处的二进制位对位提取（tests/support/bbp.hpp，不需要存的数字，所以能超过摘要的长度），每个值 4 个窗口、每个 24 位，提取误差可能改变的窗口跳过；翻一位必须失败。门禁 10⁵ 位、BBP 到 2¹⁹ 位，0.76 s；扩展层 constant_digest_extended 10⁶ 位（单 rank 与 4 rank 的 team）、BBP 到 2²⁴ 位，13 s。原有的 y-cruncher 校验位（series_constant_gate）保留 | — | — |
| 04-7 | p(n)（扩展层） | 已实现（2026-11-08）：pn_gate（FLINT 的十进制摘要到 n = 1.2·10⁸，Fungrim 的 p(10^k) 到 k = 9）；pn_extended（摘要 10⁹–10¹³，一个 rank 与 4 个 rank；Fungrim 到 10¹⁵；18 s）。摘要由 tools/refs/pn_digests.py 用 FLINT 3.7 生成（门禁不链接 FLINT），Fungrim 的表经 FLINT 核对到 k = 13；p(10¹⁷)–p(10²⁰) 的运行核对见 bench/runs/2026-11-08_pn | — | — |
| 04-8 | ball 固定开销对 arb（bh）；中点修剪的收益可见 | 已实现（批 6）：对 arb 的固定开销在 v4-1107a（ballbench）；修剪：新增宽半径切片 x2 = −32（半径 2^(top − 32)，中点修剪到约 64 位），精确 ÷ 宽的时间在 65..512 limb 为 25–310 倍、9..64 为 4–22 倍、1..8 为 0.6–2.5 倍（badd 1..8 limb 0.58：半径运算比省下的多）；库里不加修剪开关（开关是隐藏状态），对比是同一精度下精确输入与宽半径输入 | — | — |
| 05-1 | 一次规划（查询计数器） | 已实现（批 4）：common/query_count.hpp（只在 checked 构建：每种运算的公开查询一个计数器，子计划按参数加键，执行与按规则的乘积各是一层作用域；release 没有计数器、没有状态）；plan_once_gate：42 个 fresh 调用本运算至多查一次，56 个阶段（各运算的查询与执行，1024 .. 200000 limb，fp 到 16384，π）没有重复的直接子计划。为此改了：format 的树按（形状、宽度）只规划一次中间积（执行 3537 → 24 次查询 @200000），gcd 的点积计划按形状记忆，除法的 NTT48 环候选整环与分段共用，exp/log 的报价不再重复同一除法。代价先量（主人定：先量再改）：bench/runs/2026-11-07_planshare（qtime 构建）：子查询只有 format（≤ 4.9 %）与 gcd（≈ 1.1 %）到 1 %，改后两者与改前在噪声内 | — | — |
| 05-2 | 规则覆盖（1/16 倍频程） | 已实现（批 3，与 03-1 合并在 coverage_gate）：只查询、不执行，1/16 倍频程走完整个范围（乘积、平方、不平衡积、中间积到 2^31，除法三种 want 两种形状、开方到 2^32，gcd 族、format 到 2^29、parse 到 2^37 的三种基数，fp 的 mul/inv/div/sqrt/rsqrt/cbrt 到 2^31、exp/log/三角/双曲/root/pow 到 2^23）：19616 次查询，每个都有方案或报已登记的上限（635 次，越过乘积级时 101），1.4 s；常数（π、e、log 2、γ 到 2^33 limb）在扩展层 coverage_constants，19 s | — | — |
| 05-3 | 计划的形状（尺寸、可平凡拷贝、无填充） | 已实现（批 1；主人 2026-11-07 定冲突）：上界改为单运算 256 B、组合 512 B、多项式筛 1280 B（common/plan_shape.hpp）；所有计划去掉填充（format/parse 的 shape 的 base 改 uint64_t、DigitPlan、级数五种计划、ball 内部计划补显式保留字段；计划里的 double 改为 common/f64.hpp 的位型），每种计划都有 SBN4_PLAN_SHAPE（26 种）或 SBN4_JOB_PLAN_SHAPE（级数与常数 5 种，按现有尺寸断言，形状待 07）；ladder_gate 对所有计划按字节比较 | — | — |
| 05-4 | 预算阶梯 | 已实现（批 4）：ladder_gate（门禁 2.3 s，ASan 1.4 s，TSan 3.4 s；扩展层 ladder_extended 37 s，到 1M limb 的乘积、NTT48、除法与开方，fp 到 100000 limb，常数到 65536 limb）：每个 L 级入口（查询带内存限额的全部 30 种，W1 与 4 个 rank 的 team）从无限额起，每次把限额压到上一级的需要减 1，直到 insufficient：每一级的需要不超过限额，限额恰好等于某级的需要时得到那一级的计划，每一级在恰好等于需要、后接 PROT_NONE 页的帧里执行（分配监视下）且结果与第一级相同；走完时 insufficient 报的 needed 等于最后一级的需要。门禁 152 条阶梯、其中 16 条多于一级（最长 4 级）。查出并修了：素数筛和多项式筛在 team 上限额不够时报的最低需要是 1 个 rank 的，但同样的线程数下查询仍按原宽度、仍失败（最低需要达不到）——两者现在按契约的"减少线程"一级取放得下的最大宽度；多项式筛的限额原来只算表加运行帧，prepare 的帧（同一张表持有期间先用）不算，在 W1 上 prepare 的帧更大（295040 → 811968 B），现在限额按表加两帧中较大的。附带的事实：W1 上除筛和级数外几乎所有入口的阶梯只有一级（报价即最低需要，组合运算按满额乘积报价，不往更省的乘积退）；多级阶梯来自 team 的宽度（乘积、中间积、fp 的 team scratch → 串行 scratch → 单独）。有填充的计划（05-3 未定：radix 与级数的计划）按需要比较，不按字节；级数的 N、D 不唯一（换一级会在别处切链），按商 N/D 的前 bits − 128 位比较 | — | — |
| 05-5 | 生成的表 --check，写明来源 | 已实现（批 1：两个漏洞补上，见 03-8）；调优表的来源是库内调优器的二进制表（主人 2026-10-20 改定），不是 bh 运行，定稿时改契约文字 | — | — |
| 05-6 | 规划时间（bh） | 已实现（批 6，同 01-2 的 plantime）：查询占一次调用：≥ 4096 limb 中位 ≤ 0.5%（π 1.1%），256..4095 ≤ 2.7%（π 6.2%）；v4 mul 查询 200–410 周期（v3 pq16::select 约 5.5k） | — | — |
| 05-7 | 规则质量（bh） | 已实现（批 6）：bench/ndjson/rulecheck.cpp（v4-rulecheck-2，候选交错计时；bh v4-1107r，bench/runs/2026-11-07_rulecheck）：除法、开方、gcd、Jacobi、fp inv/div/sqrt/rsqrt 每个格点计时规则与每个强制候选的 fresh 成本，bh 上 rq_X / rq_X:*best* 即所选 ÷ 最优：中位 1.000–1.011。查出并改了：gcd 与 Jacobi 原来到 1024 limb（不用帧的界）才换 HGCD，HGCD 约 160 limb 持平、390 以上快 2–16%：主人定按速度，`plan::gcd_hgcd_min` = 384（之下不用帧、不失败），改后 ≤ 1.017。超 3% 的剩 fp 路由表的 fsqrt 636/664/1448（≤ 1.085）、fdiv 1448（1.065），sqrtrem 558（1.044），divrem 16–28 limb（≤ 1.11）。乘积的规则就是调优器的离线完整搜索（每个候选在 bh 上测，1.5% 容差成表），mul 的查询没有强制路线，不在本驱动里 | fp 路由表重新调优；乘积逐形状的比值曲线（需要强制路线） | — |
| 05-8 | 阈值处的平滑（bh） | 已实现（批 6，同 05-7 的数据）：规则换方法的每个换点两侧都计时两个候选：多数所选更快（0.71–0.99）；gcd、Jacobi 的新换点 378/395 两侧在噪声内（1.016/0.977）；所选更慢的只剩 fp 路由表 km / km_spec / km_root 的换点：fsqrt 636（8.5%）、664（3.0%）、1448（7.3%），fdiv 1448（6.4%） | fp 路由表重新调优 | — |
| 05-9 | 报价/峰值（bh） | 已实现（批 6，同 02-2） | — | — |
| 05-10 | 使用次数进计划键 | 缺：公开入口没有调用者能持有、反复使用的预备对象（每个一次调用自己建表、用完即弃），使用次数无处起作用；计划层能持有的只有 NTT48 的表、多项式筛的根表、exp/三角的基、fp 阶梯内部存的频谱 | 主人 2026-11-07 定：随契约 08（调用者持有的预备对象，例如预备除数，与 05 待定 1 的显式缓存一起）；契约 05 的规则不变 | 08 |
| 05-11 | L 级查询的成本目标 | 已实现（批 6）：目标写进契约 05"成本预算"（查询 ÷ 一次调用，按带的中位数：乘积、除法、开方、gcd、进制、fp div/sqrt 256..4095 ≤ 5%、≥ 4096 ≤ 1%；fp exp/log/三角 ≤ 2%、≤ 0.5%；常数 ≤ 10%、≤ 2%），plantime 曲线对照，本次都在目标内 | — | — |

契约与现状冲突、需要主人定的（随做随记）：
- 05-3 计划的尺寸与填充（2026-11-07 实测）：
  - 单运算 ≤ 128 B，但 mul_plan 152 B、mulmid_plan 168 B（现按 256 断言）；
  - 组合 ≤ 256 B，但 div_plan 392 B、format_plan 472 B、parse_plan 448 B、poly_sieve_plan 1160 B；
  - 级数的计划 series_plan 2984 B、cancel_plan 9632 B、harmonic_plan 14464 B、constant_plan 62504 B、digits_plan 63032 B：
    按契约 05 应是作业计划（格式在 07 定），现在是定长大结构；
  - 有填充：format_plan、parse_plan、上面五个级数计划、ball 层内部的计划（32 B，从不存储）。
  主人 2026-11-07 定：上界改为 256 / 512 B、多项式筛单列 1280 B，级数与常数的计划归作业计划（按现有尺寸断言、形状待 07）；所有计划去掉填充
  （保留字段补齐，double 存位型）。见表中 05-3。另：exp、expm1、sinh、cosh 越出格式时与 pow 一样拒绝（511、512）。
- 03-5 保证的继承规则（2026-11-07）：组合入口调用的乘积可能走 PQ16（最坏情况经验正确）。现在按契约原文严格处理：spec 加 `uses`，
  用了 worst_case_empirical 的入口自己也只能是 worst_case_empirical（gen_entries 检查），于是 44 个组合入口是这一类、证据是各自的
  论证加 PQ16 的最坏输入集。主人 2026-11-07 定：保持严格规则（不改契约 03）。
- 03-5 三处★缺口（2026-11-07 起草证明时发现；不属于"可证明"也不属于"最坏情况经验"，契约 03 说这种不能进构建；主人定：现在
  就补，补完再继续批 3）：
  - radix 的 ENCLOSED（已补，2026-11-07）：现在与 EXACT 一样认证最右组（精确保护字只在算出的保护字离边界 2 以内时才算，报价原本
    就含它），接缝的归纳有了起点，整串是 X 自己的精确数字，exact-integer.md#radix 写了论证；radix_gate 的边界构造扩到多组（约
    6000 位）和 X 离 0、1 几个单位。旧代码在这些输入上也对（缺的是论证，不是已知的错）。
  - series 的 `zuniga_log(u, v)`（已补，2026-11-07）：一般恒等式是 Zuniga, arXiv:2506.08245 的式 (45)（论文里有证明），p = u/v 时
    与库里的 A、B、Q、R 逐项相同（docs/proofs/series.md）；成立范围就是收敛范围，`series_analyze` 拒绝发散的实例。
  - 素数筛 `erat::add`（已补，2026-11-07）：第一个倍数 q < start + 10p（不是注释写的 11p）；大素数在区间顶端可回绕，回绕的倍数在
    区间外，现在显式送进 sink（q < start），exact-integer.md#sieve 写了论证；扩展层 primes_extended 在区间末端（2⁶⁴ − 2³⁴）等
    四个窗口对 Miller–Rabin 核对。
- 03-5 其余"未找到论证"（批 5 已全部写出，见表中 03-5；下面是当时的清单）：Möller–Granlund 的 2/1、3/2 步与倒数；`bdiv_q_u52` 的 lane 不溢出；`div_school` 的
  两条（证明已补，待审）；块估计误差三处写法不一（都 < 保护余量 16）；`root_two`（Zimmermann）；gcd 从 GMP 搬来的三条引理
  （头矩阵商、HGCD 停止条件、近似 HGCD）与 gcdext 余因子界；Jacobi 自动机；radix 叶的 IFMA 列和、块叶"精确或少 1"；
  `field::split` 的终止；`omega_cap`、`ring_slots`；级数链的"(1+δ) 之积 < 2"、binary64 舍入半径、π 终端的二阶项、调和链的计数、
  constant_digits 返回几位。设计文档与代码不一致的几处（div.md §1 的 E、gcd.md §5、radix.md §3.6、sieve.md §2）。
- 05-1 一次规划（主人 2026-11-07）：先量代价（只有 format、gcd 的子查询到 1 %），改那两个；再"全部修好、严格门禁"。规则写进契约 05
  的检查一条：本运算的查询与执行各一个阶段，阶段里本运算自己直接算的每个不同子计划只算一次；子运算执行时按规则重算的归子运算。
