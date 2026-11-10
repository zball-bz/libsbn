# 2026-11-11 release 构建的后备保护（重构 R2）

- **库：** 旧 = 5b52cf93（`refactor` 上的 R1b），归档 5803a64d3b5236ff；新 = R2 的代码（提交范围见 §9），A/B 和探针用的归档 aa44895e4c4ddeee。
  E 的对照臂 = 新代码只把 `frame::take` 的检查改成每种构建都查（`SBN4_REQUIRE` → `SBN4_INVARIANT`），归档 c9e73a8d24fa1909，测完不保留代码。
  二进制都不保留（驱动、探针跑完即删）。
- **计时：** 两把基准锁内，`ab_run.py time` 用 bh 的 `freqpin` 把计时的 CPU 和它们的 SMT 兄弟锁在 4.55 GHz，进程从 Tctl ≤ 50 ℃
  开始，之前 `quiet.py` 查计时的 CPU（不含兄弟；W16 10 个窗口）。单线程（E、F）：CPU 3。team（§6）：bh 的 W16 顺序 12–15、8–11、
  0–7，W8 取前 8 个，调用者钉在第一个 CPU 上（worker 由 team_prepare 钉）。准备的时间：CPU 2–5。
- **改了什么：** A 区域值栈之后的保护区；B 每个 worker 栈下面的保护区；F 子帧退役时的检查；D ASan 构建跟踪 mimalloc；C worker 栈的扫描
  门；E 只测量。门 `backstop_gate`（A、B、F、D 的死亡测试）、`worker_stack_gate`（C）和扩展层的 `worker_stack_extended`。

## 1. A：区域值栈之后的保护区

- `region::create` 先保留 total + 64 MiB（再加对齐用的 2 MiB）的地址，对齐、裁掉头尾，值栈之后的 64 MiB 设成 PROT_NONE（只占地址，
  不提交）。普通区域：一次 RW 的 MAP_NORESERVE 映射，尾部 mprotect；原来那块 RW 的 VMA 范围不变，MADV_HUGEPAGE 也只对 total 字节。
  hugetlb 区域：保留时就是 PROT_NONE，再把 hugetlb 页 MAP_FIXED 到前 total 字节（失败时整段 munmap，状态仍是 `hugetlb_bytes`、
  needed = total，region_gate 的断言不变）。`destroy` 一并 munmap 保护区。
- 64 MiB 而不是一页：越过末端以后再 take，返回的指针已经在末端之后；只要越过的量不到 64 MiB，也落在保护区里。
- 这台机器没有预留的大页（HugePages_Total 0，不能用 sudo），hugetlb 分支只能编译、按代码核对，门在 create 返回 insufficient 时
  报"未运行"。

## 2. B：每个 worker 栈下面的保护区（设计和取舍）

- **选的设计：** 保护区在调用者给 team 的存储里，每个 worker 一段：[控制块][保护 256 KiB][栈 1][保护][栈 2]……
  `team_storage_bytes` 每个 worker 多算 256 KiB；`team_prepare` 在建线程之前用 mprotect 把它们设成不可访问（全部成功，或者一个都不设：
  失败时把已设的恢复，`team::guarded` 为 false），`team_destroy` 在线程 join 之后恢复成可读写，准备到一半失败（某个线程建不起来）
  也恢复。`team::guarded` 放在控制块头部原有的填充里（width、mwaitx、painted 之后），热的行不动。
- **契约 01 不变：** 不分配、不映射，只改调用者存储里属于 team 的页的保护，销毁时还原。没有改签名，`team_storage_bytes` 的值变大
  （它本来就是"按这个值给存储"的函数）。
- **hugetlb：** 大页里不能单独 mprotect 4 KiB。区域是 hugetlb 时，team 那一段（它自己的 2 MiB 页，起止都按 2 MiB 对齐）用一次
  MAP_FIXED 换成 4 KiB 页的匿名映射，再交给 team_prepare；大页留给表和值栈。调用者自己拿 hugetlb 页当 team 存储时，mprotect
  失败，team 照常建好、没有保护（`guarded` false），只剩 checked 构建的保护字；这一支这里同样没法运行。
- **保护区为什么是 256 KiB：** 构建没有 stack-clash 探测（clang 21 的 `sub $N, %rsp` 不逐页触碰，`sc.cpp` 看过），一帧比保护区大
  就整个跳过去，写到下面那个 worker 的栈顶（glibc 的线程描述符）或控制块里。库里的固定帧（`llvm-objdump` 扫 `sub $imm, %rsp`，
  ≥ 16 KiB 的 71 个函数）：最大 152 888 B `series::exp_basis_query`，138 112 B NTT48 `emit_chunk_w<8,4>`（在 worker 上跑），126 184 B
  `gamma_ctx_execute`，100 632 B `ball::constant_value`。256 KiB 盖住这些，也盖住默认栈以内的任何一帧（动态 alloca 的 S 层帧随 k 长，
  一帧 ≤ 栈大小才可能在这个栈上合法地跑）。
- **代价：**
  - 区域的 team 段按 2 MiB 取整：W2、W4 不变（2 MiB），W8 2 → 4 MiB，W16 4 → 8 MiB（W64 16 → 32 MiB）。只占地址：MAP_NORESERVE，
    保护页从不触碰。同样 `bytes` 的区域，值栈相应少 2–4 MiB。
  - `lock_stack`：mlock 拒绝含 PROT_NONE 的范围（`ml.cpp`：ENOMEM），所以仍在 team_prepare 之前锁 [表之后, total)，保护页被提交、
    锁定，每个 worker 多 256 KiB 锁定内存（W16 多 3.75 MiB）。
  - 调用者的存储（门禁里多是置零的 `std::vector`）里保护页已经提交，W16 多 3.75 MiB。
  - 区域的透明大页：team 段的 VMA 被切成 2(w − 1) + 1 段，worker 栈和控制块用 4 KiB 页；表和值栈的 2 MiB 对齐不变（team 段本身
    按 2 MiB 取整）。速度见 §6。
- **放弃的方案：**
  - 一页（4 KiB）保护：W16 以内区域布局完全不变，最不动；但上面那些帧会跳过它，正好是 worker 栈最可能溢出的方式（深处一个大帧）。
  - 保护区占用栈本身的低端（不加存储）：每个 worker 能用的栈少 256 KiB，默认值实际变成 0。
  - team_prepare 自己 mmap 栈和保护区：违反契约 01（team 只在调用者的存储里），也不再归区域所有。
  - 保护页 mprotect 之后 munlock + MADV_DONTNEED 退回内存：`lock_stack` 的 RLIMIT 检查在 mlock 时已按整段算过，退不回额度；还会
    丢掉调用者存储里的内容、改变它的锁定状态，`team_destroy` 无从还原。
  - 用 `-fstack-clash-protection` 配一页保护：每个大帧多出探测指令，内核调用也在内（违反"热路径不加指令"）。

## 3. F：子帧退役时的检查

- `common/frame.hpp` 的 `SBN4_FRAME_RETIRED(f)`：`f.peak() <= f.bytes()`，否则 `detail::fail("invariant", …)` 报位置后 abort，每种
  构建都查（release 里 take 不查，越过时 cursor 和 peak 照样记下来，所以退役时一次比较就够）。`take` 本身没有改。
- 放在 32 处（`docs/audit/abort-points.md` 重新生成，tools/abort_points.py 认这个宏、名字固定）：
  - `exec_fork` 的两部分（`frame::sub` 唯一的用户）：team_fork 返回后各查一次；
  - C++ 层 `cxx::run` 的堆 scratch 帧：第二次调用返回后；
  - team 作业里每个 rank 的一段：plan/mul.cpp 的 `blocked_rank`、blocked 的 rank 0 段，plan/gcd.cpp 的点积尾，partitions/pn.cpp 的
    `phase_c_rank`，special/bernoulli.cpp 的 `rank_fn`，series/harmonic.cpp 的 fork 节点（两个出口）；
  - 表构建用的帧：plan/mul.cpp（5）、mulmid.cpp（4）、gcd.cpp（4）、fold.cpp、residue.cpp、spectrum.cpp、tune.cpp、
    series/engine/merge.cpp（2），在 prepare 之后；radix_format 的 `leaf_space` 每次 flush 之后；
  - 机器栈上的小帧：plan/sqrt.cpp 的 `run_small`、plan/gcd.cpp 的 `gcdext_one`。
- **没有放的：** 核心层每次调用的帧（core/pq16/avx512/pq16.cpp 的 10 处 `frame space(scratch, …)`、core/u52 的 3 处 alloca 帧）、
  核心 MT 代码里每个 rank 的一段（core/ntt48/avx512/instance.hpp 的 11 处、core/pq16/avx512/mt.hpp 的一处量取帧）：都在内核调用里，
  按简报不加指令。NTT48 MT 的 rank 段由内核自己的布局给出，越界会写到相邻 rank 的段里——它们是剩下没有退役检查的子帧。
- 代价见 §6（和 E 用同一个驱动）。

## 4. D：ASan 构建跟踪 mimalloc

- `config/sources.json` 给 mimalloc 的 static.c 加 `variant_flags.asan: ["-DMI_TRACK_ASAN=1"]`（tools/build.py 认这个字段：只在那个
  变体里加的编译选项），也就是它 CMake 的 `MI_TRACK_ASAN`。VENDORED.md 记了；mimalloc 源码没改。
- 实测（`mi/` 的小程序，scratch）：跟踪以后释放的块、空闲的页都下毒，越过块尾写到空闲的邻块会报；但块按尺寸档取整的余量和它的
  填充不下毒（100 字节的块，第 100..119 字节可写；4096 字节的块写第 4096 字节不报），`MI_PADDING_CHECK_BYTES`、`MI_DEBUG=1` 也一样。
  所以只开跟踪，"堆 scratch 帧越界一个字节"仍然看不见。
- 因此 C++ 层的 `scratch_new` 在 ASan 构建里多要 64 字节，放在帧的字节之后、下毒（`SBN4_SCRATCH_REDZONE`，其他构建为 0，代码不变）；
  `scratch_free` 先解毒再 free。
- 门：`backstop_gate` 在 ASan 下多两例：堆 scratch 帧之后写一个字节（经 `cxx::run`）、写已释放的 scratch，都报（use-after-poison）。
- **asan 门禁里的新报告：** 没有。asan 变体 96 个门全部通过；日志里的 AddressSanitizer 报告只有 backstop_gate 自己的三个死亡测试（值栈保护区的 SEGV、上面两例）。所以简报里说的"新的报告"没有可修、可列的。

## 5. C：worker 栈的扫描门（主要交付）

- `tests/gate/worker_stack_gate.cpp`：spec/entries.json 的 50 个 C 级入口，runner 同 stack_gate（同样的操作数、同样 1/2 倍频程的尺寸
  到各自的门禁最大值），但 exec 带一个涂色的 team，查询用 team 的宽度（`threads = w`）。每个入口每个宽度一个新 team
  （team_prepare 涂色，再跑一个空 region，让每个 worker 进入等待），栈 1 MiB：超过默认值的会量出来，而不是停在保护区上；比较对象是
  默认的 256 KiB。声明了 `worker_stack_bytes` 的计划（mul、sqr、mulmid、gcd、gcdext、jacobi、constant、constant_digits、series、
  harmonic）每个尺寸一个新 team，这个尺寸的峰值对它的计划的声明；声明为 0（计划不用 team）时 worker 的栈必须一点没长。还查每个
  C 级入口都有 runner。调用者钉在第一个 CPU 上（不钉时 W4 的一行要 2–22 s：worker 自旋占着调用者的 CPU）。
- 门禁：W2、W4，CPU 2–5，native 2.47 s、checked 2.47 s；ASan、TSan 跳过（同 stack_gate）。扩展层 `worker_stack_extended`：W4 从
  门禁最大值到扩展最大值，W8、W16 在门禁尺寸上——后两者要进程有那么多 CPU（4 个 CPU 上 16 个 rank，每个屏障都要让出 CPU，一遍
  要十几分钟，没跑完就停了），没有时门打印"跳过"；它们的表用 16 个 CPU 的 team 探针跑（bh 的 W16 顺序，两把锁内，15.7 s）：
  `WSG_CPUS=12,13,14,15,8,9,10,11,0,1,2,3,4,5,6,7 taskset -c 12-15,8-11,0-7 build/native/gates/worker_stack_gate extended`。
- 表：`worker_stack.txt`（入口、宽度、峰值、在哪个 n、空闲 worker 自己的字节、次数、team 上跑的 region 数、计划声明的最大值）。
- **结果：没有入口超过默认值，没有计划超过它的声明。**
  - 门禁尺寸上最大 121 728 B（format，W4）；扩展尺寸上最大 142 856 B（div、divrem、sqrt、sqrtrem、sqrtexact、gcd、jacobi、mulmid、
    constant 在 W4 的大尺寸，divrem 在 W16），是 256 KiB 的 54.5 %。空闲 worker 自己 6 424 B（线程描述符、worker_main、等待）。
  - 按族（门禁尺寸 → 扩展的最大值）：整数乘积、除法、开方 108 552 → 142 856 B（W4 的大尺寸、divrem W16）；format 121 728 →
    127 808（W8、W16）；parse 23 880 → 108 552；gcd 族 45 800 → 142 856（W4 的大尺寸）；fp 一次调用 15–96 KB → 127 016（fp_pow、
    fp_log1p 在 W4 的大尺寸；三角族 W16 108 840）；常数、级数 108 552 → 142 856（constant W4 的大尺寸；series W16 115 752）；
    harmonic 67 944 → 128 064（W16）；p(n) 76 936 → 84 232；Bernoulli 92 744；Gamma 71 496 → 92 744；prime_sieve_count 7 016。
  - 计划的声明（最大）：mul / sqr / mulmid 163 840，gcd 族 174 912，constant / series 131 072（W4 扩展 163 840），harmonic 174 912
    （W16 196 608）；实测都在以内（门按每个尺寸查）；各行最大值相比最紧的是 constant 和 series 在 W16：115 752 B 对 131 072（0.88），mulmid 和 constant 在 W4 扩展：142 856 对 163 840（0.87）。
  - 没有在 worker 上跑得比空闲更深的：prime_sieve_generate（按设计串行，team 上 0 个 region）、poly_sieve（W2、W4 都有 18 个 region，
    rank 的工作在值栈上，机器栈比 worker 的等待还浅）。
- 和 mul_team_gate 的旧数（"worker stack 108552 bytes"）一致。

## 6. 速度：E（take 每次都查的代价）、F 的代价、team 的 A/B、准备的时间

方法同 `bench/runs/2026-11-11_tiny`（bench/ab 的配对随机布局）：`ab_run.py link` 每轮一个种子，`tools/layout.py` 给两个归档和驱动的
全部函数排序，两臂用同一顺序各链一个驱动；`ab_run.py time` 在两把锁内、锁频、quiet.py 之后 5 轮 A B / B A 交替，每个进程从
Tctl ≤ 50 ℃ 开始，跑完即删；一行的比取 5 轮的中位数；偏离 ≥ 3 % 且 |t| ≥ 2.78 才标，要第二次同向复现才算。每组跑两次（各自的种子
在 `ab/<组>/arms.json`，原始输出和 report.md 也在那里）。

```
flock … taskset -c 2-5 python3 -B bench/runs/2026-11-11_backstops/ab_run.py link build/ab/r2_e1 bench/runs/2026-11-11_backstops/take_ab.cpp NEW.a TAKE.a
python3 -B bench/runs/2026-11-11_backstops/ab_run.py time build/ab/r2_e1 --cpus 3 --reps 7
python3 -B bench/runs/2026-11-11_backstops/ab_run.py time build/ab/r2_t16 --cpus 12-15,8-11,0-7 --reps 7 --arg-cpus
python3 -B bench/runs/2026-11-11_backstops/ab_run.py report build/ab/r2_e1
```

**E：`frame::take` 每次都查边界**（A = 新，B = 新 + take 里 `SBN4_INVARIANT`，越界时带消息 abort；`take_ab.cpp`，一次调用，region 的 exec，
没有 team；CPU 3）。不保留代码，take 仍只在 checked 构建里查。

| 用例 | 新 ns | 第 1 次 B / A（t） | 第 2 次（t） |
|---|---|---|---|
| sbn4::mul 300 limb | 2219.5 | 1.002 (+1.24) | 1.005 (+1.39) |
| sbn4::mul 600 | 4724.6 | 1.001 (+0.58) | 1.002 (+1.75) |
| sbn4::mul 2000 | 18761.3 | 0.994 (−1.84) | 0.993 (−0.23) |
| fp::div k 300 | 3149.2 | 0.992 (−0.77) | 0.999 (+0.21) |
| fp::div k 1000 | 19082.8 | 1.000 (+1.24) | 1.008 (+1.02) |
| fp::sqrt k 300 | 2554.5 | 0.999 (−1.44) | 1.004 (+0.41) |
| fp::sqrt k 1000 | 19418.8 | 1.000 (+0.44) | 1.006 (+0.69) |
| pi 10⁴ 位（查询 + 执行） | 115088.7 | 1.003 (−0.37) | 1.000 (+0.84) |
| format 1000 limb | 45280.8 | 1.005 (+1.29) | 1.000 (+0.92) |
| parse 1000 limb | 3404.5 | 1.001 (−0.98) | 1.012 (+1.02) |
| **全部** | | **0.998 (−0.72)** | **1.004 (+1.28)** |

结论：在方法的分辨率（整组约 1 %、单行约 3 %）以内量不出代价，两次都没有一行到 3 % 的线。take 一次多一个比较和一个不跳的分支，
这些调用每次只 take 几次到几十次，相对它们的工作太小。fp k = 300 走 S 核，几乎不 take；它们在这里是对照。

**F：退役检查的代价**（A = 旧 5b52cf93，B = 新；同一个驱动）：

| 用例 | 第 1 次 B / A（t） | 第 2 次（t） |
|---|---|---|
| sbn4::mul 300 / 600 / 2000 | 1.000 / 1.001 / 1.000 | 0.997 / 1.009 / 1.001 |
| fp::div k 300 / 1000 | 1.007 (+5.29) / 1.012 (+3.33) | 0.993 (−1.42) / 1.002 (+0.67) |
| fp::sqrt k 300 / 1000 | 0.998 / 1.001 | 0.998 / 1.008 (+2.76) |
| pi 10⁴ 位 | 1.003 | 0.999 |
| format / parse 1000 | 1.003 / 1.002 | 1.001 / 0.999 |
| **全部** | **1.001 (+1.14)** | **0.998 (+0.26)** |

第 1 次 fp::div 族 1.009（t +4.41）低于 3 % 的线，第 2 次 0.996，不复现。F 在这些路径上量不出来（PQ16 乘积每次执行多一次比较：建表
之后；fp 的计划层乘积同样）。

**team 的 A/B**（旧对新：B 的保护区和区域的 team 段，F 的检查；`team_ab.cpp`：region 自带 team，默认 team_options，调用者钉在
第一个 CPU 上，worker 自己钉；bh 的 W16 顺序 12–15、8–11、0–7，W8 取前 8 个；整组和兄弟锁频）：

| 用例 | 旧 | 第 1 次 B / A（t） | 第 2 次（t） |
|---|---|---|---|
| W8 mul 100000 limb | 440.9 µs | 0.983 (−2.46) | 1.008 (+1.74) |
| W8 mul 1000000 | 5.393 ms | 1.001 (+1.44) | 0.999 (−0.53) |
| W8 fp::exp k 100000 | 45.76 ms | 1.001 (+1.19) | 1.000 (−0.34) |
| W16 mul 100000 | 450.7 µs | 0.987 (−1.51) | 0.989 (−1.28) |
| W16 mul 1000000 | 3.025 ms | 1.004 (+2.84) | 1.001 (−0.63) |
| W16 fp::exp k 100000 | 30.86 ms | 1.001 (+1.03) | 1.003 (+4.10) |
| **全部** | | W8 1.000、W16 0.998 | W8 1.002、W16 0.995 |

没有一行到 3 %：worker 栈从（可能的）透明大页换成 4 KiB 页、区域的 VMA 多了几段，都量不出来。W16 fp::exp 第 2 次 1.003（t +4.10）
是 0.3 %。

**准备的时间**（`setup_time.cpp`，CPU 2–5 锁频，W4；每种 40 次的中位数，5 轮；创建 + 销毁）：

| 用例 | 旧 | 新 | 新 / 旧 |
|---|---|---|---|
| region 64 MiB，无 team | 2.07 µs | 2.90 µs | 1.46 |
| region 1 GiB，无 team | 2.26 µs | 2.62 µs | 1.20 |
| region，物理内存大小（默认），无 team | 2.85 µs | 3.23 µs | 1.21 |
| region 1 GiB，W4 team | 1058.5 µs | 1088.2 µs | 1.026 |
| team_prepare + team_destroy W4（调用者的存储，已触碰） | 1026.6 µs | 1041.4 µs | 1.014 |

- 没有 team 的区域多一次 mprotect、销毁时多一段 VMA：+0.4–0.8 µs。按调用建区域的驱动（p(n)、常数）每次的工作是毫秒以上，可以忽略。
- 有 team 时创建约 1 ms，几乎全是 team_prepare 里 1 ms 的 TSC 校准（`tsc_per_ns`，以前就有）；保护区多 15 µs（3 次 mprotect、
  销毁时 3 次还原，存储已提交时要改页表）到 30 µs（区域里）。

## 7. 结果和报价：逐位相同（`ident.cpp`、`quotes.cpp`、`probe.sh`、`cmp.py`）

- **结果**（`ident.cpp`）：50 个 C 级入口，worker_stack_gate 的 runner 原样（同样的操作数、门禁的 1/2 倍频程尺寸、查询用 team 的
  宽度），在 region 的 exec 上（w 1）和 2、4、8、16 个 rank 的 team 上（16 个 CPU，bh 的 W16 顺序，team 探针）；每次之前把三块输出
  （out1、out2、text）填成固定图样，之后对三块整体取哈希。**6 930 个用例，旧对新 0 个不同**（两个输出的 sha256 相同，
  `probe_outputs.sha256`；`probe_cmp.txt`）。
- **报价**（`quotes.cpp`）：33 个计划族的查询，宽度 1、2、4、8、16；整数（mul、sqr、4:1 的 mul、mulmid、div 三种、sqrt 三种、gcd、gcdext、
  jacobi、format、parse）1/4 倍频程到 2²² limb；fp 族同 R1b 的探针，k 1..64、再每次 +k/16 到 20000；常数（pi、e 的值和十进制位）、
  Chudnovsky 级数、harmonic、Gamma 的上下文 2⁶..2²⁴ 位；素数筛、多项式筛、p(n)、Bernoulli。每行：状态、frame_bytes、整个计划值的
  FNV，限额 1 字节时的状态和 needed。**27 520 行，0 个不同**（逐字节）。
- `team_storage_bytes` 按设计变了（每个 worker 多 256 KiB），默认栈：W2 290 816 → 552 960 B，W4 815 104 → 1 601 536，W8 1 863 680 →
  3 698 688，W16 3 960 832 → 7 892 992；W1 不变（`probe_cmp.txt` 末尾）。

## 8. 变异（`mutate.sh`，`mutate.txt`）

backstop_gate 和去掉某道保护的代码一起链（变异后的 region.cpp / team.cpp / integer.cpp 的目标文件放在归档前面，归档里的同名成员
就不再被拉进来；F 的检查在内联的 exec_fork、cxx::run 里，所以门编译时用变异的 frame.hpp 头；不重建库）：

| 变异 | 门 |
|---|---|
| 无（对照，native、asan） | 0 个失败 |
| A：region.cpp 不 mprotect 保护区 | 4 个失败：maps 里值栈之后是 rw-p，三种越界都没死 |
| B：protect_guards 什么都不保护 | 9 个失败：三个 worker 的保护区、区域 team 的三个、三种溢出都没死 |
| F：`SBN4_FRAME_RETIRED` 为空 | 3 个失败：exec_fork 两种、cxx::run 的堆 scratch |
| D1：mimalloc 不带 MI_TRACK_ASAN（asan） | 1 个失败：写已释放的 scratch 没报 |
| D2：scratch 不带红区（asan） | 1 个失败：越过堆 scratch 帧一个字节没报 |

第一次跑 F 时变异的头在 `-Isrc` 之后，门照常通过；改了 include 顺序以后是上表。

## 9. 门禁、提交、文件

- `tools/build.py check`：native、checked、asan 各 96 个门全过（原来 94 个加 backstop_gate、worker_stack_gate）；`extended` native：
  29 个里 28 个通过（worker_stack_extended 11.4 s；整层 524.1 s，上限 600 s）；**stack_extended 失败：gamma 的机器栈 519 248 B（n = 724）> 声明的 491 520 B**。旧树（5b52cf93 的 stack_gate.cpp、旧归档 5803a64d）跑扩展同样失败、数字一字不差，是以前就有的（§10）。最慢的门没变：ntt48_gate 4.63 s、fp_exp_large_gate 4.57 s（native）。
- 机器码（`tools/same_code.py` 旧对新，`same_code.txt`）：64 个函数不同，全在 region、team、带退役检查的计划层函数（含内联了 exec_fork 的 fparts、
  series，内联了 cxx::run 的 cxx 函数）；**没有一个核心层函数**，`frame::take` 不变。
- 提交（`refactor`）：a24d8498（A、B、F 和 backstop_gate）、536ef89b（D）、f4fa3a5b（C）、本目录所在的提交（文档和这个目录）。
- 文件：src/region/region.{cpp,hpp}，src/team/team.{cpp,hpp}，src/team/exec.hpp，src/common/frame.hpp，src/cxx/scope.hpp，
  src/cxx/integer.cpp，src/plan/{mul,mulmid,gcd,fold,residue,spectrum,tune,radix_format,sqrt}.cpp，src/series/engine/merge.cpp，
  src/series/harmonic.cpp，src/partitions/pn.cpp，src/special/bernoulli.cpp，tools/build.py，tools/abort_points.py，
  config/{sources,tests,extended}.json，third_party/mimalloc/VENDORED.md，tests/gate/{backstop_gate,worker_stack_gate}.cpp，
  docs/audit/abort-points.md，docs/design/allocation-needs.md（§8 "区域的保护"），docs/design/team-api.md（§12）。
- 这个目录：驱动和探针的源码、`ab_run.py`、`probe.sh`、`cmp.py`、`mutate.sh`；`worker_stack.txt`（C 的表）、`probe_cmp.txt`、
  `probe_outputs.sha256`、`mutate.txt`、`ab/`（每组的原始输出、种子、锁频、quiet、report.md）。二进制、探针输出、旧树都在
  build/scratch，已删。

## 10. 没做的、看到的

- **hugetlb 两支没有运行过：** 这台机器没有预留大页（不能 sudo），hugetlb 区域的保护区、team 段换成 4 KiB 页、调用者 hugetlb 存储上
  `guarded` 为 false 的退路，都只能编译、按代码核对。
- **lock_stack 加 team：** 保护区被锁定、提交（每个 worker 256 KiB）。要省掉，区域得在 team_prepare 之后按段 mlock（需要知道 team 的
  布局），或者 team 自己负责锁它的栈；没做。
- **核心 MT 代码里的子帧没有退役检查**（NTT48 instance 的 11 处 rank 段、PQ16 mt 的一处）：在内核调用里，按简报不加指令。
- **W8、W16 的 worker 栈扫描**在构建用的 4 个 CPU 上跑不完（16 个 rank 挤 4 个 CPU，每个屏障都要等让出 CPU），扩展层在那里跳过，
  表来自 16 个 CPU 的探针。要进门禁得给扩展层更多 CPU，这是主人的规矩，没动。
- **team_prepare 每次 1 ms 的 TSC 校准**主导有 team 的区域创建（1.06 ms）；按调用建 team 的驱动每次都付。
- 计划层只有一部分计划声明 worker 栈（R9 要统一）；这次实测的峰值（≤ 143 KB）可以作为那时的起点。
- **以前就有的：gamma 的机器栈超过声明。** `stack_extended`（stack_gate 的扩展层）：gamma（无上下文，n = 724 limb）519 248 B >
  spec 的 491 520 B（480 KiB），还在契约 01 的 512 KiB 链上限之内（524 288 B）。5b52cf93 的树和库一样（R2 之前就失败），R2 没改。
  门禁层（到 64 limb）不到这里，所以 94 个门都绿。没修：不在这个包里。

