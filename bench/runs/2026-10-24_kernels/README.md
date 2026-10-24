# 内核和 CRT 能优化什么（2026-10-24）

主人："please try and see what can be optimized in our kernels. I doubt the difference would be that big; however the CRT diff could be real. y-cruncher specified that they 'used some shady fp in CRT'"

方法：探针 ntt48mt 两个构建（旧 = 32fdc0ba 的工作树，新 = 改动后，`build.sh` 的 SRC），交替进程，PROBE_HASH 比较输出（全部相同）；`ab.sh` / `abstat.py`；计数器和 `perf record`（cycles / instructions）。

## 1. CRT 不是差距所在

- 我们（emit.hpp `direct_compose`，NP ≥ 5）已经是浮点估商的显式 CRT：残数预乘余因子的逆，X = Σ a_q·(M/p_q) − round(Σ a_q/p_q)·M，商用 double 的 fmadd 累加再取整。这就是 y-cruncher 说的那种 "shady fp"。
- 探针 knob 16 跳过 CRT（输出错，只看时间，`crt.txt`）：CRT 占整个调用 5–9%（W1 和 W8 一样）。就算快一倍也只省 ≤4.5%。指令也少：约 3 M/次，y-cruncher 推断的 CRT 约 16 M。
- emit 真正的大头是它的 gather：每个素数每个向量都走通用的 Bailey 平面寻址（plane_at / plane_off），约占 emit 指令的三分之一。

## 2. 改了什么（16358374）

| 改动 | 内容 | 效果 |
|---|---|---|
| emit 的线性 gather | Flat 平面是线性的（plane_off(0, v) = v·48）：平面留在缓存时（< 12 MiB）每个素数一个指针走 | 指令 −9.5%（87.7 → 79.4 M），周期 −3.4%（262144 sqr W1） |
| 平面整行存 | 缓存里的平面也按"四个 48 字节槽 = 三整行"存（普通存储），不再每槽一个掩码存储 | sqr W8 0.97–0.99（`ab_store_w8.txt`） |

两项一起（`ab_both_*.txt`）：W8 75K–262K mul 0.968–0.980、sqr 0.952–0.957；W1 131K–262K 0.954–0.981；大尺寸（平面 ≥ 12 MiB，新路径不生效）0.97–1.006（`ab_w1_big.txt`，5 轮）。逐位相同。

bh（服务 v4-1024s，`service-*.json`）÷ v4-1024q：W8 64K–262K 0.967–0.993、W4 0.967–0.977，256K 以上约 1.00。W1 对 v4-1023ae（前一天的记录）64K–262K 0.957–0.980，512K–2M 1.02–1.03：同一轮交替 A/B 是 0.97–1.006，是跨运行漂移。

## 3. 试了不留的

- b52 的 vpmullq 写法（1 个 IFMA 求商 + 2 个 64 位低乘积，不清零不掩码，结果逐位相同）：W1 0.99–1.03、W8 0.99–1.01，中性（`ab_mull_*.txt`）。IFMA 和 vpmullq 用同样的乘法端口；清零是重命名阶段的零习语，不占执行端口。
- 更长的预取距离（16 KB、32 KB）：没用（`ab_pf*.txt`）。

## 4. 剩下的空间

262144 sqr W1 周期（新）：emit 24%、flat_product_fn 18%（整行存约 6.5%、8×8 逐点平方约 5%）、变换约 41%、解码 7%（W8 10%）。

- 变换：每次调用约 10 M 个 IFMA，每周期 2 个的下限 5.2 M 周期，实际约 8.1 M：已经在 IFMA 峰值的 ~64%。再快只能靠调度细工，估计最多总时间的 4–8%。
- 团队上的"一次解码"：做了，不留（见 §5）。
- y-cruncher 的优势（W8 155K–440K，指令少 16%、IPC 相同）不在 CRT，也不像在单个蝶形的模乘；剩下的差距分散在搬运（gather、存储、解码）和变换的调度上。

## 5. 团队上的一次解码（主人："Please try"）：不留

做法（`decode_team.patch`）：`flat_decode_once(g, team)` 对团队计划为真；各 rank 认领 512 个向量的块（先 A 后 B），把所有素数的残数写进平面（`flat_decode_all` 加了向量区间），一个屏障，然后每个 rank 从自己素数的平面解包（现成的 decoded 路径；乘法时 A 的谱在 rank 的 span 里）。gate 全过，输出逐位相同。

同一个探针二进制，knob 17 切换（`abknob.sh`，3 轮，`ab_dec_w*.txt`），一次解码 / 每素数解码：

| 宽度 | mul 几何平均 | sqr 几何平均 | 范围 |
|---|---|---|---|
| W8 | 1.041 | 1.022 | 0.968（262144 sqr）– 1.130（262144 mul） |
| W4 | 1.020 | 1.013 | 0.987–1.051 |
| W2 | 1.020 | 1.016 | 1.001–1.030 |

写 8 个平面再读回来、再加一个屏障，比每个素数重复读输入（2–4 MB，在 L3 里）更贵。撤回；库回到 16358374。
