# v4 FFT 段多线程方案（Codex，2026-10-22）

依据主树 `507e385`、BRIEF §7（含MWAITX与满载频率追加）独立设计。
未读Claude方案，只读用户后来授权的 `claude/probe/`；未改src、编译或新增性能计时。
下文代码路径相对v4；`v3/`指`/home/dev/bigint/libsbn_v3/`；省写的engine/variable/ct.hpp在`src/core/pq16/`。
`n`是等长操作数limb数，`t=an+bn`；`N=M·b`是复数谱点数，b是分支长度，勿混用。

## 结论

先做**调用方持有的持久team＋当前浮点图的2/4/8物理核执行**，输出暂串行；
本机等待优先验证 **MONITORX/MWAITX**，保留futex回退，不再把长期纯自旋当默认。
8核内尽量维持块内连续执行；到71k limb附近，16核优先比较**fold的环与修正积各占一个CCD**，
不是先把每个FFT阶段均摊到两个CCD。42 GB/s的跨CCD通道足以抵消翻倍算力。

第二步并行emit：保持原FP/pack操作，以**多位carry段函数**做扫描和修正，保留原跨front closure。
线程上限、实际宽度、阶段任务数分开；小尺寸走原W1且不碰worker，不沿用旧`_w`的另一张图。
当前S阈值实际为225/285（`src/gen/route_mul.hpp:12`），不是简报的245/347；不借本轮重做它。
范围一直覆盖t≤147456；最后一段不只最大M7：N196608/M3的fold也覆盖到147456
（`src/gen/pq16_fold.hpp:214`）。所有新宽度都要保持现有准入及fold边界。

## 1. team运行时、同步与契约

**所有权。** `team_prepare(config,storage)`显式创建线程及栈，允许资源失败并回滚；
调用者持有team，rank0是调用线程，单team一次只有一个外部操作，支持显式、不重叠的子scope。
`execute(plan,tables,scope,frame)`同步返回；无隐式全局池、无执行中建线程或偷取父frame。
借用v3的创建回滚、创建者run/destroy、send/join票据和静态区间切分
（`v3/src/runtime/team.cpp:84`、`:128`、`:177`、`:194`、`:220`）。
不直接移植旧arena/ComputeLease，也不固化32线程、256KiB栈／64KiB guard
（`v3/src/runtime/team.hpp:9`；`docs/contracts/03-kernel-layer.md:136`）。

**计划与资源。** PQ16的M层保留原W1接口、无失败的O(1)调度描述及闭式need，不新增可失败query
（`docs/contracts/05-planning.md:69`，`docs/contracts/02-resources-failure.md:66`）。描述记录actual_workers、
两向stage/leaf配方、grain、placement/等待策略及worker frame偏移；max_workers只是上限。
只读显式参数和调优表，不读当前时钟或worker忙闲（`docs/contracts/05-planning.md:113`、`:182`）。
减宽／减并发的资源阶梯和insufficient属于L层或外层资源准备；线程创建失败归team_prepare，满足前提的PQ16执行不失败。
常驻team控制块、线程栈/guard与本次operation workspace分开报价；原PQ16忽略workers的公式须改
（`src/core/pq16.cpp:61`）。owner预切独立子frame，全部join前父帧不可rewind（`src/common/frame.hpp:57`）。

**同步选择。** 外层先保留每worker的issued/completed票据，只唤醒本次实际rank；
不能让容量16、实际4的pool用一个共享futex任意wake(3)，否则可能唤醒错误的空闲rank。
一次FFT进入固定参与者gang region，内部可用共享phase epoch＋每rank独占cache line的ack；
发布descriptor→release epoch，worker acquire后执行→release ack，leader acquire全部ack后复用描述符。
空任务rank仍完成本阶段协议；不能擅自退出固定人数barrier。子scope有自己的epoch和rank集合。
W1直接调用现串行入口；默认静态连续ranges，先不引入每叶子一次共享原子或工作窃取。

v3 region barrier每轮无条件futex wake；idle/join默认1ms与barrier的512 pause是两套策略
（`v3/src/runtime/team.cpp:18`，`v3/src/runtime/linux/sync.hpp:11`、`:26`）。
新实现分开idle、join、阶段等待：短有界pause快路后用MWAITX；显式quiesce／省电策略才转futex。
MWAITX协议是acquire检查→MONITORX→acquire复检→定时MWAITX→循环；容忍伪唤醒，监视地址寿命覆盖所有等待者
（`claude/probe/mtprobe.cpp:250`）。MWAITX不替代内存序；转futex仍须防漏唤醒的parked握手，不能随意削弱v3的SC协议。
普通缓存写由release/acquire发布；NT写另需sfence。首版PQ16不引入NT。

setup一次检测等待能力，专用指令隔离；AVX-512并不保证MWAITX，无能力／不可执行则futex。
100000是探针的定时参数，不能按锁定4.55 GHz擅自换算或直接固化成最优值。
§7实测单worker空闲2ms后MWAITX唤醒0.25–0.32µs、7worker包功耗约21W；
futex为12–14µs、18–19W，自旋为53–55W并升至69℃。这支持选择候选，不证明整队唤醒也只有0.3µs。
空fork/join的0.11/0.15/0.20/0.87µs是热、无负载、best-of-four，不是v3定向send或真实FFT的median。

**fresh。** team创建/销毁可在调用外，但本次路由/调度、适用的query/prepare、真实唤醒、派工、join、清理全部计时。
分别报告连续调用、空闲后MWAITX、长空闲futex；不把预唤醒移到窗口外。另报一次性建队成本。
所有rank遵守相同rounding/MXCSR/FTZ/DAZ契约；回调noexcept，执行中不取消、无worker残留任务。

## 2. PQ16怎么切、多少join、怎样保持逐位相同

先冻结**现有每条入口的实际图**。classic PFA当前forward是mem_r22＋classic shape，
inverse却是odd_leaf/odd_inv；branch2048两向leaf分别64/32。CT/variable的M>1才两向均odd plan
（`engine.hpp:1591`、`:2356`，`variable.hpp:240`）。不能统一成一个odd_plan，不能直接打开旧`_w`。
保留根位模式、FMA关联、全局sc/qsc、Half/wrapped、narrow/wide判定与每个叶子的内部顺序。

设H为合法chunk：H整除分支长度，各剩余stage/leaf长度整除H；执行原plan的suffix，不重新调用shape_of(H)。
s_f/s_i是两向大于H的祖先级数。首版的完成批次为：
1. 输入＋现有首级；MUL把A/B任务合并派发，SQR只有A。
2. s_f个跨块祖先级，每级一个批次。
3. (operand,branch,chunk)任务，连续完成块内forward suffix及原叶子。
4. 全部PQ镜像闭包＋已融合inverse leaves，一批完成。
5. (branch,chunk)的inverse suffix；随后s_i个祖先逆级。
6. 暂由caller执行原融合emit/closure。

完成点数 `J=I_input+s_f+I_fwdSuffix+I_PQ+I_invSuffix+s_i`；四个阶段都非空时J=s_f+s_i+4。
空阶段不派发；这是依赖完成点，不是每次都park/wake。合并所有PQ octaves/branchpairs，避免逐octave派发。
M1/N16384：输入r4→r8@4096→r8@512→leaf64；H4096时J4，MUL suffix8任务、SQR/inverse4任务；
H2048时J6，任务数16/8，适合8核；H1024仍J6，但不代表这个尺寸值得跨CCD。
最简两核MUL可A/B各自完整forward→PQ→inverse块/外级→串行emit，J=s_i+3；平方不能照搬。

大例：CT/16b N229376=M7×32768，分支图r4@32768→r8@8192→r8@1024→leaf128；
H8192时s_f=s_i=1、J6，MUL suffix56任务、SQR/inverse28任务。单谱3.5MiB、乘法双谱7MiB。
H8192仅数据128KiB，另有根、栈和staging；H2048的数据才是32KiB。
依据：`engine.hpp:336`、`:1285`、`:1342`；旧`pq16_chunk_tier`的32768是分支复点数，且其下不派块（`:1461`）。

**切口细则。** classic M1可用`pq16_input_rng`；variable M1按原j+=32、CT16u按j+=16、wide M>1按j+=8。
每个输入radix-M蝶形的所有分支输出归同一任务，根索引使用global j；Half/wrapped按整个operand决定一次
（`engine.hpp:683`，`ct.hpp:109`，`variable.hpp:220`、`:223`、`:233`）。
PFA输入需补range adapter：i0处residue为(branch_id·b+16i0)%M，tw-form的sp/rm也须重建，不能只偏移指针
（`engine.hpp:916`、`:967`）。r8已有不交叉的flattened range，odd r4按原body提取同图range（`:1024`）。
PQ必须连同镜像伙伴归一个任务：self octave用gr=3g0−1−gl；head0/1、base128特殊处理；
leaf128把相邻偶/奇gl作为原子单位。CT cross用(branch_id,M−branch_id)、gr=b/64−1−gl
（`engine.hpp:1798`，`ct.hpp:118`）。只按branchpair派M7至多4任务，须再聚合合法gl-pairs成ranges。

**归属。** 输入tile同时写多个quarter/branch，阶段间所有权变化不可完全消除；后续PQ与inverse尽量保持同owner。
保留谱2048/2304页内偏移，不新增全谱清零；输入worker完成初写，静态范围稳定复用
（`engine.hpp:414`）。2MiB虚拟对齐不保证THP，也不等于NUMA放置；A/B同大页时不能分别做页级first-touch。

**fold。** ring与C(k)数学独立，先比较顺序复用与显式invoke2分区：
`Tfold≈max(TR(pR),TC(pC))+重建+外join`，pR+pC≤上限；两支不能各自嵌套占用整个team。
`mullo`可能调用另一个完整/折回FFT（`src/plan/fold.cpp:95`、`:110`），子plan必须继承自己的scope和预算。
71k附近C(k)绝不是标量尾巴：n71468、M7环114688时k28248；t147456、M3环98304时k49152。
ring放一个CCD、修正积放另一CCD，只交换必要输入／低积结果，可避开每级跨CCD搬运。
记环长c，输出out[0:c)与out[c:t)不重叠；workspace从原先两支峰值max变成并发求和，还须计预归约副本与表
（`src/plan/fold.cpp:48`、`:54`；输出不alias输入见`src/plan/mul.hpp:43`）。

## 3. 线程数、放置、调优表

初始候选而非承诺阈值：n≤512保持W1；1024–2048试W2；4096试W2/W4及warm W8；
8192–16384重点W4/W8；32768到FFT边界重点同CCD W8和分CCD的fold子任务。
W16资源上限允许实际只用8+2或8+4；必须胜过最佳较小宽度。SMT最后独立研究，不默认启用。
MWAITX出现后，不再用12µs futex延迟否决所有≤2048的MT；但无MWAITX的默认策略仍应保守。

**满载频率改变放置优先级。** §7的FMA负载下CCD1 W1/2/4/8为4.432/4.446/4.40/4.32–4.35GHz，
CCD0对应约4.48–4.51；W16为4.388。请求同为4.55不代表交付同频。
建议主实验新增caller=3的CCD0集合：W2=(3,2)，W4=(3,2,4,5)，W8再纳入0,1,6,7；
前提是主人安排服务器/agent等负载迁出或暂停，双锁本身不能隔离这些负载。本轮不擅自改其亲和性。
未能隔离前保留现CCD1集合并明确条件；两套原始记录不可混在一条“纯线程加速”曲线上。

同时报 `Tp@placement / T1@同caller` 与 `Tp@placement / T1@CPU3`；全程用墙钟，不用聚合cycles修正成虚拟同频。
FMA满载频率也不是FFT的频率证明；记录真实每核忙时频率、温度、package功耗和L3邻核负载。
例如CCD1 W8相对CPU3约损失3–4%的计算频率，不能全部误归因于同步或把它用归一化抹掉。

表键增加op、线程上限档、placement/等待策略类、调度版本；表值存actual_workers、shape、H及fold分配。
MUL/SQR、linear/fold、短边比例各自校准；查询不临时测时或探测park状态。宽度未知时保守回退W1。
调优必须匹配fresh多组输入和页策略，不能重复hot调优偏爱大N的问题
（`bench/runs/2026-10-21_routes/README.md:91`）。保留现W1表作为候选、按1.5%容差平滑，但3%且重复显著才提升新宽度档。

## 4. 输出carry：准确的段摘要与修正

第一版先保留串行emit；并行版只切**原front内部完整pack块**，保留原跨front/tail/cyclic closure次序。
classic切在完整8-limb pack后；variable切在完整64-digit块（B limbs）后，narrow/wide16保持其完整块。
j边界取256 complex点可让每front的8B limbs为64B整行；任意word对齐不是合法codec切口
（`engine.hpp:2001`、`:2056`；`variable.hpp:73`、`:119`、`:291`）。

令β=2^64，段长m≥2 limb。保留原FP/round/pack，每段从零边界状态产出U及尾进位h，
先逐codec证明整数恒等式 **S=U+hβ^m，0≤U<β^m**。边界量是hi_lane7+cin，不是一位cin。
类型上h≤β+2^32−2；可取H=2β−1，摘要h、阈值均用128位，覆盖0≤c≤H。
`F(c)=h+floor((U+c)/β^m)=h+[c≥τ]`，`τ=min(β^m−U,H+1)`；F输出仍<H，域封闭。
这条H界证明传递闭合，不替代各codec的S恒等式证明，尤其不能切进2^(2B)槽或拼字中间。

摘要覆盖完整逻辑pack段，包括输出截断后未写入的limbs；不能把size截断处当数学段尾。
另记低2字、低两字之后首个非FF位置／全FF标志；这些在原输出遍收集，无需再扫谱。
复合G∘F：F为常函数时返回常量G(h)；否则比较G(h)与G(h+1)，相同则常函数，否则阈值仍是τ。
因此是结合的函数复合，可prefix-scan；P仅几十至百时owner顺序O(P)扫描更简单，不必为了logP增加barrier。
得到每段真实多位c后，在本段低2字做精确加法；溢出则把已知FF run置零、增加首个非FF字。
低两字与c的真和可能需129位，必须逐limb加法／显式检测溢出；饱和阈值也用借位计算，不能构造1<<128。
repair只写本段拥有的实际out/tail；摘要中的未存储逻辑limbs仍参与outcarry和signed witness计算。
整段贯穿时只通过已计算的outcarry传递，不能越界写邻段；最坏可能重写整段，不是“只修第一字”。
各front导出准确128位trailing scalar，再由适配closure按原for-front次序处理；不要硬塞回q_chain.cin。
依据：`engine.hpp:2059`、`:2078`，B16多carry回退见`variable.hpp:84`。

**signed。** 全局F、K=m_bias(2^B−1)、coefficient_terms及narrow/wide选择不按worker重算，m_bias仅全局首块注入一次。
若偏置区结束于limb E，偏置和为m_bias(β^E−1)，注入后整体为P+m_biasβ^E。
因此保留原tail及判定：结果末尾到E为零，必要的下一front起点为m_bias、后续spill为零；
无下一front时末carry为m_bias。tail中低于真实输出末尾的shadow不重复当作payload。
只在scan/repair完成后运行原验证逻辑（`variable.hpp:176`、`:188`、`:248`、`:304`）。

**cyclic。** 不注入linear的m_bias，保持原end-around closure及最终零代表规范化。
多位c也可能穿过第一整圈，不能沿用“只有全FF才会这样”的注释证明：基数16时[15,14]+17就是反例。
环长≥2且c≤H时，一圈溢出≤1；若溢出，余数<c，下一次加1不会再穿一整圈。
代码原while仍可保留（`engine.hpp:2092`，规范化见`src/core/pq16.cpp:223`）。

**fold重建。** Q=(R_low−lo) modβ^k，段借位函数为`b_out=g∨(p∧b_in)`，
g是borrow_in=0的借位，p是该段差全零；复合为(g2∨p2g1,p2p1)。修正处理整个zero run，不能写邻段。
先按原规则处理R全FF的零代表；末borrow还可能穿过R[k:r)进入高Q，首版保留原sub_1。
plus-ring另有carry+top可能为2，不能套一位接口（`src/plan/fold.cpp:14`、`:22`、`:38`）。

**实现成本。** 输出遍直接写provisional limbs＋摘要，join→owner scan→并行repair→join→旧closure；不新增全系数数组。
每worker现有stage约7KiB计入栈上界；若搬进worker frame则改计workspace，不重复报价；tail只留一份。
每front每worker一段时P≤7p，按128B/段粗预算，p16元数据约14KiB。
精确need还要算chain、对齐和最坏修正流量；相对串行emit新增两个完成点。
CPU0/1上的抽象整数枚举通过51200个carry复合、512个borrow用例；这不是SIMD codec或FP门禁的替代。

## 5. 按尺寸估计、上限与带宽约束

以下是**条件预算，不是实测或置信区间**。旧N16384 profile若只并middle，MUL的W2/4/8/16零开销上限
约1.58/2.22/2.79/3.20倍；连input也并、emit+other串行，则约1.79/2.94/4.36/5.73；SQR约1.71/2.66/3.68/4.55。
不能把这些分割合成到所有shape后称统一上限（`bench/runs/2026-10-21_ycgap/counters-4096.txt:19`）。

用BRIEF的各尺寸T1，假设s∈[.12,.17]、J=6，取空flag成本j_p=.11/.15/.20/.87µs；
**人为设整次额外δ∈[.3,3]µs**，含初次整队唤醒、阶段等待及派发相对热flag成本的增量，未获实测界，则
`Tp/T1=s+(1−s)/p+(6j_p+δ)/T1`。下表区间含MUL/SQR，尚未加入迁移、失衡和频率差：

| n limbs | W2/W1 | W4/W1 | W8/W1 | W16/W1 |
|---:|---:|---:|---:|---:|
| 2048 | .61–.86 | .41–.67 | .31–.59 | .47–.84 |
| 4096 | .58–.72 | .37–.52 | .27–.42 | .31–.51 |
| 8192 | .57–.65 | .35–.44 | .25–.35 | .24–.36 |
| 16384 | .57–.61 | .35–.41 | .24–.31 | .20–.28 |
| 32768 | .56–.60 | .34–.39 | .23–.29 | .19–.25 |
| 65536 | .56–.59 | .34–.38 | .23–.28 | .18–.23 |

真实预算按阶段计算：`Tp=Tsetup+Tserial+Twake+Σ同步+Σ max(Wphase/p_eff,Dlocal/Blocal,Dcross/Bcross)`。
频率/核差异进入Wphase与p_eff；互不重叠的交换另加。D是穿过该cache/CCD边界的字节，不是所有load/store之和。
§7私有L3读W2/4/8的271/559/959 GB/s，对每MiB分别至少3.87/1.88/1.09µs；
同CCD四对交接仅214–229 GB/s，约4.6–4.9µs/MiB；DRAM每CCD纯读约60 GB/s，约17.5µs/MiB。
内存纯写仅约47–52 GB/s；FFT混合读写尚未测，不能把60当通用读写总带宽。
跨CCD42 GB/s是所有pair的**合计单向读阶段**，不是每核带宽，也不是已测双向总和
（`claude/probe/mtprobe.cpp:440`）。1/2/3.5MiB分别约25/50/87µs。

例如按上述profile分割，n65536的W16相对W8仅多约54µs MUL、34µs SQR的计算/同步余量；
关键路径若增加一次2MiB、不可重叠的跨CCD交换，前者几乎吃光、后者反而更慢。
这是给定交换量的敏感性，不是声称每个FFT必搬整谱。N229376的双谱7MiB即使小于32MiB L3，也不能忽略所有权流量。
M7跨CCD按完整branch镜像对分4+3，分支内等成本阶段的8+8核平衡上限约14核；输入和最终radix7另算且仍有跨域读。
所以16核主要先验证fold两子积各留一CCD的模型，不直接采用表中乐观W16数字。

MWAITX使1k–2k重新值得探索，但默认门槛不能由这张假设表下降。无MWAITX的2ms futex场景，
单worker的12–14µs中位吃掉2k的大部分理想节省，33–53µs p90已超过整个2k调用；整队最慢rank尚可能更贵。
建议未验收前n≤1024默认W1，2048条件试验；每个宽度必须对最佳较小宽度有稳定完整收益。

## 6. 测量、原型顺序与go/no-go

本轮不重复§6原语；下一步测的是**真实team＋FFT／fold的完整调用**，不是再测空flag。
A. 先建立caller-owned team、显式quote、MWAITX/futex后端和FP环境契约；准备/销毁/失败回滚及漏唤醒压力测试。
   同一recipe串行执行新ranges，与原路径逐阶段谱memcmp、最终整数比较，之后才启用多核。
B. 首个MT做两核双forward的MUL、以及SQR的范围并行；取n1024/2048/4096/8192，分别连续、100µs、2ms间隔调用。
   间隔在调用外，本次唤醒在调用内；比较MWAITX与futex，不提前热身掩盖wake。实际整队δ若大于预算就重新设门槛。
C. 扩4/8核到CT/variable、非二次幂及大fold；记录phase、任务分布、L2/L3/跨域流量、每rank忙时频率和功耗。
   空flag数字与真实body差多少必须可解释；小尺寸选W1要无广播/park开销。
D. W8稳后再做并行emit与16核fold分区；每阶段单独守住空间报价和同图，避免同时改layout/root/codec。

正确性覆盖196个线性形状、194个fold范围、MUL/SQR/不平衡、满周期wrapped、odd特殊计划、head/leaf128、
signed偏置与tail、长FF/zero carry、别名禁止条件、每worker边界canary；native/checked/asan和定向并发检查。
原FP图及数值环境不变才沿用原包络；若改根/FMA/分解，必须另立准入，不混进本轮“并行等价”。

保留宽度的门槛：完整fresh比最佳较小宽度快≥3%且5轮|t|≥2.78，另一独立布局组复现；
1.5%用于表的容差和边界平滑，不作新线程档的充分证据。边界含非二次幂、资源回退和高分位，不只看平均。
本轮规则每次≤5秒：将点集和布局轮拆成短批、批间放锁，五轮汇总不能靠一次长占锁；冷却超预算则放锁后重试。
所有native编译仍先两锁、CPU2–5；不上传bh、不保留二进制、不在本轮改src。

**计时工具还差两处。** 660f163的组模式是wall-time且已做模拟自测，尚非真实team验收；
需把新的busy-frequency/L3邻核hygiene和短批汇总接好，避免短进程首尾空闲样本拉低平均频率。
真正W16占满16物理核后，没有满足“组外且非其SMT兄弟”的housekeeping核；现harness应当拒绝。
先W2/4/8；W15可留一核作诊断但不能叫W16。W16需明确全机协议：主人安排迁移/停止其他负载，
记录采样器占哪个核及其干扰，做有/无监测A/A；不能悄悄把监测放到禁止忙碌的SMT兄弟。

YC值得作为后续外部参照，但先有正确原型；只选少量同CPU集合、同墙钟fresh和内存预算的代表点，
分清其FFT与其他算法、线程创建/持久池成本、实际worker和频率，不把旧CPU12 W1作新基准。

## 7. 给NTT48留下什么

保留不依赖FFT的同步scope、静态range、可选动态块、invoke2和显式rank→L3映射；线程栈／worker frame由各backend报价。
NTT计划应增加actual_workers、prime_batch、每worker布局、并发journal／transpose空间；
现`threads>1`并未真并行，`prime_batch=1`、只一份worker scratch、f.W=1
（`src/plan/ntt48.cpp:34`，`src/plan/ntt48/instance.hpp:158`、`:180`、`:416`）。
Flat可按prime并行，Bailey按row/block及逆向任务；别把PQ16的镜像配对规则放进通用team。
去掉rank=(w&15)>>3就是CCD的假设；固定gate cap4和时间忙等start-skew也应成为离线候选
（`src/plan/ntt48/engine.hpp:365`，`src/plan/ntt48/fuse.hpp:191`）。
NT store发布需要真实sfence；CRT/整数carry复用段函数接口，但其界和归一化证明独立于PQ16。

## 8. 容易漏掉的事

- 71k段的C(k)可能是另一个大FFT／fold，不能只优化主环；并发临时空间和子scope递归是第一等规划对象。
- 复用旧forward/inverse名称不足以保证同图，特别是classic PFA两向的不同leaf；每条路径保存可审查recipe ID。
- MWAITX数据是单等待者、7worker短时空闲功耗；整队wake、真实任务、长闲置及15worker功耗仍需验证。
- 使用原语best-of-four、私有buffer带宽或FMA频率时明确其口径，不拿它们冒充完整FFT预测或低分位保障。
- epoch回绕、销毁时仍有人monitor、子scope重叠、worker栈/guard预算、FP环境、异常退出都要有可检查不变量。
- 页策略不在执行中切换；THP建议和显式hugetlb请求分开，根表共用但各核cache副本仍有成本。
- 固定宽度更快不等于容量上限越大越好；调优输出必须记录实际宽度，省下的核可留给其他作业，避免无效唤醒。
