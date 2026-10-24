# Codex 实现记录：M0 与 P1b（2026-10-22）

工作树 `libsbn_v4-codex`，分支 `mt-codex`，从定稿计划所在的 `mt` 建立；原 `pq16-codex` 保留。

- 已将计时工具 `660f163` 迁入，迁入提交为 `79db962`；M0 的新增条件、回执和实机验收单独放在 `M0/`。
- P1b 先写 [SEGCARRY-PROOF.md](SEGCARRY-PROOF.md)，再实现独立的 `src/core/pq16/segcarry.hpp` 和两个门禁。
  接口不分配内存，完整逻辑段摘要与实际输出／tail 的写回映射分开；未接入 `pq16.cpp`。
- 编译仅用 `tools/build.py`（其内部按顺序取两把全局锁，CPU 2–5）；所有计时经 `ab.py` 且每批不超过 5 秒。
- 本阶段不上传 bh，不改变其他工作树、AGENTS.md 或团队运行时。生成的二进制在验证后清理，记录保留源码、命令和身份。

## P1b 接入方法与空间

每个原front按完整pack边界切段（32 complex点，B个limbs）；所有段以零chain执行原pack。
builder观察完整逻辑limbs，包括原输出掩码未存储的部分；`finish(hi_lane7+cin)`产生不可变摘要。
段内出现第一个高位非FF字后，块追加只累计长度，避免常见数据上的额外完整读遍。

owner用`prefix`算每段的真实入口carry；linear signed仅front0的initial取原m，其他front及cyclic取0。
`repair`通过`(段内index,新word)`回调写本段拥有的实际out/tail，随后join并执行原front closure。
`compose(after,before)`的顺序是after(before(c))；transfer族没有identity，不能伪造一个全零单位元。
129位中间和用两次至多65位加法处理；修正最坏可覆盖整段，始终不会写邻段。

本目标ABI下`segment=80 B`、`transfer=32 B`、`builder=40 B`、segment对齐16 B。
P个段的摘要和保存的入口carry合计`96P B`，另计起始对齐；若每front每worker一段，P≤7T，T8为5376 B、T16为10752 B。
builder是每个执行者可复用的临时状态；原7 KiB stage、chain、单份tail仍按所属栈/frame分别报价。
若为避免cache line共享增加worker块对齐，必须按实际布局重算。header不引入额外系数数组或全逻辑输出数组。

门禁里的完整逻辑数组只是测试witness；生产接入可以在原pack/store处收集摘要。
原signed tail仅`[size,tail_end)`属于有效witness，`[tail_base,size)`的未读shadow不当作第二份输出。
门禁保留末段prev_hi，以准确trailing推回cin并和整front串行chain比较；正式接入也必须保持该桥接条件，不能截断65位carry。

## P1b 验证

- `segcarry_gate`：729346项检查，覆盖m=2／长段、H边界、饱和阈值、复合方向及结合性、prefix、129位溢出、clipped写回和canary。
- `pq16_segcarry`：843096项检查；148个线性和148个cyclic准入vx形状，748个真实乘积（含64个平方、22个wrapped输入）、2316次分段emit。
  比较原`vx_emit`、整front原pack链及三种切分，独立任务逆序执行；完整逻辑值、准确trailing、最终整数和有效tail逐字节相同。
- 另24个明确标记的codec-only用例覆盖unsigned B16/B20、通用B16多位回退、长FF和截断；不把B20 unsigned或B16 unsigned称作新的正式vx准入。
- clipped callback实际写payload 427105次、有效tail 156902次、丢弃无存储逻辑修正160次；修正后不再用全数组scatter覆盖结果。
- native全13门禁通过，含原196个线性形状、194个fold范围的既有包络回归；未改变浮点图、根或数值准入，没有启动包络重扫。
- 新增两门禁的native、checked、ASan均在5秒预算内。ASan包含LeakSanitizer；沙箱的ptrace使首次LSan启动失败，以同命令在沙箱外、仍持双锁和CPU2–5执行后通过，未关闭检测。

复现命令（`build.py`自己拿两把锁，不再套flock）：

```sh
taskset -c 2-5 python3 -B tools/build.py check
taskset -c 2-5 python3 -B tools/build.py check --variant checked --only segcarry_gate --only pq16_segcarry
taskset -c 2-5 python3 -B tools/build.py check --variant asan --only segcarry_gate --only pq16_segcarry
```

最终日志为`segcarry-native-full.log`、`segcarry-checked.log`、`segcarry-asan.log`；构建身份另存`SEGCARRY-BUILD.json`。
初轮`segcarry-native.log`中的4个失败来自两个不准入的full-period附加用例，已修正选择范围，未放宽准入。
本项交付整数原语和串行oracle门禁；实际并行输出的性能验收待Claude接入P1a后进行。
