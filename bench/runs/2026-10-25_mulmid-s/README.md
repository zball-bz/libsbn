# 中间积的 S 级：寄存器窗口（2026-10-25）

主人看了 v4-1025d："the mulmid looks subpar everywhere? I think first you have to optimize the basecase assembly (Scalar mulmid basecase should just be as good as regular multiplication; ... With all accumulator limbs in reg it could be even faster)"。这一轮只做 S 级（an ≤ 约 470）；FFT 级（转置 TFT）是下一轮。

bh 优化轮 `mulmid-basecase`（配方 `bench/recipes/mulmid_small.json`：mulbench mid，n = 1–64，中间积 (2n − 1) × n 和同一进程里的 mul n × n）。

## 1. 改了什么

| 试验 | 改动 |
|---|---|
| 1.1–1.4 | 标量寄存器内核（`tools/generate_mulmid_basecase.py` → `src/core/x86_64/mulmid_rows.S`）：2 条保护 limb 加窗口整个放在寄存器里，b 的每一行用 mulx/adcx/adox 加上去；窗口超过 8 limb 时按 8 limb 分块，块间两个溢出寄存器原样带过去。bn = 1 用 mul_1，bn = 2 用整个乘积。已提交 0f7339ca |
| 1.5 | u52 中间积：保护数字 4 → 3（误差证明：s ≥ 96 位，界 na·2⁻⁴⁴），垫零用整向量写，窗口用 vpshrdvq 移出 |
| 1.6–1.8 | S 级不经过计划层：`plan::mulmid_fresh` 开头直接判断（所有表的第一个键 ≥ 256，`mulmid_first_key_min`）；内联的 API 体保持三个分支（体积一大，1–4 limb 每次慢约 0.8 ns） |
| 1.6, 1.9 | u52 中间积窗口 ≤ 3 个向量（n ≤ 16 左右）时用新的寄存器窗口内核 `mulmid_win`（每行一次广播，每个向量一次读、两次 madd52，hi 部分最后移一位）和 `u52_emit_bits`（从寄存器里的数字直接写出窗口，不经过中间缓冲） |
| 1.10 | bn = 2 的整个乘积移进 `core::mulmid_basecase`（不调 memcpy） |
| 1.11 | 默认表 `tuning-2026-10-25p`：`tune mulmid` 在 W16 集合上重测（`tune-mulmid-f.*`），S 级基例到 bn 10（原来 8），S 级到键 472 |
| 1.12 | 提交的状态：v3 的带内核恢复原样（1.5–1.11 里末尾整向量写的变体约省 1 ns、17–64 约 1%，多一份内核代码，去掉） |

## 2. 结果（试验 1.12 ÷ 基线，同一次 ABBA）

| n | 1–4 | 5–8 | 9–16 | 17–32 | 33–64 |
|---|---|---|---|---|---|
| mulmid | 0.659 | 0.457 | 0.736 | 0.865 | 0.926 |

中间积 ÷ mul n × n（同一进程）：n 5–10 是 1.15–1.23（保护对角线的功：n² + 2n − 3 对 n²），n 11–19 是 1.23–1.50，n 20–32 是 1.08–1.18，33 起 1.02–1.10。

- 内核本身（mulbench midk，CPU 3）：标量中间积 ÷ 标量 mul n × n 在 n 9–16 是 1.03–1.07；u52 中间积 ÷ mul_u52 在 n 16 是 1.19，n 64 是 1.07。
- n 11–19 还差：u52 中间积要转换 an + bn 个 limb（mul 是 2n），乘积数多约 1.2 倍（3 条保护对角线和向量取整），固定开销比 mul_u52 多约 6 ns（n = 4：28.7 对 22.7 ns）。

## 3. 量到的事实（以后用）

- v3 的带内核在 n = 16 每次 674 条指令做 115 次 madd52（IPC 7.5，受分发限制）；寄存器窗口内核约 220 条。窗口 ≥ 4 个向量时 v3 的内核反而快 3–5%（madd 已经到顶，新内核的向量取整多算）。
- 刚解码的长边按非对齐地址读，读跨两次写，转发不了：解码 → 内核、编码 → 移位各多 4–5 ns。长边先解码能省 1–2 ns。
- clang 会把清零或拷贝的小循环变成 memset/memcpy 调用（带 vzeroupper）；用空 asm 挡住。

## 4. 记录

- 优化轮导出：`mulmid-basecase.bhs.tar.xz`（代码和每次试验的原始记录）。
- 调优：`tune-mulmid-f.ndjson.gz`（每个候选 5 个样本），`tune-mulmid-f.err.txt`，`tune-mulmid-f.pin.txt`（锁频 4.55 GHz，集合外没有 >5% 的负载），路由全文 `routes-2026-10-25p.txt`。
