# SIQS 架构设计（面向 GNFS 复用与 GPU 扩展）

状态：2026-12-01 起草，分支 `siqs`。

## 1. 设计目标与工程约束

1. **零堆分配、零 TLS（契约 01）**：全部工作区（因子基、多项式状态、筛桶、关系池、过滤超图、稀疏 $\mathbb{F}_2$ 矩阵）均从调用方显式提供的 `frame` / `region` 切出；不引入 STL 分配容器。
2. **一次实现，SIQS 与 GNFS 共用 70%+ 后端**：关系表示、批量余因子分解、超图过滤（`purge + merge`）与 $\mathbb{F}_2$ 稀疏线性代数（Block Lanczos + Block Wiedemann）全部算法无关。
3. **CPU 与 GPU 双线对齐**：
   - CPU 对标 **YAFU**（AVX-512BW/IFMA + `VBITS=256`，基线数据见 `bench/runs/2026-12-01_siqs_baseline/`）；
   - GPU 对标 **`CUDA-MPQS`**（*arXiv:2610.07126*），热路径数据布局严格 `uint32_t` 化、32-bit 打包筛桶，直接映射 RTX 4090 64 KB SMEM + 72 MB L2 架构。

---

## 2. 模块分层与目录布局

全部代码位于 `src/factor/`（`check_layout.py` 层级 6，可调用 `region/`、`poly/`、`plan/`、`nt/`、`core/`、`team/`、`common/`），ISA 专用内核隔离在 `src/factor/avx512/`（未来 CUDA 可选后端隔离在独立构建目标中，不影响 CPU 静态库零依赖）：

```text
src/factor/
  # 公共索引微积分后端（SIQS 1LP/2LP/3LP 与未来 GNFS 共用）
  relations.hpp        # 紧凑规范关系池（多边形/多项式表 + ideal_id 列表 + 0..3 LP）
  filter.hpp / .cpp    # Dedup + 迭代 Singleton 删除 + Clique 裁剪 + Cavallar Markowitz k-way Merge
  gf2.hpp / .cpp       # 混合稠密/稀疏 GF(2) 矩阵 + Montgomery Block Lanczos (Phase 1: 64b; Phase 2: AVX-512)
                       # Phase 3 增加 Block Wiedemann (Krylov + VPCLMULQDQ Lingen + Mksol)
  cofact.hpp / .cpp    # Phase 2: 早退批余因子（8/16-lane IFMA Rho/micro-ECM + Bernstein Batch Smoothness）

  # SIQS 前端与开方后端
  siqs.hpp             # 公开内部接口: siqs_params, siqs_result, siqs_bytes, siqs_run
  siqs_internal.hpp    # 因子基 SoA、Gray-code 多项式状态、32-bit 打包筛桶结构
  siqs_poly.cpp        # Knuth-Schroeppel 乘子、因子基生成、A 选取与 Gray-code B 自初始化（含 Q2 变体）
  siqs_sieve.cpp       # 32 KB L1 块筛 + 32-bit 打包 Bucket 大素数筛 + 阈值扫描 + Resieve + 1LP/2LP 试除
  siqs_sqrt.cpp        # 平衡乘积树 mod N 平方根提取与 gcd 验因子
  siqs.cpp             # siqs_bytes / siqs_run + sbn4::team 并行 A-多项式调度
  avx512/              # Phase 2: AVX-512BW 32 KB 筛、AVX-512 Gray-code 批量根更新、向量 Resieve、512b Lanczos
```

---

## 3. 关键算法细节

### 3.1 SIQS 多项式与 $Q_2(x)$ 2-bit 增益
- 设 $kN$ 为乘子化后的待分解数（Knuth-Schroeppel 在无平方因子奇数中优选 $kN \equiv 1 \pmod 8$）。
- **标准形式**：$a = \prod_{j=0}^{s-1} q_j$，$b^2 \equiv kN \pmod a$，$c = (b^2 - kN)/a$，$Q(x) = a x^2 + 2 b x + c$，满足 $(ax + b)^2 \equiv a \cdot Q(x) \pmod{kN}$。
- **$Q_2(x)$ 形式（$kN \equiv 1 \pmod 8$）**：取奇数 $b$ 使 $b^2 \equiv kN \pmod{4a}$（因 $b^2 \equiv 1 \equiv kN \pmod 8$ 自动成立），$c = (b^2 - kN)/(4a)$ 为偶数，$Q_2(x) = a x^2 + b x + c$ 恒为偶数，满足 $(2ax + b)^2 \equiv 4 a Q_2(x) \pmod{kN}$。相比标准形式 $|Q_2(x)/2|$ 缩小 $4\times$（白赚 2 bit 光滑度）。
- **Gray-code $O(1)$ 根步进**：对于 $v = \mathrm{ctz}(2i)$、$\mathrm{sign} = (-1)^{\lceil i/2^v \rceil}$，$b_i = b_{i-1} + 2 \cdot \mathrm{sign} \cdot B_v$，所有 $p \nmid a$ 的筛根仅做一次无分支模加/减 $\Delta r_p = \mp \alpha_p (2 B_v) \bmod p$（标准 $\alpha_p = a^{-1} \bmod p$；$Q_2$ $\alpha_p = (2a)^{-1} \bmod p$）。

### 3.2 32-bit 打包大素数筛桶（CPU/GPU 同构）
- 筛区间 $x \in [-M, +M)$ 平移为 $u = x + M \in [0, 2M)$，切分为 $S = 32768$ B（L1 驻留）块。
- 大素数（$p \ge S$）按每片最多 $65536$ 个素数切片；每条筛桶记录严格压缩为 **`uint32_t`（4 字节）**：
  - `bits [0..14]`：块内偏移 `offset` $\in [0, 32768)$（15 bit）
  - `bit 15`：`logp` 相对该片基值的 1-bit 增量
  - `bits [16..31]`：片内素数索引 `fb_idx_in_slice`（16 bit）
- **零除法大素数 Resieve**：仅当某 32 KB 块有 survivor 时，利用 4 KB 块内位图顺序重扫该块筛桶，直接记录命中的大素数因子，零除法且 100% 顺序访存。

### 3.3 统一超图过滤（`Purge + Cavallar Markowitz Merge`）
- 关系池将所有因子（$-1$、FB 素数、1LP/2LP/3LP 大素数，以及未来 GNFS 的有理/代数理想）统一表示为 `ideal_id`。
- **第 1 步（Pass-1 排序去重与单频 LP 瞬杀）**：按 `(lp_val, rel_idx)` 排序，丢弃仅出现 1 次的 LP 及其关系（单次排序淘汰 70–85% 原始部分关系）。
- **第 2 步（迭代 Singleton 删除）**：维护全列度数队列，删除所有度 1 列及对应关系，直至最小列度 $\ge 2$。
- **第 3 步（过量 Clique 裁剪）**：当 `excess = alive_rels - alive_cols` 远超目标（如 `target_excess = 96`）时，优先裁剪最重的关系并二次清理 singleton。
- **第 4 步（Cavallar Markowitz $k$-way Merge）**：按列度 $k = 2, 3, \dots, c_{\max}$ 依次挑选最轻主元行消去列，将合并步骤追加到线性 `merge_history` DAG（重构依赖向量时一次逆序线性扫回，无二次膨胀）。自然合并 1LP/2LP/3LP 环并压缩 FB 尾部稀疏列，将矩阵规模缩小 $2\times\text{--}3\times$。

### 3.4 双引擎 $\mathbb{F}_2$ 线性代数
- **Phase 1–2（CPU 主力）**：Montgomery (1995) Block Lanczos（$w = 64$ 起步，Phase 2 升级缓存分块 + `sbn4::team` 多核 + 顶部稠密条带）。
- **Phase 3–4（大矩阵 / GPU / GNFS）**：Coppersmith Block Wiedemann（单向 CSR $M$、`VPCLMULQDQ` `lingen`、无通信多序列 `krylov`/`mksol`）。

---

## 4. 阶段里程碑

| 阶段 | 核心内容 | 验收标准 |
|---|---|---|
| **Phase 0** | YAFU AVX-512 基线采集（50d–100d + RSA-100）+ 设计文档 | `bench/runs/2026-12-01_siqs_baseline/yafu_baseline.json` 落盘 |
| **Phase 1** | CPU 端到端零堆 MVP（1LP+2LP + 统一 Purge/Merge + 64b BL + Sqrt） | `siqs_gate` 零堆全绿（`native/checked/asan`），50d–70d 稳定分解 |
| **Phase 2** | AVX-512 筛/批量 Gray-code 根更新/Resieve + 3LP 批余因子 + 多核 BL | Zen 5 16 核上 70d–100d 全面对标并冲击反超 YAFU |
| **Phase 3** | Block Wiedemann（`VPCLMULQDQ` `lingen`）+ `region` mmap/检查点 | BL/BW 核向量交叉验证一致，105d+ 不爆内存 |
| **Phase 4** | RTX 4090 CUDA 后端（64 KB SMEM + 72 MB L2 Bucket + GPU BW） | 7950X + 4090 单卡 RSA-100 ≤ 35–40 s，对标 `CUDA-MPQS` |
