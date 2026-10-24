# 乘法 / 平方接口定稿与参考测量（2026-10-24）

主人："Ok, please finalize the multiplication/squaring with dispatch API, and do a reference benchmark pass, as the
baseline of later operations. (Threading should contain w=1,2,4,8,16 for supported range) … Focus on max efficiency
and lowest overhead … Annotate algorithm used for every ranges properly in bh."

接口与取舍：`docs/design/product-api.md`。

## 1. 调用开销（探针 `probe/`，W1，CPU 3，锁内，用完删除二进制）

- `callcost.cpp`：
  - 0 号：1–16 limb 时 `plan::mul` / `sbn4::mul`，对比直接调用内核；
  - 1 号：单独计 `mul_query` 的时间；
  - 2 号：fresh 调用，对比持有计划的 `mul_execute`。
  
  `perf record` 剖析查询（300 limb）：`pq16_supported` 加 `variable_supported` 35%，`table_bytes` 25%，其余是路由和报价。
- `fresh_ab.cpp`：旧臂是 `plan::mul`（main 的代码，archive dfb1fe40），新臂是 `sbn4::mul` / `sqr`。交替进程 6 轮（`fresh_ab.txt`），16384 limb 加跑 16 轮（`fresh_16k.txt`）。
- `quote.cpp`：用每个计划自己的报价作为限额再查询一次。修正前，NTT48 的线性计划都被拒（needed 多报约 2 MiB）；修正后全部得到同一个计划。

结果见设计文档 §4、§5：
- fresh 比 execute 多出的时间：300 limb 72 → 17 ns，600 limb 77 → 16 ns；
- A/B：mul 226–600 limb 0.97–0.99，sqr 286–300 limb 0.96，其余 0.99–1.01；
- 16384 limb 的双峰两边都有，按进程出现。
