# exp / log 的报价（2026-11-06）

C++ 层的 Ball 门（`../2026-11-06_cxx/` 4）把一个球 exp 交给 `run`：空帧上 insufficient，按报价在堆上重来，仍然
insufficient、needed 等于给的字节数。

## 原因

`fp_exp_query`、`fp_log_query`（`src/plan/fexp.cpp`、`flog.cpp`）的 `needs` 在内部的 sqrt / div query insufficient 时立即
返回，`bytes` 没有写；外面报 `own + bytes` = 只有自己的缓冲区。按它给帧，剩给积和路线的仍是 1 字节，同样的报价。契约 02：
needed = 能跑的报价。

## 修

`needs` 里一个部分 insufficient 时记下它的报价（最小计划的），其余部分照问，最后报 insufficient；exp 的几何（expm1 的
dioph / 基 / burst 并列）每个都问完。

## 检查

- `build/scratch` 里的探针（不保留）：24 个 fp 函数（inv sqrt rsqrt cbrt div root pow atan2、exp expm1 log log1p、六个三角、
  六个双曲），k 520..40000 六个大小，空帧报价，再在正好报价的帧上跑。修前 exp、expm1、log、log1p 在内联范围以上全部失败
  （24 / 144），其余 20 个函数没问题；修后 0 / 144，14 个大小到 100000 时 0 / 336。
- 门：`fp_exp_large_gate`、`fp_log_large_gate` 的一次调用检查加"半个报价、零字节的报价在正好那么大的帧上能跑"；三个门加
  query 级的扫描（`exp_checks.hpp` 的 `short_quotes`：1 字节的报价 q，在 q 上的计划不超过 q；exp/log 每个 k 到 4600，以上按
  k/64 到 kmax；`fp_exp_basis_gate` 带基，3000..5200）。
- `mutate.py`：5 个变异全部被抓住（"第一个不够的几何就停"只在带基的 expm1 k 3469 上出现，所以基的门里也扫）。

## 没改的

`exp_top` 的 2^−40 余量在 |x| ≳ 2^42 时多算 limb（t ≈ 7e17 时约 1.5 万个）：证明 §16.2 和 §17 已记，运行按实际的 W 算，只是
报价和 z 按 k 给。§1 第 13 行"至多比真值大一"只在小 |x| 时成立。
