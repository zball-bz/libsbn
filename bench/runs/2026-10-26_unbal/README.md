# 不平衡积的路由：调优和二维对比（2026-10-26）

设计：`docs/design/unbalanced.md`（§13 第 5 步是结果）。这里是调优和计时的脚本、spec 和收据。

## 调优

- `run_unbal.sh TIMERS tune`：`tune unbal 26m → 26n`，bh 的 W8 组（串行的行在 CPU 12，宽度 2、4、8 在 12-15、8-11），
  rounds 5，sample 100 µs。run 55814f83（约 7 分钟）。之前一次 12912075 在 u52 块溢出 worker 栈时 SIGSEGV，已标 invalid。
- `run_unbal.sh TIMERS tune16`：`tune unbal 26n → 26o width=16`，bh 的 W16 组，只量宽度 16 的表，其余照 26n。run 6ab671f9
  （65 s）。26n 原来是 4 个槽的 v12；加宽度 16 的类时在末尾补了一个空槽（文件里其余字节不变，校验和重算）。
- 计时程序（`tools/build.py ndjson --out TIMERS`）用完就删了。

## 二维对比（bh mul_2d，paired）

驱动 `build/native/bench/perf_mul_v4`（`tools/build.py bench`），同一个进程里两个实现：`v4.mul`（默认表）和
`v4.service.alt`（`SBN4_ALT_TUNING=bench/rules/tuning-2026-10-26m.bin`，没有不平衡路由）。运行：

    SBN4_ALT_TUNING=/home/dev/bigint/libsbn_v4-unbal/bench/rules/tuning-2026-10-26m.bin \
        /home/dev/bigint/bh/bin/bh perfrun SPEC.json --ledger budget_ledger.json

| spec | ver（代码） | 模式 | run |
|---|---|---|---|
| mul2d-w1.json（`mkspec_2d.py`） | v4-1026q（3fe1e8f16e5a161f，表 26n） | fresh | fe820899 |
| mul2d-w8.json | v4-1026q | fresh-w8 | b2452fb1 |
| mul2d-w16.json | v4-1026q | fresh-w16 | d235836d（输 1.06–1.53，于是有了宽度 16 的类） |
| mul2d-w16r.json | v4-1026r（66d9410aba36f6c8，表 26o） | fresh-w16 | d85a5660 |
| mul2d-w16r-bn8192.json（bn 8192，比值 24–128） | v4-1026r | fresh-w16 | 87d4d976（19b8bc15 开始时有别的进程占着计时 CPU，invalid） |

页面：
[W1](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul_2d%3Alibsbn%3Av4-1026q%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul_2d%3Alibsbn%3Av4-1026q-t26m%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh%22%5D%2C%22rel%22%3Atrue%7D)，
[W8](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul_2d%3Alibsbn%3Av4-1026q%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul_2d%3Alibsbn%3Av4-1026q-t26m%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh-w8%22%5D%2C%22rel%22%3Atrue%7D)，
[W16](http://dev-nucboxevox2:8711/#v=%7B%22c%22%3A%5B%7B%22k%22%3A%22mul_2d%3Alibsbn%3Av4-1026r%22%2C%22vs%22%3A1%7D%2C%7B%22k%22%3A%22mul_2d%3Alibsbn%3Av4-1026r-t26m%22%7D%5D%2C%22data%22%3A%22latest%22%2C%22modes%22%3A%5B%22fresh-w16%22%5D%2C%22rel%22%3Atrue%7D)。
原始的重复在 `~/.local/share/bh/archive/<run>.ndjson[.xz]`。
