# 短操作数的 fp：同进程探针（2026-10-27）

设计：`docs/design/unbalanced.md` 第 6 步；证明：`docs/proofs/fp-large.md` §8。三个探针（同进程，最好的 7 次，CPU 3），
在 libsbn_v4-unbal 里编译（锁和 CPU 2-5，见 AGENTS.md），用完删掉二进制：

    flock /home/dev/bigint/libsbn_v3-u52/build/benchmark.lock flock /home/dev/bigint/libsbn_v3/build/benchmark.lock \
        taskset -c 2-5 sh -c 'clang++ -O2 -std=c++20 -march=x86-64-v4 -mtune=znver5 -Isrc PROBE.cpp build/native/libsbn4.a \
        -lpthread -o OUT && taskset -c 3 OUT'

- `probe_divshort.cpp`：`core::div_short` 每个商 limb 的 ns，被除数的 limb（一条链）和零尾（多条链），一和两个 limb 的除数。
  结果：零尾 0.735（一个 limb，8 条链）、1.31（两个 limb，4 条链）；被除数部分 2.6、3.2 ns/limb。
- `probe_fpshort.cpp`：S 级内核 ÷ 短路径，k 2..384：inv 一个 limb 0.51–0.68（3..64）到 0.12（384），两个 limb 0.74–1.00 到
  0.21；div（a 有 k 个 limb、b 一个 limb）0.42–0.60；a、b 都一个 limb 0.10–0.55；k = 2 时 S 级内核快（1.44–1.96）。sqrt 的
  rsqrt + 乘法在 S 级范围里输（k ≥ 96 时 1.02–1.51）。（k = 512 一行会崩：rsqrt 的 S 级内核只到 512，探针的错。）
- `probe_sqrtshort.cpp`：sqrt（路由）÷ x · rsqrt(x)（rsqrt 在 k + 2 个 limb），k 520..2²⁰：520..544 是 0.96–1.06，576 起
  0.70–0.85。
