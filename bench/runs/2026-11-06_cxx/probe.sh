#!/bin/sh
# The C++ layer's pilot (probe.cpp): built against the current archive and the distribution's GMP (scratch, not kept),
# timed pinned on CPU 3 by longpin.py.
set -eu
cd /home/dev/bigint/libsbn_v4
D=build/scratch/cxx
mkdir -p $D
F="-O2 -g -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20"
flock /home/dev/bigint/libsbn_v3-u52/build/benchmark.lock flock /home/dev/bigint/libsbn_v3/build/benchmark.lock taskset -c 2-5 \
    sh -c "clang++ $F bench/runs/2026-11-06_cxx/probe.cpp build/native/libsbn4.a -lgmpxx -lgmp -fuse-ld=lld -pthread -lm -o $D/probe"
python3 -B bench/runs/2026-11-02_1e9/longpin.py 3 -- $D/probe
rm -f $D/probe
