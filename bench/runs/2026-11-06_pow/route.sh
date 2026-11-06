#!/bin/sh
# The root routes' switch (docs/proofs/fp-pow.md section 6): route_probe built against the current archive (scratch, not
# kept), timed pinned on CPU 3. usage: route.sh (under nothing: it takes the locks to build; longpin takes them to time)
set -eu
cd /home/dev/bigint/libsbn_v4
D=build/scratch/route
mkdir -p $D
F="-O2 -g -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti"
flock /home/dev/bigint/libsbn_v3-u52/build/benchmark.lock flock /home/dev/bigint/libsbn_v3/build/benchmark.lock taskset -c 2-5 \
    sh -c "clang++ $F bench/runs/2026-11-06_pow/route_probe.cpp build/native/libsbn4.a -fuse-ld=lld -pthread -lm -o $D/route_probe"
python3 -B bench/runs/2026-11-02_1e9/longpin.py 3 -- $D/route_probe 4,5,6,7,8,10,12,16,24,32,48,64,100,128,257,512,1000,4096,65536 \
    1,2,3,4,5,6,8,10,12,16,20,24,32,48,64,96,128,180
rm -f $D/route_probe
