#!/bin/sh
set -eu
D=${D:-/home/dev/bigint/libsbn_v4/build/scratch/dedup}   # (the probes and the old archive: scratch, never kept)
cd /home/dev/bigint/libsbn_v4
F="-O2 -g -Wall -Wextra -Isrc -Itests -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti"
clang++ $F -c $D/tprobe.cpp -o $D/tprobe.o
clang++ -fuse-ld=lld $D/tprobe.o $D/old_175d9c6a.a -pthread -lm -o $D/t_old
clang++ -fuse-ld=lld $D/tprobe.o build/native/libsbn4.a -pthread -lm -o $D/t_new
