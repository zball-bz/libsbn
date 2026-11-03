#!/bin/sh
# NAME_new (the working tree's archive) and NAME_old (d87149cb's plan/fp.cpp and plan/mulmid.cpp linked before it)
set -e
mkdir -p /home/dev/bigint/libsbn_v4/build/scratch/div
cd /home/dev/bigint/libsbn_v4
O=build/scratch/div R=bench/runs/2026-11-03_div
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -falign-functions=64"
for f in fp mulmid; do git show d87149cb:src/plan/$f.cpp > $O/${f}_head.cpp; clang++ $F -c $O/${f}_head.cpp -o $O/${f}_head.o; done
for p in "$@"; do
  clang++ $F $R/$p.cpp build/native/libsbn4.a -pthread -lm -o $O/${p}_new
  clang++ $F $R/$p.cpp $O/fp_head.o $O/mulmid_head.o build/native/libsbn4.a -pthread -lm -o $O/${p}_old
done
