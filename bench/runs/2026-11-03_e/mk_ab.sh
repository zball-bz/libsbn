#!/bin/sh
# NAME_new (the working tree's archive) and NAME_old (1e3df641's engine.cpp, constant.cpp and plan.cpp, the state
# before this round, linked before the same archive) into build/scratch/e: mk_ab.sh NAME...
set -e
cd /home/dev/bigint/libsbn_v4
R=bench/runs/2026-11-03_e O=build/scratch/e
mkdir -p $O
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
for f in engine constant plan; do
  git show 1e3df641:src/series/$f.cpp > $O/${f}_head.cpp
  clang++ $F -c $O/${f}_head.cpp -o $O/${f}_head.o
done
for p in "$@"; do
  clang++ $F $R/$p.cpp build/native/libsbn4.a -pthread -lm -o $O/${p}_new
  clang++ $F $R/$p.cpp $O/engine_head.o $O/constant_head.o $O/plan_head.o build/native/libsbn4.a -pthread -lm -o $O/${p}_old
done
