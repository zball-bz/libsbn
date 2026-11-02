#!/bin/sh
# Builds build/scratch/series/pgc_head and pab_head: bench/runs/2026-11-02_loaded/{pgc,pab}.cpp on the library with REV's (default HEAD)
# core/bdiv.cpp, series/cancel.cpp and series/engine.cpp (and their headers) in place of the working tree's: the
# same-session A arm against the working tree (series_tree's layout is the same: gcd_vectors took `reserved`).
# Never kept; delete after. Under both benchmark locks on CPUs 2-5.
set -e
cd /home/dev/bigint/libsbn_v4
REV=${REV:-HEAD}
O=build/scratch/series H=build/scratch/series/head
rm -rf $H && mkdir -p $H/src/core $H/src/series
for f in core/bdiv.cpp core/bdiv.hpp series/cancel.cpp series/cancel.hpp series/engine.cpp series/engine.hpp; do
  git show $REV:src/$f > $H/src/$f
done
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -I$H/src -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
clang++ $F -fno-slp-vectorize -c $H/src/core/bdiv.cpp -o $H/bdiv.o
clang++ $F -c $H/src/series/cancel.cpp -o $H/cancel.o
clang++ $F -c $H/src/series/engine.cpp -o $H/engine.o
for p in pgc pab; do clang++ $F bench/runs/2026-11-02_loaded/$p.cpp $H/bdiv.o $H/cancel.o $H/engine.o build/native/libsbn4.a -pthread -lm -o $O/${p}_head; done
