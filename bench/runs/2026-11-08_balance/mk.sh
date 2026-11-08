#!/bin/sh
# mk.sh NAME "DEFINES" : the fp exp TUs rebuilt with DEFINES into a copy of libsbn4.a, c.cpp linked as NAME
set -e
cd /home/dev/bigint/libsbn_v4
D=build/scratch/bal; N=$1; shift; DEF="$*"
F="-O2 -g -Wall -Wextra -Werror -Isrc -ffunction-sections -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti"
mkdir -p $D/$N
cp build/native/libsbn4.a $D/$N/lib.a
for t in fexp_parts fexp; do
  clang++ $F $DEF -c src/plan/$t.cpp -o $D/$N/$t.cpp.o &
done
wait
llvm-ar r $D/$N/lib.a $D/$N/fexp_parts.cpp.o $D/$N/fexp.cpp.o
clang++ $F $DEF -fuse-ld=lld ${SRC:-bench/runs/2026-11-08_teamtree/c.cpp} $D/$N/lib.a -lpthread -o $D/$N.bin
rm -rf $D/$N
