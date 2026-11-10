#!/bin/sh
# usage: probe.sh OLD_TREE (under both locks, CPUs 2-5): the identity probe (ident.cpp) and the quote probe (quotes.cpp)
# compiled with each tree's headers, linked with each tree's build/native/libsbn4.a, run; outputs in $D (scratch: the
# binaries are deleted, the outputs compared by cmp.py)
set -eu
ulimit -c 0   # (the old library's gap points crash in children: no core files)
OLD=$1
D=${D:-/home/dev/bigint/libsbn_v4/build/scratch/r1b_probe}
R=/home/dev/bigint/libsbn_v4
H=$R/bench/runs/2026-11-11_expm1_plan
F="-O2 -g -Wall -Wextra -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti"
mkdir -p $D
for side in old new; do
    T=$R; [ $side = old ] && T=$OLD
    clang++ $F -I$T/src -I$T/tests -c $T/tests/support/oracle.cpp -o $D/oracle_$side.o   # (exp_ref.hpp's schoolbook)
    for p in ident quotes; do
        clang++ $F -I$T/src -I$T/tests -c $H/$p.cpp -o $D/${p}_$side.o
        clang++ -fuse-ld=lld $D/${p}_$side.o $D/oracle_$side.o $T/build/native/libsbn4.a -pthread -lm -o $D/${p}_$side
        rm -f $D/${p}_$side.o
    done
    rm -f $D/oracle_$side.o
done
$D/quotes_old > $D/quotes_old.txt
$D/quotes_new > $D/quotes_new.txt
$D/ident_old old > $D/ident_old.txt 2> $D/ident_old.err
$D/ident_new > $D/ident_new.txt 2> $D/ident_new.err
rm -f $D/ident_old $D/ident_new $D/quotes_old $D/quotes_new
sha256sum $OLD/build/native/libsbn4.a $R/build/native/libsbn4.a
