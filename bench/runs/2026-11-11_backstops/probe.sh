#!/bin/sh
# usage: probe.sh OLD_TREE OLD_ARCHIVE (under both locks): the identity probe (ident.cpp) and the quote probe (quotes.cpp)
# compiled with each tree's headers, linked with each side's archive (old: OLD_ARCHIVE; new: this tree's
# build/native/libsbn4.a), run; outputs in $D (scratch: the binaries are deleted, the outputs compared by cmp.py). The
# identity probe runs its teams on $CPUS (rank order; the caller pinned to the first): bh's w16 order, a team probe.
set -eu
OLD=$1
OLDA=$2
D=${D:-/home/dev/bigint/libsbn_v4/build/scratch/r2_probe}
CPUS=${CPUS:-12,13,14,15,8,9,10,11,0,1,2,3,4,5,6,7}
R=/home/dev/bigint/libsbn_v4
H=$R/bench/runs/2026-11-11_backstops
F="-O2 -g -Wall -Wextra -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti"
mkdir -p $D
for side in old new; do
    T=$R; A=$R/build/native/libsbn4.a
    [ $side = old ] && T=$OLD && A=$OLDA
    for p in ident quotes; do
        taskset -c 2-5 clang++ $F -I$T/src -I$T/tests -c $H/$p.cpp -o $D/${p}_$side.o
        taskset -c 2-5 clang++ -fuse-ld=lld $D/${p}_$side.o $A -pthread -lm -o $D/${p}_$side
        rm -f $D/${p}_$side.o
    done
done
taskset -c 2-5 $D/quotes_old > $D/quotes_old.txt
taskset -c 2-5 $D/quotes_new > $D/quotes_new.txt
IDENT_CPUS=$CPUS taskset -c $CPUS $D/ident_old > $D/ident_old.txt
IDENT_CPUS=$CPUS taskset -c $CPUS $D/ident_new > $D/ident_new.txt
rm -f $D/ident_old $D/ident_new $D/quotes_old $D/quotes_new
sha256sum $OLDA $R/build/native/libsbn4.a
