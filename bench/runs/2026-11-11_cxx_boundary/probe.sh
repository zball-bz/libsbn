#!/bin/sh
# usage: probe.sh OLD_TREE OLD_ARCHIVE (under both locks, CPUs 2-5): the identity probe (ident.cpp) compiled with each
# tree's headers, linked with each side's archive (old: OLD_ARCHIVE; new: this tree's build/native/libsbn4.a), run;
# outputs in $D (scratch: the binaries are deleted), compared line by line (differing lines printed, then the counts and
# the outputs' sha256).
set -eu
OLD=$1
OLDA=$2
D=${D:-/home/dev/bigint/libsbn_v4/build/scratch/r3_probe}
R=/home/dev/bigint/libsbn_v4
H=$R/bench/runs/2026-11-11_cxx_boundary
F="-O2 -g -Wall -Wextra -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti"
mkdir -p $D
for side in old new; do
    T=$R; A=$R/build/native/libsbn4.a
    [ $side = old ] && T=$OLD && A=$OLDA
    taskset -c 2-5 clang++ $F -I$T/src -c $H/ident.cpp -o $D/ident_$side.o
    taskset -c 2-5 clang++ -fuse-ld=lld $D/ident_$side.o $A -pthread -lm -o $D/ident_$side
    rm -f $D/ident_$side.o
    taskset -c 2-5 $D/ident_$side > $D/ident_$side.txt
    rm -f $D/ident_$side
done
diff $D/ident_old.txt $D/ident_new.txt | head -40 || true
echo "lines: $(wc -l < $D/ident_old.txt) old, $(wc -l < $D/ident_new.txt) new; differing: $(diff $D/ident_old.txt $D/ident_new.txt | grep -c '^<' || true)"
sha256sum $D/ident_old.txt $D/ident_new.txt $OLDA $R/build/native/libsbn4.a
