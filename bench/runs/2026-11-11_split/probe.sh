#!/bin/sh
# usage: probe.sh OLD_TREE (under both locks, CPUs 2-5): the fp split's identity probes (README.md here, section 5), old =
# OLD_TREE's build/native/libsbn4.a with its headers, new = this tree's: R1b's quote probe (every fp plan family's
# query at k 1 .. 1200 and on to 20000, widths 1 .. 16; bench/runs/2026-11-11_expm1_plan/quotes.cpp) and value probe (the
# api and the plans of every fp function to k 512; .../ident.cpp, both sides run as the new side: f59f8a2a has R1b's gap
# fix), and fp_ident.cpp here (mul, sqr, inv, rsqrt, div, sqrt, cbrt from k 201 to 16384, one call and query + execute).
# Outputs in $D (scratch); the binaries are deleted; each pair compared with cmp, then R1b's cmp.py for the counts.
set -eu
ulimit -c 0
OLD=$1
D=${D:-/home/dev/bigint/libsbn_v4/build/scratch/r5_probe}
R=/home/dev/bigint/libsbn_v4
H1=$R/bench/runs/2026-11-11_expm1_plan
H=$R/bench/runs/2026-11-11_split
F="-O2 -g -Wall -Wextra -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti"
mkdir -p $D
for side in old new; do
    T=$R; [ $side = old ] && T=$OLD
    clang++ $F -I$T/src -I$T/tests -c $T/tests/support/oracle.cpp -o $D/oracle_$side.o   # (exp_ref.hpp's schoolbook)
    for p in $H1/ident.cpp $H1/quotes.cpp $H/fp_ident.cpp; do
        b=$(basename $p .cpp)
        clang++ $F -I$T/src -I$T/tests -c $p -o $D/${b}_$side.o
        clang++ -fuse-ld=lld $D/${b}_$side.o $D/oracle_$side.o $T/build/native/libsbn4.a -pthread -lm -o $D/${b}_$side
        rm -f $D/${b}_$side.o
    done
    rm -f $D/oracle_$side.o
done
for side in old new; do
    $D/quotes_$side > $D/quotes_$side.txt
    $D/ident_$side > $D/ident_$side.txt 2> $D/ident_$side.err
    $D/fp_ident_$side > $D/fp_ident_$side.txt
    rm -f $D/quotes_$side $D/ident_$side $D/fp_ident_$side
done
for p in quotes ident fp_ident; do
    if cmp -s $D/${p}_old.txt $D/${p}_new.txt; then echo "$p: identical, $(wc -l < $D/${p}_new.txt) lines"; else echo "$p: DIFFERENT"; fi
done
sha256sum $D/quotes_new.txt $D/ident_new.txt $D/fp_ident_new.txt $OLD/build/native/libsbn4.a $R/build/native/libsbn4.a
