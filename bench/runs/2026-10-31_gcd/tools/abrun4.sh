#!/bin/sh
# scratch: M (base) / R (candidate) gcd probes alternated M R R M per group; W8 on 12-15,8-11 (team only), W1 on CPU 3
cd /home/dev/bigint/libsbn_v4
out=build/scratch/ab_$1.txt
: > $out
one() {   # arm mode sizes...
    arm=$1; mode=$2; shift 2
    if [ $mode = w8 ]; then
        NOW1=1 python3 -B bench/ab/ab.py pinned --cpus 12-15,8-11 --driver-cpus-env -- build/scratch/probe$arm gcd "$@" 2>&1 | awk -v a=$arm -v m=$mode '/^gcd/{print m, a, $2, $7}' >> $out
    else
        python3 -B bench/ab/ab.py pinned --cpu 3 -- build/scratch/probe$arm gcd "$@" 2>&1 | awk -v a=$arm -v m=$mode '/^gcd/{print m, a, $2, $4}' >> $out
    fi
}
group() { for arm in M R R M; do one $arm "$@"; done; }
for rep in 1 2; do
group w8 262144
group w8 524288
group w8 1048576
export ROUNDS=2; group w8 2097152; unset ROUNDS
export ROUNDS=1; group w8 4194304; unset ROUNDS
done
group w1 1048576
echo done >> $out
