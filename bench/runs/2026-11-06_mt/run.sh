#!/bin/sh
# (README.md 2) the scratch probe (median of 15 / 7 / 3 calls by size) of HEAD's plan files (old) against this tree (new),
# ABBA, pinned through longpin.py (4.55 GHz): W1 on CPU 12, W8 on 12-15 8-11, W16 on those and 0-7. OLD and NEW: the two
# probe binaries (built from build/scratch/mt/mt.cpp; never kept). Output: one line per (width, k), the functions' us.
set -e
OLD=$1 NEW=$2 FNS=${3:-exp,log,sin,atan,asin,atan2,sinh,atanh}
W8=12,13,14,15,8,9,10,11
W16=$W8,0,1,2,3,4,5,6,7
K="1100 2100 4200 8192 16384 32768 65536"
LP=/home/dev/bigint/libsbn_v4/bench/runs/2026-11-02_1e9/longpin.py
for b in old new new old; do
    eval bin=\$$(echo $b | tr a-z A-Z)
    echo "== $b"
    python3 -B $LP 12-15,8-11,0-7 -- env FNS=$FNS $bin 1 12 $K --- env FNS=$FNS $bin 8 $W8 $K --- env FNS=$FNS $bin 16 $W16 $K 2>&1 | grep -v '^#\|clock pin'
done
