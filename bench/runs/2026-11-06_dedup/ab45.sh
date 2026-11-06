#!/bin/sh
set -e
D=${D:-/home/dev/bigint/libsbn_v4/build/scratch/dedup}   # (the probes and the old archive: scratch, never kept)
W8=12,13,14,15,8,9,10,11
K="1100 2100 4200 8192 16384"
LP=/home/dev/bigint/libsbn_v4/bench/runs/2026-11-02_1e9/longpin.py
for b in old new old new new old; do
    echo "== $b"
    python3 -B $LP 12-15,8-11 -- env FNS=log,atan,asin,atan2,atanh $D/t_$b 1 12 $K --- env FNS=log,atan,asin,atan2,atanh $D/t_$b 8 $W8 $K 2>&1 | grep -v '^#\|clock pin'
done
