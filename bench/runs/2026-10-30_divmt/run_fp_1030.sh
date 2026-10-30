#!/bin/sh
# fp inv, fdiv, fsqrt on teams, old (v4-1030d) against new (v4-1030e): fpbench (harness v4-fpbench-2, the timers of
# tools/build.py ndjson for each archive), k 4096..2^22, hot, 2 layouts, 16 then 8 ranks, interleaved. usage:
# run_fp_1030.sh BASE_TIMERS NEW_TIMERS; bare (bh run takes the locks and pins itself), 30 s between runs.
set -eu
B=${1:?old timers} N=${2:?new timers}
for w in 16 8; do
    for side in d e; do
        if [ $side = d ]; then T=$B V=v4-1030d C=bdf43b4cb6db7084; else T=$N V=v4-1030e C=dd4f714a03b53870; fi
        V4_VER=$V V4_CODE=$C ROWS=v4 OPS=inv,div,sqrt KMIN=4096 KMAX=4194304 MODES=hot \
            /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w$w --name fp-divmt-$V-w$w --tag divmt-1030 -- $T/fpbench.L1 $T/fpbench.L2 time
        sleep 30
    done
done
echo "== all done"
