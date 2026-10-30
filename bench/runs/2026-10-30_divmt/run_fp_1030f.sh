#!/bin/sh
# fp inv, fdiv, fsqrt, rsqrt on teams, v4-1030e against v4-1030f (README): fpbench (harness v4-fpbench-2), k 4096..2^22,
# hot, 2 layouts, 16, 8 and 4 ranks, the versions interleaved. usage: run_fp_1030f.sh E_TIMERS F_TIMERS; bare, 60 s
# between runs.
set -eu
E=${1:?1030e timers} F=${2:?1030f timers}
for w in 16 8 4; do
    for side in e f; do
        if [ $side = e ]; then T=$E V=v4-1030e C=dd4f714a03b53870; else T=$F V=v4-1030f C=6183a22322b984f3; fi
        V4_VER=$V V4_CODE=$C ROWS=v4 OPS=inv,div,sqrt,rsqrt KMIN=4096 KMAX=4194304 MODES=hot \
            /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w$w --name fp-divmt-$V-w$w --tag divmt-1030 -- $T/fpbench.L1 $T/fpbench.L2 time
        sleep 60
    done
done
echo "== all done"
