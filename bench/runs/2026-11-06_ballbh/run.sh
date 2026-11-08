#!/bin/sh
# Real balls on bh (roadmap phase 1 item 5): the methods badd .. broot7 on ballbench's harness v4-ballbench-3 (bench/ndjson/
# ballbench.cpp), ver V4_VER (library V4_CODE), radius exact and rel: rows v4 (ball/ball.hpp, ball/elem.hpp) and the
# competitor arb (FLINT 3.7-dev, timed once). usage: run.sh TIMERS_DIR PART ROWS OP KMIN KMAX (tools/build.py ndjson --only
# ballbench --out TIMERS_DIR with BALLBENCH_COMP_*; the timers are deleted after the runs). PART:
#   v4 v4 OP KMIN KMAX      v4 rows, hot, 4 layouts
#   comp arb OP KMIN KMAX   the arb rows, hot, 1 process
# A process stays under about 6 s: segs.txt; retries by bench/runs/2026-11-05_log_large/retry.py (RUN_SH=this).
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:?ver} V4_CODE=${V4_CODE:?code}
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/ballbench.L$i"; done; echo $s; }
export ROWS=${3:?rows} OPS=${4:?op} KMIN=${5:?kmin} KMAX=${6:?kmax}
case ${2:?part} in
v4)   exec /home/dev/bigint/bh/bin/bh run --no-cool --name ball-$OPS-$ROWS-$KMIN --tag ball -- $(L 4) time ;;
comp) exec /home/dev/bigint/bh/bin/bh run --no-cool --name ball-comp-$OPS-$ROWS-$KMIN --tag ball -- $(L 1) time ;;
*)    exit 2 ;;
esac
