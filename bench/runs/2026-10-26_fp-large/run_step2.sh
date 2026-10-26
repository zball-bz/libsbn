#!/bin/sh
# fp-large step 2 (docs/design/fp-large.md): inv at any size (api/fp.hpp: the S kernel to the route's crossover, the
# Newton ladder above; ver v4-1026d) on fpbench's harness v4-fpbench-2, and its route measured by the tuner. usage:
# run_step2.sh TIMERS_DIR PART (the timers built as for step 1: FPBENCH_COMP_INCLUDE / FPBENCH_COMP_LINK tools/build.py
# ndjson --out TIMERS_DIR; deleted after the runs). PART:
#   tune   the inv route alone (tune fp BASE OUT ops=inv: the S kernel against the ladder at k 201..513, a second pass for
#          ladders whose seed the new route moves), BASE = bench/rules/tuning-2026-10-26a.bin, OUT = ...-26b.bin
#   small  v4 inv, k 1..512, hot and cold, 24 layouts
#   large  v4 inv, k 513..2^22, hot, 4 layouts
#   w2 w4 w8 w16  v4 inv on a team of that width (bh --cpuset), k 768..2^22, 2 layouts
#   comp2  the competitors' inv, k 2^16 + 1 .. 2^18, hot, 1 process (with step 1's comp to 2^16: under 30 s per library;
#          MPFR and mpf take about 0.1 s a call at 2^18)
set -eu
T=${1:?timers}
R=/home/dev/bigint/libsbn_v4-fp/bench/rules
export V4_VER=v4-1026d V4_CODE=${V4_CODE:?the archive identity} ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
tune)  exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-inv-1026d --tag fp-large -- $T/tune fp $R/tuning-2026-10-26a.bin $R/tuning-2026-10-26b.bin ops=inv ;;
small) export OPS=inv
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-2-small --tag fp-large -- $(L 24) time ;;
large) export OPS=inv KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-2-large --tag fp-large -- $(L 4) time ;;
w2|w4|w8|w16) export OPS=inv KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset $2 --name fp-large-2-$2 --tag fp-large -- $(L 2) time ;;
comp2) export OPS=inv ROWS=mpfr,arf,arb,nfloat,mp_real,mpf KMIN=65537 KMAX=262144 CKMAX=262144 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-2-comp2 --tag fp-large -- $(L 1) time ;;
esac
