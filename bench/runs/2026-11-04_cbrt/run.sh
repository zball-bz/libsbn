#!/bin/sh
# fp cbrt (docs/design/functions.md 7 step 2, docs/proofs/fp-cbrt.md): the method fcbrt on fpbench's harness v4-fpbench-2,
# ver v4-1104h (library 6832d55d093833ca: the S kernel to 512 limbs, Newton levels on fp mul and fp div above).
# usage: run.sh TIMERS_DIR PART (fpbench built with the competitor rows, as bench/runs/2026-10-26_fp-large/run_step1.sh;
# the timers are deleted after the runs). PART:
#   small  v4 fcbrt, k 1..512, hot and cold, 24 layouts
#   large  v4 fcbrt, k 513..65536, hot, 4 layouts
#   comp   MPFR (mpfr_cbrt), arb and mp_real (root_ui 3), k 1..4096, hot, 1 process (under 30 s per library)
set -eu
T=${1:?timers}
export V4_VER=v4-1104h V4_CODE=6832d55d093833ca OPS=cbrt ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
small) exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-cbrt-small --tag fp-cbrt -- $(L 24) time ;;
large) export KMIN=513 KMAX=65536 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-cbrt-large --tag fp-cbrt -- $(L 4) time ;;
comp)  export ROWS=mpfr,arb,mp_real KMAX=4096 CKMAX=4096 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-cbrt-comp --tag fp-cbrt -- $(L 1) time ;;
esac
