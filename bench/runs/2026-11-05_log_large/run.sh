#!/bin/sh
# fp log / log1p above 511 limbs on bh (docs/design/functions.md 7 step 4, docs/proofs/fp-log.md 10-16): the methods
# flog, flog1p on fpbench's harness v4-fpbench-2, ver V4_VER (library V4_CODE: the planned dioph method to 4101, burst
# above, a basis's rows v4b7 / v4b13 above 4101; the S kernel to 511 unchanged: its points stand from v4-1105f) and the
# competitors above 511 (FLINT 3.7 mp_real (log only) and arb, MPFR: timed once). usage: run.sh TIMERS_DIR PART ARGS
# (tools/build.py ndjson --out TIMERS_DIR with FPBENCH_COMP_*; the timers are deleted after the runs). PART:
#   v4 ROWS OP KMIN KMAX      v4 rows (v4, v4b7, v4b13) on OP (log, log1p), k on the grid, hot, 4 layouts
#   comp LIB OP KMIN KMAX     one competitor (mp_real, arb, mpfr), hot, 1 process
# A process stays under about 8 s (bh's 100 involuntary context switches): the ranges in README.md 3.
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:?ver} V4_CODE=${V4_CODE:?code} MODES=hot CKMAX=65536
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
export ROWS=${3:?rows} OPS=${4:?op} KMIN=${5:?kmin} KMAX=${6:?kmax}
case ${2:?part} in
v4)   exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-log-large-$OPS-$KMIN --tag fp-log -- $(L 4) time ;;
comp) exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-log-large-comp-$OPS-$ROWS-$KMIN --tag fp-log -- $(L 1) time ;;
*)    exit 2 ;;
esac
