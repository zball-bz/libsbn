#!/bin/sh
# fp trig S tier on bh (docs/design/functions.md 7 step 5, docs/proofs/fp-trig.md): the methods fsin, fcos, ftan,
# fatan, fasin, facos on fpbench's harness v4-fpbench-2, ver V4_VER (library V4_CODE), k on the fp grid to 504, and the
# competitors (FLINT 3.7 mp_real: sin, cos, atan; arb and MPFR: all six; timed once). usage: run.sh TIMERS_DIR PART ARGS
# (tools/build.py ndjson --out TIMERS_DIR with FPBENCH_COMP_*; the timers are deleted after the runs). PART:
#   v4 ROWS OP KMIN KMAX      v4 rows on OP, hot, 4 layouts
#   comp LIB OP KMIN KMAX     one competitor (mp_real, arb, mpfr), hot, 1 process
# A process stays under about 8 s (bh's 100 involuntary context switches); segs.txt; the log campaign's retry.py
# (RUN_SH=this) waits for idle timing CPUs and re-runs flagged segments.
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:?ver} V4_CODE=${V4_CODE:?code} MODES=hot CKMAX=65536
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
export ROWS=${3:?rows} OPS=${4:?op} KMIN=${5:?kmin} KMAX=${6:?kmax}
case ${2:?part} in
v4)   exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-trig-$OPS-$KMIN --tag fp-trig -- $(L 4) time ;;
comp) exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-trig-comp-$OPS-$ROWS-$KMIN --tag fp-trig -- $(L 1) time ;;
*)    exit 2 ;;
esac
