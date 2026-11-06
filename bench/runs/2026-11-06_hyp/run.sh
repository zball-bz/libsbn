#!/bin/sh
# fp sinh, cosh, tanh, asinh, acosh, atanh on bh (docs/proofs/fp-hyp.md): the methods fsinh .. fatanh on fpbench's
# harness v4-fpbench-2, ver V4_VER (library V4_CODE): rows v4 (k 1 .. 16384), v4b13 (an exp basis of 13 primes built per
# point outside the timer; above 4101 limbs only, where the basis is used) and the competitors MPFR (to 8192) and arb (to
# 16384), timed once. usage: run.sh TIMERS_DIR PART ROWS OP KMIN KMAX (tools/build.py ndjson --out TIMERS_DIR with
# FPBENCH_COMP_*; the timers are deleted after the runs). PART:
#   v4 ROWS OP KMIN KMAX      v4 rows, hot, 4 layouts
#   comp LIB OP KMIN KMAX     one competitor (arb, mpfr), hot, 1 process
# A process stays under about 6 s: segs.txt; retries by bench/runs/2026-11-05_log_large/retry.py (RUN_SH=this).
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:?ver} V4_CODE=${V4_CODE:?code} MODES=hot CKMAX=65536
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
export ROWS=${3:?rows} OPS=${4:?op} KMIN=${5:?kmin} KMAX=${6:?kmax}
case ${2:?part} in
v4)   exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-hyp-$OPS-$ROWS-$KMIN --tag fp-hyp -- $(L 4) time ;;
comp) exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-hyp-comp-$OPS-$ROWS-$KMIN --tag fp-hyp -- $(L 1) time ;;
*)    exit 2 ;;
esac
