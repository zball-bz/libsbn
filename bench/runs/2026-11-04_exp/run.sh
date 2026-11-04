#!/bin/sh
# fp exp / expm1 (docs/design/functions.md 7 step 3, docs/proofs/fp-exp.md): the methods fexp, fexpm1 on fpbench's harness
# v4-fpbench-2, ver v4-1104i (library 16dc0e7bdb46eab0: the S kernels to 512 limbs; no plan above them yet).
# usage: run.sh TIMERS_DIR PART (fpbench built with the competitor rows, as bench/runs/2026-10-26_fp-large/run_step1.sh;
# the timers are deleted after the runs). PART:
#   small  v4 fexp fexpm1, k 1..512, hot and cold, 24 layouts
#   comp-exp, comp-expm1   MPFR, arb, nfloat, mp_real (exp only), k 1..512, hot, 1 process per method (one process for
#          both ran 11 s and passed bh's 100 involuntary context switches at the normal rate)
set -eu
T=${1:?timers}
export V4_VER=v4-1104i V4_CODE=16dc0e7bdb46eab0 OPS=exp,expm1 ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
small) exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp-small --tag fp-exp -- $(L 24) time ;;
comp-exp|comp-expm1) export ROWS=mpfr,arb,nfloat,mp_real CKMAX=512 MODES=hot OPS=${2#comp-}
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp-$2 --tag fp-exp -- $(L 1) time ;;
esac
