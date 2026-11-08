#!/bin/sh
# fp exp / expm1 above 512 limbs (docs/design/functions.md 7 step 3, docs/proofs/fp-exp.md 10-17): the methods fexp,
# fexpm1 on fpbench's harness v4-fpbench-2, ver v4-1104o (library 97897757395c378c: the S kernels to 512 limbs, the
# multi-prime reduction, bit-burst chunks and the sinh series above, exp to 4101 limbs, expm1 to 3074).
# usage: run.sh TIMERS_DIR PART (fpbench built with the competitor rows, as bench/runs/2026-10-26_fp-large/run_step1.sh;
# the timers are deleted after the runs). PART:
#   small  v4 fexp fexpm1, k 1..512, hot and cold, 24 layouts (the S kernels: exp_parts.hpp's shared code changed them)
#   large  v4 fexp fexpm1, k 513..4101, hot, 4 layouts
#   comp OP LIB KMIN KMAX [K ...]   one competitor (mpfr, arb, mp_real: exp only; nfloat has no points above 512) on
#          OP (exp, expm1), k KMIN..KMAX on the grid or the list K, hot, 1 process; the points to 512 stand from
#          bench/runs/2026-11-04_exp/run.sh. A process stays under about 8 s (bh's 100 involuntary context switches come
#          at about 12 per second): MPFR in three ranges (513..2048, 2049..3025, 3026..4101). mp_real's exp aborts at
#          k = 2774 on the pool's inputs (FLINT 3.7-dev: "_mp_real_exp_reduced (mp_real): error bound 98 ulps",
#          reproducible with the default rounds), so its run lists the grid without 2774 (README.md 4)
set -eu
T=${1:?timers}
export V4_VER=v4-1104o V4_CODE=97897757395c378c OPS=exp,expm1 ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
small) exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp-large-small --tag fp-exp -- $(L 24) time ;;
large) export KMIN=513 KMAX=4101 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp-large-large --tag fp-exp -- $(L 4) time ;;
comp)  export OPS=${3:?op} ROWS=${4:?lib} KMIN=${5:?kmin} KMAX=${6:?kmax} CKMAX=4101 MODES=hot
       shift 6
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp-large-comp-$OPS-$ROWS-$KMIN --tag fp-exp -- $(L 1) time "$@" ;;
esac
