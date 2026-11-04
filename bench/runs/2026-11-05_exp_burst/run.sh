#!/bin/sh
# fp exp / expm1 above the prime logs (docs/design/functions.md 7 step 3, docs/proofs/fp-exp.md 18-20): the methods fexp,
# fexpm1 on fpbench's harness v4-fpbench-2, ver v4-1105b (library a4b79962a117f903: the burst method above 4101 limbs,
# the dioph method's running products and run-time cut below; the S kernels to 512 unchanged: their points stand from
# v4-1104o). usage: run.sh TIMERS_DIR PART ARGS (fpbench built with the competitor rows, as
# bench/runs/2026-10-26_fp-large/run_step1.sh; the timers are deleted after the runs). PART:
#   v4 OP KMIN KMAX [K ...]      v4 on OP (exp, expm1), k KMIN..KMAX on the grid or the list K, hot, 4 layouts
#   comp OP LIB KMIN KMAX [K ...] one competitor (mpfr, arb, mp_real: exp only), hot, 1 process
# A process stays under about 8 s (bh's 100 involuntary context switches come at about 12 per second): the ranges in
# README.md 3.
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:-v4-1105b} V4_CODE=${V4_CODE:-a4b79962a117f903} ROWS=v4 MODES=hot CKMAX=65536
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
v4)   export OPS=${3:?op} KMIN=${4:?kmin} KMAX=${5:?kmax}
      shift 5
      exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp-burst-$OPS-$KMIN --tag fp-exp -- $(L 4) time "$@" ;;
comp) export OPS=${3:?op} ROWS=${4:?lib} KMIN=${5:?kmin} KMAX=${6:?kmax}
      shift 6
      exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp-burst-comp-$OPS-$ROWS-$KMIN --tag fp-exp -- $(L 1) time "$@" ;;
esac
