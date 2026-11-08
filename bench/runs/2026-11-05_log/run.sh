#!/bin/sh
# log / log1p's S kernel on bh (fpbench, harness v4-fpbench-2, hot, 4 layouts): the methods flog, flog1p, ver V4_VER
# (library V4_CODE) and the competitor rows (FLINT 3.7 mp_real / arb / nfloat, MPFR: timed once). usage: run.sh
# TIMERS_DIR PART OP KMIN KMAX (tools/build.py ndjson --out TIMERS_DIR with FPBENCH_COMP_*; the timers are deleted after the
# runs). PART: v4 or comp. A process stays under about 8 s.
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:?ver} V4_CODE=${V4_CODE:?code} MODES=hot
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
export OPS=${3:?op} KMIN=${4:?kmin} KMAX=${5:?kmax}
case ${2:?part} in
v4)   export ROWS=v4 ;;
comp) export ROWS=mp_real,arb,nfloat,mpfr ;;
*)    exit 2 ;;
esac
exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-log-$2-$OPS-$KMIN --tag fp-log -- $(L 4) time
