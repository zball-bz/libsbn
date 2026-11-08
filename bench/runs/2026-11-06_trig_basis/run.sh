#!/bin/sh
# fp sin, cos, tan, atan with a trig basis on bh (docs/proofs/fp-trig.md 17-20): the rows v4b13, v4b32 (lib
# libsbn/basis13, libsbn/basis32: bases of 13 and 32 Gaussian primes built for each point's k outside the timer) on
# fpbench's harness v4-fpbench-2, ver V4_VER (library V4_CODE), k 505 .. 16384, hot, 4 layouts; the v4 rows (no basis)
# and the competitors stand from v4-1106c / v4-1106b. usage: run.sh TIMERS_DIR PART ROWS OP KMIN KMAX (tools/build.py
# ndjson --out TIMERS_DIR; the timers are deleted after the runs). PART: v4 (the only one).
# A process stays under about 6 s with its bases' builds (n atans at k + 9 limbs per point): segs.txt.
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:?ver} V4_CODE=${V4_CODE:?code} MODES=hot
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
export ROWS=${3:?rows} OPS=${4:?op} KMIN=${5:?kmin} KMAX=${6:?kmax}
case ${2:?part} in
v4) exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-trig-basis-$OPS-$KMIN --tag fp-trig -- $(L 4) time ;;
*)  exit 2 ;;
esac
