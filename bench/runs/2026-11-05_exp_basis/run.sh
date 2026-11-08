#!/bin/sh
# exp / expm1 with a basis (docs/proofs/fp-exp.md 21-24; README.md 4): the methods fexp, fexpm1 on fpbench's harness
# v4-fpbench-2, ver v4-1105d (library a00eb99177f4aab1): v4 (no basis: dioph to 4101 with the reduction's generalized
# reads, burst above with the top limb split from its leading zeros) and the rows with a basis of 7 and 13 primes
# (series v4b7, v4b13: lib libsbn/basis7, libsbn/basis13; the basis built per point outside the timer, taken above
# 4101 limbs). usage: run.sh TIMERS_DIR PART OP KMIN KMAX (tools/build.py ndjson --out TIMERS_DIR; the timers are
# deleted after the runs). PART: v4 (the rows without a basis) or basis (v4b7, v4b13); hot, 4 layouts. A process stays
# under about 8 s: the segments in README.md 4.
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:-v4-1105d} V4_CODE=${V4_CODE:-a00eb99177f4aab1} MODES=hot
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
export OPS=${3:?op} KMIN=${4:?kmin} KMAX=${5:?kmax}
case ${2:?part} in
v4)    export ROWS=v4 ;;
basis) export ROWS=v4b7,v4b13 ;;
*)     exit 2 ;;
esac
exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp-basis-$2-$OPS-$KMIN --tag fp-exp -- $(L 4) time
