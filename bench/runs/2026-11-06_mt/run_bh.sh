#!/bin/sh
# The transcendental functions on teams on bh (docs/proofs/fp-exp.md 25, fp-log.md 17, fp-trig.md 24; README.md 6):
# fexp, flog, fsin, fatan, fasin, fatan2, fsinh, fatanh in the modes hot-w8 and hot-w16 (bh --cpuset w8 / w16; fpbench
# runs v4 on a team from 768 limbs), ver V4_VER (library V4_CODE), k 768..65536, 2 layouts. usage: run_bh.sh TIMERS_DIR W
# OP KMIN KMAX (tools/build.py ndjson --out TIMERS_DIR; the timers are deleted after the runs); segs_bh.txt, retries by
# bench/runs/2026-11-05_log_large/retry.py (RUN_SH=this).
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:?ver} V4_CODE=${V4_CODE:?code} MODES=hot ROWS=v4
export OPS=${3:?op} KMIN=${4:?kmin} KMAX=${5:?kmax}
exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset ${2:?w} --name fp-mt-$2-$OPS-$KMIN --tag fp-mt -- $T/fpbench.L1 $T/fpbench.L2 time
