#!/bin/sh
# R3 on bh (README.md here): ballbench (harness v4-ballbench-4, bench/ndjson/ballbench.cpp; v4 rows only, three radius
# slices, k 1 .. 64, four layouts, hot) for the 20 methods whose machine code R3 changed (the 17 functions, bpow,
# batan2, broot7), the old library (5b22b108, ver v4-1111r2) and the new one (R3, ver v4-1111r3), the two interleaved per
# method (alternating which goes first). usage: [NEW_VER=.. NEW_CODE=..] bh_run.sh OLD_TIMERS NEW_TIMERS [OP ...]
# (tools/build.py ndjson --only ballbench --out DIR in each tree; the timers are deleted afterwards). One line per run:
# op ver uuid. The first pass: v4-1111r3 (66dc028c); after the atan2 / pow / root fix: NEW_VER=v4-1111r3b (3c7ea9f1).
set -eu
O=${1:?old timers}; N=${2:?new timers}; shift 2
OPS=${*:-"bexp bexpm1 blog blog1p bsin bcos btan batan basin bacos bsinh bcosh btanh basinh bacosh batanh bcbrt bpow batan2 broot7"}
i=0
for op in $OPS; do
  for side in $( [ $((i % 2)) = 0 ] && echo "old new" || echo "new old" ); do
    if [ $side = old ]; then T=$O; ver=v4-1111r2; code=46659daf4a509ee6; else T=$N; ver=${NEW_VER:-v4-1111r3}; code=${NEW_CODE:-66dc028c03717fa4}; fi
    out=$(V4_VER=$ver V4_CODE=$code ROWS=v4 OPS=$op KMIN=1 KMAX=64 /home/dev/bigint/bh/bin/bh run --no-cool \
          --name ball-$op-$ver --tag ball -- $T/ballbench.L1 $T/ballbench.L2 $T/ballbench.L3 $T/ballbench.L4 time 2>&1)
    uuid=$(echo "$out" | grep -oE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' | head -1)
    echo "$op $ver $uuid"
  done
  i=$((i + 1))
done
