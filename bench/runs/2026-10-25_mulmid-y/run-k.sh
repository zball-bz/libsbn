#!/bin/sh
# the v4-1025k reference pass, W2 and W4 (W8, W16 run as v4-1025j: flat_middle_packed is unchanged from 8 ranks)
D=/home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-y
for w in 2 4; do
  /home/dev/bigint/bh/bin/bh perfrun $D/ref-k-w$w.json --ledger $D/budget_ledger.json > $D/run-k-w$w.log 2>&1
  echo "w$w exit $?"
done
