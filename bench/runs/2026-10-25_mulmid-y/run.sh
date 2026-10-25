#!/bin/sh
# the v4-1025j reference pass, W2 .. W16 in turn (bh perfrun takes both benchmark locks and pins itself)
for w in 2 4 8 16; do
  /home/dev/bigint/bh/bin/bh perfrun /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-y/ref-j-w$w.json --ledger /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-y/budget_ledger.json > /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-y/run-j-w$w.log 2>&1
  echo "w$w exit $?"
done
