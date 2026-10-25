#!/bin/sh
# the v4-1025f reference pass, W1 .. W16 in turn (bh perfrun takes both benchmark locks and pins itself)
for w in 1 2 4 8 16; do
  /home/dev/bigint/bh/bin/bh perfrun /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-v/ref-w$w.json --ledger /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-v/budget_ledger.json > /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-v/run-f-w$w.log 2>&1
  echo "w$w exit $?"
done
