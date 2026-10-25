#!/bin/sh
# the v4-1025g reference pass, W1 .. W16 in turn (bh perfrun takes both benchmark locks and pins itself)
for w in 1 2 4 8 16; do
  /home/dev/bigint/bh/bin/bh perfrun /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-w/ref-w$w.json --ledger /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-w/budget_ledger.json > /home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-w/run-g-w$w.log 2>&1
  echo "w$w exit $?"
done
