#!/bin/sh
# the v4-1025l reference pass: W1 whole range, W2..W16 to n 1024 (bh perfrun takes both benchmark locks and pins itself)
D=/home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-z
sleep 30   # the session's own process idle before the first timing CPU check
for w in 1 2 4 8 16; do
  /home/dev/bigint/bh/bin/bh perfrun $D/ref-w$w.json --ledger $D/budget_ledger.json > $D/run-l-w$w.log 2>&1
  echo "w$w exit $?"
done
