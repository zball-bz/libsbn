#!/bin/sh
# the paired pass (v4.mulmid with v4.mulmid.nn in the same processes), W2 .. W16 from n 32768
D=/home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-z
for w in 2 4 8 16; do
  sleep 30   # the session's own process idle before the timing CPU check
  /home/dev/bigint/bh/bin/bh perfrun $D/nn-w$w.json --ledger $D/budget_ledger.json > $D/run-nn-w$w.log 2>&1
  echo "w$w exit $?"
done
