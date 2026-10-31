#!/bin/sh
# v4-1025l at W2..W16 for n 1069..31379 (the star's curve between its reference pass and its paired pass)
D=/home/dev/bigint/libsbn_v4-mulmid/bench/runs/2026-10-25_mulmid-z
for w in 2 4 8 16; do
  sleep 30
  /home/dev/bigint/bh/bin/bh perfrun $D/fill-w$w.json --ledger $D/budget_ledger.json > $D/run-fill-w$w.log 2>&1
  echo "w$w exit $?"
done
