#!/bin/sh
# bh perfruns of 10-30 (README): the division's teams and long divisors, old (v4-1030d, 2a724a01 rebuilt: same
# archive) against new (v4-1030e, 060df606), interleaved; radix W1 and teams for v4-1030e. usage: run_1030.sh SPEC...
# (names under specs/, without .json); bare (perfrun takes the locks and pins itself), 30 s between runs.
set -u
cd "$(dirname "$0")"
for s in "$@"; do
    echo "== $s"
    /home/dev/bigint/bh/bin/bh perfrun specs/$s.json --ledger budget_ledger.json 2>&1 | grep -E "^run |done in|not run|error|Error|skip|invalid|uploaded|exit [1-9]"
    sleep 60
done
echo "== all done"
