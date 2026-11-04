#!/bin/sh
# the three specs whose first runs had hygiene flags (base e: L3 neighbour 47 %; new log 2: L3 neighbour 38 %; base
# Catalan: server cpu 6 30 %, L3 neighbour 96 %): re-timed, the first runs tagged +invalid
set -u
cd "$(dirname "$0")"
/home/dev/bigint/bh-gamma/bin/bh perfrun specs/series-core-v4-1104f-w1-e.json --ledger budget_ledger.json
/home/dev/bigint/bh-gamma/bin/bh perfrun specs/series-core-v4-1104g-w1-log2.json --ledger budget_ledger.json
/home/dev/bigint/bh-gamma/bin/bh perfrun specs/series-core-v4-1104f-w1-catalan.json --ledger budget_ledger.json
echo "== all done"
