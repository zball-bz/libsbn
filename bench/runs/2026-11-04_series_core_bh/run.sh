#!/bin/sh
# series-core round (bsplit.md 9): W1 10 .. 64K-256K digits, the base (v4-1104f code, before the round) and the new
# (v4-1104g) for the six constants, then gamma W16 2^14 .. 2^22 (v4-1104f's W16 data is the base there); bh's gamma
# operation is on the bh branch gamma (worktree /home/dev/bigint/bh-gamma): its bin/bh
set -u
cd "$(dirname "$0")"
for c in pi e log2 zeta3 catalan gamma; do
  for v in v4-1104f v4-1104g; do
    /home/dev/bigint/bh-gamma/bin/bh perfrun specs/series-core-$v-w1-$c.json --ledger budget_ledger.json
  done
done
/home/dev/bigint/bh-gamma/bin/bh perfrun specs/series-core-v4-1104g-w16-gamma.json --ledger budget_ledger.json
echo "== all done"
