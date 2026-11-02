#!/bin/sh
# v4-1102e, second round: W1 points the first round's budget left, W16 points of its process 16 (sibling busy 23 %), W8
set -u
cd "$(dirname "$0")"
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w1-pi.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w1-e.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w1-log2.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w1-zeta3.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w1-catalan.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w16-pi.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w16-e.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w16-log2.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w16-zeta3.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w16-catalan.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-b-w8.json --ledger budget_ledger.json
echo "== all done"
