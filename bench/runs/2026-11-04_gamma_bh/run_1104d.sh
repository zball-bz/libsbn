#!/bin/sh
# v4-1104d (gamma 950ad9dd): W1 1000 .. 2^19 digits, W16 2^14 .. 2^22 digits, 1/16 octave, 3 processes a point; bh's
# gamma operation is on the bh branch gamma (worktree /home/dev/bigint/bh-gamma, not merged): its bin/bh
set -u
cd "$(dirname "$0")"
/home/dev/bigint/bh-gamma/bin/bh perfrun specs/gamma-v4-1104d-w1.json --ledger budget_ledger.json
/home/dev/bigint/bh-gamma/bin/bh perfrun specs/gamma-v4-1104d-w16.json --ledger budget_ledger.json
echo "== all done"
