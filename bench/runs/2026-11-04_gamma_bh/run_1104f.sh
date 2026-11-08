#!/bin/sh
# v4-1104f (gamma b0b75dad): W16 2^14 .. 2^22 digits (W1's code is v4-1104e's), 1/16 octave; bh's gamma operation is on
# the bh branch gamma (worktree /home/dev/bigint/bh-gamma, not merged): its bin/bh
set -u
cd "$(dirname "$0")"
/home/dev/bigint/bh-gamma/bin/bh perfrun specs/gamma-v4-1104f-w16.json --ledger budget_ledger.json
echo "== all done"
