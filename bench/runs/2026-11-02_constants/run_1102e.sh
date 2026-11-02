#!/bin/sh
# v4-1102e (bsplit 7110f007): the constants' digits, W1, then W16 / W8 (bh's worktree bh-constants: the const_* ops)
set -u
cd "$(dirname "$0")"
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e.json --ledger budget_ledger.json
/home/dev/bigint/bh-constants/bin/bh perfrun specs/constants-v4-1102e-mt.json --ledger budget_ledger.json
echo "== all done"
