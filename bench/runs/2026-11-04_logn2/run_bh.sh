#!/bin/sh
# v4-1104a (logn d2341c98): log(arg) digits, W1 for arg 3, 999999937, 2^64 - 59, W16 for 999999937 (bh's worktree
# bh-logn, branch logn off constants: the const_log operation, method logn, a slice per arg)
set -u
cd "$(dirname "$0")"
for s in logn-v4-1104a-w1-3 logn-v4-1104a-w1-999999937 logn-v4-1104a-w1-18446744073709551557 logn-v4-1104a-w16-999999937; do
  /home/dev/bigint/bh-logn/bin/bh perfrun specs/$s.json --ledger budget_ledger.json
done
echo "== all done"
