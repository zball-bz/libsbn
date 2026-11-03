#!/bin/sh
# v4-1104a, second round: the two specs whose driver stopped at once in the first (2^64 - 59: the harness refused a
# second size field past 2^40, now allowed for const_log; W16: the spec lacked driver_cpus_env); both runs tagged invalid
set -u
cd "$(dirname "$0")"
for s in logn-v4-1104a-w1-18446744073709551557 logn-v4-1104a-w16-999999937; do
  /home/dev/bigint/bh-logn/bin/bh perfrun specs/$s.json --ledger budget_ledger.json
done
echo "== all done"
