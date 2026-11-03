#!/bin/sh
# v4-1102c (sieve 65086d6b): W1 and W8 / W16 prime counts (primesieve's points from v4-1102a's runs: unchanged code)
set -u
cd "$(dirname "$0")"
/home/dev/bigint/bh/bin/bh perfrun specs/primes-v4-1102c.json --ledger budget_ledger.json
/home/dev/bigint/bh/bin/bh perfrun specs/primes-v4-1102c-mt.json --ledger budget_ledger.json
echo "== all done"
