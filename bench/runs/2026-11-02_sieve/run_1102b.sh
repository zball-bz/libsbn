#!/bin/sh
# v4-1102b (sieve 48f8164d): W1 and W8 / W16 prime counts (primesieve's points from v4-1102a's runs: unchanged code)
set -u
cd "$(dirname "$0")"
/home/dev/bigint/bh/bin/bh perfrun specs/primes-v4-1102b.json --ledger budget_ledger.json
/home/dev/bigint/bh/bin/bh perfrun specs/primes-v4-1102b-mt.json --ledger budget_ledger.json
echo "== all done"
