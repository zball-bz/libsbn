#!/bin/sh
# v4-1102d (sieve a9d77684): the polynomial value sieve, W1 against the spf table and trial division, then W16 / W8
set -u
cd "$(dirname "$0")"
/home/dev/bigint/bh/bin/bh perfrun specs/polysieve-v4-1102d.json --ledger budget_ledger.json
/home/dev/bigint/bh/bin/bh perfrun specs/polysieve-v4-1102d-mt.json --ledger budget_ledger.json
echo "== all done"
