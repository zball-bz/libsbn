#!/bin/sh
# Batch 6 (README): v4-1031i (branch gcd-absorb aab4ac69: the second half absorbs the shortfall, two-term PQ16 dots)
# W1, gcd 1069 .. 1048576, exgcd 117 .. 262144, jacobi 1069 .. 262144 (below: the same code as v4-1031h). Each after
# quiet.py; retime.py re-runs a run bh's hygiene rejects. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1031i exgcd-v4-1031i jacobi-v4-1031i
echo "== all done"
