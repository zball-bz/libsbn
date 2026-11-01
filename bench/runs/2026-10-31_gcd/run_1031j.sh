#!/bin/sh
# Batch 7 (README): v4-1031j (branch gcd-top 59317762: the approximate HGCD and NTT48 ring applications on the levels
# without a PQ16 ring, level 0 too) W1 from 65537 limbs (below: the same code as v4-1031i), gcd to 1048576, exgcd and
# jacobi to 262144. Each after quiet.py; retime.py re-runs a run bh's hygiene rejects. Bare: perfrun takes the locks
# and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1031j exgcd-v4-1031j jacobi-v4-1031j
echo "== all done"
