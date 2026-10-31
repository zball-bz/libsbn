#!/bin/sh
# Batch 8 (README): v4-1031k (branch gcd-mt a5f9b89b: the GCD on a team, steps 1-2) W8 / W16 4096 .. 262144 for gcd,
# exgcd, jacobi, and gcd W1 4096 .. 262144 (the one-rank paths as v4-1031j). Each after quiet.py (QUIET_N=24 for the
# team runs); retime.py re-runs a run bh's hygiene rejects. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
QUIET_N=24 python3 -B retime.py gcd-v4-1031k-mt exgcd-v4-1031k-mt jacobi-v4-1031k-mt
python3 -B retime.py gcd-v4-1031k
echo "== all done"
