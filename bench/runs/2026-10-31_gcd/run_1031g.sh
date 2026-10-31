#!/bin/sh
# Batch 4 (README): v4-1031g (ddd9b1e5: outer steps at their own level, slot needs over the bound's shapes) W1, from
# the first grid point above the sizes it changes (gcd, jacobi 1069: the small kernels to 1024 limbs; exgcd 117: Lehmer
# to 112) to 262144. Each after quiet.py; retime.py re-runs a run bh's hygiene rejects. Bare: perfrun takes the locks
# and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1031g exgcd-v4-1031g jacobi-v4-1031g
echo "== all done"
