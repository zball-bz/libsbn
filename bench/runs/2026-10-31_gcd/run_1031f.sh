#!/bin/sh
# Batch 3 (README): v4-1031f (ad610c51: dots + the approximate HGCD) W1 to 262144 limbs, v3 main-1008's W1 references
# extended to 262144 on the same grid, then W16 / W8 from 4096 to 262144 for both (v3's MT re-timed: its 10-17 data
# was turbo with one input per point). Each after quiet.py (QUIET_N=24 for the team runs); retime.py re-runs a run bh's
# hygiene rejects. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1031f exgcd-v4-1031f jacobi-v4-1031f gcd-libsbn-pinned-ext exgcd-libsbn-pinned-ext jacobi-libsbn-pinned-ext
QUIET_N=24 python3 -B retime.py gcd-v4-1031f-mt gcd-libsbn-pinned-mt exgcd-v4-1031f-mt exgcd-libsbn-pinned-mt jacobi-v4-1031f-mt jacobi-libsbn-pinned-mt
echo "== all done"
