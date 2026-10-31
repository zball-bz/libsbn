#!/bin/sh
# Batch 5 (README): gcd v4-1031h (419bd20f: NTT48 two-term dots at the HGCD's top levels) W1 131072 .. 1048576, and v3
# main-1008's W1 references extended to 1048576 on the same grid (the slope beyond 262144). Each after quiet.py;
# retime.py re-runs a run bh's hygiene rejects. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1031h gcd-libsbn-pinned-ext2
echo "== all done"
