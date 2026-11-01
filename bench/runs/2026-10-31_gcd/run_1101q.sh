#!/bin/sh
# Batch 15 (README): v4-1101p (branch gcd-mt 41570992: a dot's stored sides forwarded at once on the team,
# ntt48_forward_n; the forwards with the first dot in one team region, ntt48_forward_mac): W1 gcd 98304 .. 1048576,
# exgcd and jacobi to 262144; W16 / W8 all three 98304 .. 1048576 (only the NTT48 dots changed, from an + bn = 98304).
# retime.py: quiet.py on the runs' CPUs, the server-idle check between specs, every run's hygiene. Bare: perfrun takes
# the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1101p exgcd-v4-1101p jacobi-v4-1101p gcd-v4-1101p-mt exgcd-v4-1101p-mt jacobi-v4-1101p-mt
echo "== all done"
