#!/bin/sh
# Batch 10 (README): v4-1101l (branch gcd-mt 62f2301f: the leaves' matrix on a second rank, NTT48's dots on the team)
# W16 / W8: gcd 4096 .. 1048576, exgcd and jacobi 4096 .. 262144. retime.py: quiet.py on the runs' CPUs, the
# server-idle check between specs, every run's hygiene. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1101l-mt exgcd-v4-1101l-mt jacobi-v4-1101l-mt
echo "== all done"
