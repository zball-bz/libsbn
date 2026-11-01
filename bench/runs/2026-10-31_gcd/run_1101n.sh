#!/bin/sh
# Batch 12 (README): v4-1101m (branch gcd-mt 567726a6: the dot tasks' pointwise by frequency shares on every rank),
# W16 / W8, gcd, exgcd and jacobi 4096 .. 1048576. retime.py: quiet.py on the runs' CPUs, the server-idle check
# between specs, every run's hygiene. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1101m-mt exgcd-v4-1101m-mt jacobi-v4-1101m-mt
echo "== all done"
