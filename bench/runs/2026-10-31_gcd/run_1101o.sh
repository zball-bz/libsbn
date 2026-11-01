#!/bin/sh
# Batch 13 (README): v4-1101n (branch gcd-mt c6a6c3f4: the NTT48 applications' room for the usual reduced pair, by
# pieces beyond it; ring plans on teams by ceil(primes / ranks)), 98304 .. : W1 gcd to 1048576, exgcd and jacobi to
# 262144; W16 / W8 all three to 1048576. retime.py: quiet.py on the runs' CPUs, the server-idle check between specs,
# every run's hygiene. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1101n exgcd-v4-1101n jacobi-v4-1101n gcd-v4-1101n-mt exgcd-v4-1101n-mt jacobi-v4-1101n-mt
echo "== all done"
