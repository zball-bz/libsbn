#!/bin/sh
# Batch 14 (README): v4-1101o (branch gcd-mt 3270eeb0: the NTT48 dots' and the applications' copies, complements and
# sums on the team; the NTT48 dots' primes by the least flat cost on their ranks): W1 gcd 98304 .. 1048576, exgcd and
# jacobi to 262144 (below 98304 the one-rank code as v4-1101n); W16 / W8 all three 16384 .. 1048576 (the team's passes
# from adjustments of 8192 limbs). retime.py: quiet.py on the runs' CPUs, the server-idle check between specs, every
# run's hygiene. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1101o exgcd-v4-1101o jacobi-v4-1101o gcd-v4-1101o-mt exgcd-v4-1101o-mt jacobi-v4-1101o-mt
echo "== all done"
