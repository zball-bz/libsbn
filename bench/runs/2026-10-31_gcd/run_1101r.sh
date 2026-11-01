#!/bin/sh
# Batch 15, again (README): v4-1101p's W1 gcd 98304 .. 1048576 and W16 exgcd 98304 .. 262144 once more (the first
# run's cross ratios to v4-1101o within 1 % against the paired probes' sign). Bare: perfrun takes the locks.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1101p-again exgcd-v4-1101p-mt-again
echo "== all done"
