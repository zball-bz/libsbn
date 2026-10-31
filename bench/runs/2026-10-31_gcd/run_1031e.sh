#!/bin/sh
# Batch 2 (README): the references re-timed with bh's default input count (16 inputs to 512 limbs, 4 to 4096, 1 above),
# as v4's runs; the first reference runs had one input per point (the 10-17 night specs), so the branch predictor
# learned the Lehmer quotients (v3 1.5x faster at 54..512 limbs). And exgcd v4-1031e (the one call's small paths).
set -u
cd "$(dirname "$0")"
python3 -B retime.py exgcd-v4-1031e gcd-libsbn-pinned-auto exgcd-libsbn-pinned-auto jacobi-libsbn-pinned-auto gcd-gmp-pinned-auto exgcd-gmp-pinned-auto jacobi-gmp-pinned-auto
echo "== all done"
