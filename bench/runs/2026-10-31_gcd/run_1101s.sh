#!/bin/sh
# Batch 16 (README): v4-1101p's remaining range for the star (owner 2026-11-01 "就这样吧，先计时"): W1 gcd, exgcd,
# jacobi 1 .. 98303; W16 / W8 4096 .. 98303 (batch 15 measured 98304 up). The same driver (identity as
# drivers/perf_gcd_v4-1101p.json, rebuilt from the same archive). Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1101p-fill exgcd-v4-1101p-fill jacobi-v4-1101p-fill gcd-v4-1101p-mt-fill exgcd-v4-1101p-mt-fill jacobi-v4-1101p-mt-fill
echo "== all done"
