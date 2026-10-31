#!/bin/sh
# bh runs of the gcd port (README): v4-1031d (gcd, exgcd, jacobi, W1 fresh to 92682 limbs) and the references re-timed at
# the pinned clock (v3 main-1008 to 92682, GMP 6.3.0 zen3 to 23170; their 10-17 data was turbo). Each after quiet.py;
# retime.py re-runs a run bh's hygiene rejects. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py gcd-v4-1031d exgcd-v4-1031d jacobi-v4-1031d gcd-libsbn-pinned exgcd-libsbn-pinned jacobi-libsbn-pinned gcd-gmp-pinned exgcd-gmp-pinned jacobi-gmp-pinned
echo "== all done"
