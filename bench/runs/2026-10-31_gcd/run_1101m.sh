#!/bin/sh
# Batch 11 (README): exgcd and jacobi on teams to 1048576 limbs: v4-1101l (the same code, its driver rebuilt) and v3
# main-1008, W16 / W8 at 273750 .. 1048576 (the 1/16-octave grid above 262144). retime.py: quiet.py on the runs' CPUs,
# the server-idle check between specs, every run's hygiene. Bare: perfrun takes the locks and pins itself.
set -u
cd "$(dirname "$0")"
python3 -B retime.py exgcd-v4-1101l-mt-ext exgcd-libsbn-pinned-mt-ext jacobi-v4-1101l-mt-ext jacobi-libsbn-pinned-mt-ext
echo "== all done"
