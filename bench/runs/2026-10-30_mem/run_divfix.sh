#!/bin/sh
# bh runs of v4-1031c (README "Doing both"): the methods whose code changed from v4-1031b (division blocks' residue
# take, residue_of); W1 and W8 after quiet.py, W16 after 24 quiet windows (retime.py re-runs rejected runs); bare.
set -u
cd "$(dirname "$0")"
python3 -B retime.py divrem-v4-1031c div-v4-1031c sqrtrem-v4-1031c divrem-v4-1031c-w8
QUIET_N=24 python3 -B retime.py divrem-v4-1031c-w16
echo "== all done"
