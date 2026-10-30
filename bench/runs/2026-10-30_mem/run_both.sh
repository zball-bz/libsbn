#!/bin/sh
# bh runs of v4-1031b (README "Doing both"): W1, W8, W16 curves through retime.py (quiet.py before each, re-run when the
# hygiene rejects a run, W16 after 24 quiet windows), then fp inv/fdiv/fsqrt (fpbench, hot) on 1 and 16 ranks through
# fp_run.py. usage: run_both.sh TIMERS_DIR (the drivers are the specs' drv-t3; drivers and timers are deleted after
# the runs); bare: perfrun and bh run take the locks and pin themselves.
set -u
cd "$(dirname "$0")"
T=${1:?timers}
python3 -B retime.py mul-v4-1031b-w1 divrem-v4-1031b div-v4-1031b sqrtrem-v4-1031b format_int-v4-1031b \
    format_fraction-v4-1031b parse_int-v4-1031b parse_fraction-v4-1031b mul-v4-1031b-w8 divrem-v4-1031b-w8
QUIET_N=24 python3 -B retime.py mul-v4-1031b-w16 divrem-v4-1031b-w16 format_int-v4-1031b-w16 \
    format_fraction-v4-1031b-w16 parse_int-v4-1031b-w16 parse_fraction-v4-1031b-w16
python3 -B fp_run.py - "$T" --versions v4-1031a,v4-1031b --width 1
QUIET_N=24 python3 -B fp_run.py - "$T" --versions v4-1031a,v4-1031b --width 16
echo "== all done"
