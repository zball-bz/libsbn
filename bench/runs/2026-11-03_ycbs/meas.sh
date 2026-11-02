#!/bin/sh
# meas.sh NAME CMD...: CMD with PPT/Tctl (powsamp.py) and task-clock/cycles/instructions (ipc.sh) into
# build/scratch/ycbs/NAME.pow / NAME.ipc; for ycrun.sh the counters go through IPCOUT (its launcher execs the binary)
R=/home/dev/bigint/libsbn_v4/bench/runs/2026-11-03_ycbs S=/home/dev/bigint/libsbn_v4/build/scratch/ycbs
n=$1; shift
echo "== $n $(cat /sys/class/ec_su_axb35/apu/power_mode)"
if [ "$1" = yc ]; then shift; exec env IPCOUT=$S/$n.ipc KEEPLOG=$S/$n.log python3 $R/powsamp.py $S/$n.pow -- sh $R/ycrun.sh "$@"; fi
exec python3 $R/powsamp.py $S/$n.pow -- sh $R/ipc.sh $S/$n.ipc "$@"
