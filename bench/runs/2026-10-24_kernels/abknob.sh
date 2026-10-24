#!/bin/sh
# Same-binary A/B by a probe knob: abknob.sh PROBE KNOB WIDTH ROUNDS N... (arm old = knob set to 1, new = 0)
B=$1; KN=$2; W=$3; R=$4; shift 4
for round in $(seq 1 $R); do for n in "$@"; do for op in mul sqr; do s=""; [ $op = sqr ] && s=sqr
  for arm in old new; do v=1; [ $arm = new ] && v=0
    echo "arm $arm round $round w $W $(env NK$KN=$v PROBE_HASH=1 $B/ntt48mt $n 8 $W $([ $W = 1 ] && echo 5 || echo 15) $s flat)"
  done; done; done; done
