#!/bin/sh
# run.sh EVENTS SHAPES...: each shape, 2 rounds, binaries old d new alternating; prints ns and counter values
EV=$1; shift
for s in "$@"; do for r in 1 2; do for b in old d new; do
  out=$(perf stat -x, -e $EV taskset -c 3 ./pmu_$b $s 1.0 2>&1)
  ns=$(echo "$out" | grep " ns" | awk '{print $2}')
  vals=$(echo "$out" | grep -v " ns" | awk -F, '{printf "%s=%s ", $3, $1}')
  echo "$s r$r $b ns=$ns $vals"
done; done; done
