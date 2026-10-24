#!/bin/sh
# Bailey forced np8 (no 'flat'): abB.sh OLD NEW WIDTH ROUNDS N...
O=$1; N=$2; W=$3; R=$4; shift 4
for round in $(seq 1 $R); do for n in "$@"; do for op in mul sqr; do s=""; [ $op = sqr ] && s=sqr
  for arm in old new; do b=$O; [ $arm = new ] && b=$N
    echo "arm $arm round $round w $W $(PROBE_HASH=1 $b/ntt48mt $n 8 $W $([ $n -ge 1048576 ] && echo 5 || echo 11) $s)"
  done; done; done; done
