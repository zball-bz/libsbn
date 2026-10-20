#!/bin/sh
# usage: leafrun.sh BIN VARIANT... : cycles, instructions per leaf (perf stat), 2 rounds
B=$1; shift
for r in 1 2; do for v in "$@"; do
  out=$(taskset -c 3 perf stat -x, -e cycles:u,instructions:u $B $v 0.4 2>/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/io/pstat.txt)
  runs=$(echo "$out" | sed -n 's/.*: \([0-9]*\) runs of \([0-9]*\) leaves.*/\1 \2/p')
  ns=$(echo "$out" | sed -n 's/.*leaves, \([0-9.]*\) ns per leaf.*/\1/p')
  cyc=$(grep cycles /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/io/pstat.txt | cut -d, -f1)
  ins=$(grep instructions /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/io/pstat.txt | cut -d, -f1)
  echo "$v $runs $ns $cyc $ins" | awk '{l=$2*$3; printf "%-4s %6.2f ns/leaf %6.1f cyc/leaf %5.0f ins/leaf IPC %.2f\n",$1,$4,$5/l,$6/l,$6/$5}'
  [ -n "$(echo "$out" | grep MISMATCH)" ] && echo "$out"
done; done
