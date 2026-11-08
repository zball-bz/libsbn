#!/bin/sh
# p(n) end to end, the two libraries' probes alternating per n, two rounds (each process: W16, W8, W4)
for n in 13 14 15 16; do
  for r in 1 2; do
    if [ $r = 1 ]; then order="old tt"; else order="tt old"; fi
    for b in $order; do
      flock /home/dev/bigint/libsbn_v3-u52/build/benchmark.lock flock /home/dev/bigint/libsbn_v3/build/benchmark.lock taskset -c 12 ./pn_$b.bin $n | sed "s/^/$b r$r /"
    done
  done
done
