#!/bin/sh
L="flock /home/dev/bigint/libsbn_v3-u52/build/benchmark.lock flock /home/dev/bigint/libsbn_v3/build/benchmark.lock"
for n in 14 15 16 17; do
  for r in 1 2; do
    if [ $r = 1 ]; then
      $L taskset -c 12 ./side.bin v4 $n 16; $L taskset -c 0-15 ./side.bin flint $n 16
    else
      $L taskset -c 0-15 ./side.bin flint $n 16; $L taskset -c 12 ./side.bin v4 $n 16
    fi
  done
done
