#!/bin/sh
S=$1; C=$2
for N in 8192 16384 32768 65536 131072; do
  for sq in "" sqr; do
    for m in 1 2 3; do
      MT_MODE=$m $S/mtprof $C $N $sq | grep whole | sed "s/^/m$m /"
    done
  done
done
