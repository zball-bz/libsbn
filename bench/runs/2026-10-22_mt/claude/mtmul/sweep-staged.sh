#!/bin/sh
# rows mode in place (MT_STAGED=1) and staged (2), every N and width, mul and sqr; two passes
S=$1; C=$2
for pass in 1 2; do
for N in 8192 16384 32768 65536 131072; do
  for sq in "" sqr; do
    for st in 1 2; do
      MT_MODE=3 MT_STAGED=$st $S/mtprof $C $N $sq | grep whole | sed "s/^/s$st p$pass /"
    done
  done
done
done
