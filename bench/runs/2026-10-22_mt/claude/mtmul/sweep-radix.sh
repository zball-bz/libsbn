#!/bin/sh
# radix 3, 5, 7 shapes (16-bit balanced CT): the serial product, rows at W2/W4/W8 (table: sweep-radix.py)
S=$1; C=$2
for MN in 3:49152 3:98304 3:196608 5:81920 5:163840 7:114688 7:229376; do
  M=${MN%%:*}; N=${MN##*:}
  for sq in "" sqr; do
    MT_RADIX=$M $S/mtprof $C $N $sq | grep -E "whole|serial" | sed "s/^/M$M /"
  done
done
