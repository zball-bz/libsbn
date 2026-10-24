#!/bin/sh
S=$1; C=$2
for pass in 1 2; do
for MN in 1:131072 3:196608 5:163840 7:229376; do
  M=${MN%%:*}; N=${MN##*:}
  for ch in 0 16 32; do
    MT_RADIX=$M MT_CHUNK=$ch $S/mtprof $C $N | grep whole | sed "s/^/M$M c$ch p$pass /"
  done
done
done
