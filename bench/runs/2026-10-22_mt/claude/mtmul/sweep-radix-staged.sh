#!/bin/sh
# radix 3, 5, 7 rows in place (MT_STAGED=1) vs staged (2), mul; two passes
S=$1; C=$2
for pass in 1 2; do
for MN in 3:49152 3:98304 5:81920 5:163840 7:114688 7:229376; do
  M=${MN%%:*}; N=${MN##*:}
  for st in 1 2; do
    MT_RADIX=$M MT_STAGED=$st $S/mtprof $C $N | grep whole | grep -v W1 | sed "s/^/M$M s$st p$pass /"
  done
done
done
