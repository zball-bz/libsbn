#!/bin/sh
# rounds.sh <out> <digits> <n,n,...> <rounds>: pB.sh per round, the order rotated and reversed by round (from the
# libsbn_v4 root, the caller holding the benchmark locks)
set -e
out=$1; D=$2; T=$3; R=$4
i=0
while [ $i -lt $R ]; do
  L=$(python3 -I -c "import sys; t=sys.argv[1].split(','); r=int(sys.argv[2]); n=len(t); k=r*n//int(sys.argv[3]); s=t[k:]+t[:k]; print(','.join(s[::-1] if r%2 else s))" "$T" $i $R)
  sh bench/runs/2026-11-04_gamma_probe/pB.sh $out $D $L
  i=$((i+1))
done
