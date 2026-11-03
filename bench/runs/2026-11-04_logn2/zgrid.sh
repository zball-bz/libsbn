#!/bin/sh
# zgrid.sh <out> <digits> <tokens file> <rounds>: pcost.sh per round, the order rotated and reversed by round (from the
# libsbn_v4 root, the caller holding the benchmark locks): zgrid.sh zgrid_1e6.jsonl 1000000 zgrid_1e6.tokens 3
set -e
out=$1; D=$2; T=$(cat $3); R=$4
i=0
while [ $i -lt $R ]; do
  L=$(python3 -I -c "import sys; t=sys.argv[1].split(','); r=int(sys.argv[2]); n=len(t); s=t[r*n//int(sys.argv[3]):]+t[:r*n//int(sys.argv[3])]; print(','.join(s[::-1] if r%2 else s))" "$T" $i $R)
  sh bench/runs/2026-11-04_logn2/pcost.sh $out $D 1 $L
  i=$((i+1))
done
