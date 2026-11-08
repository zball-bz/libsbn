#!/bin/sh
# rounds.sh <out> <digits> <n,n,...> <rounds>: per round both modes (chain, EXACT=1), the order of n rotated and
# reversed and the modes alternated by round (from the libsbn_v4 root, the caller holding the benchmark locks)
set -e
out=$1; D=$2; T=$3; R=$4
i=0
while [ $i -lt $R ]; do
  L=$(python3 -I -c "import sys; t=sys.argv[1].split(','); r=int(sys.argv[2]); n=len(t); k=r*n//int(sys.argv[3]); s=t[k:]+t[:k]; print(','.join(s[::-1] if r%2 else s))" "$T" $i $R)
  if [ $((i % 2)) = 0 ]; then sh bench/runs/2026-11-04_gamma_g2/pB.sh $out $D $L; EXACT=1 sh bench/runs/2026-11-04_gamma_g2/pB.sh $out $D $L
  else EXACT=1 sh bench/runs/2026-11-04_gamma_g2/pB.sh $out $D $L; sh bench/runs/2026-11-04_gamma_g2/pB.sh $out $D $L; fi
  i=$((i+1))
done
