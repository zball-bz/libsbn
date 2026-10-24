B=/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/w8/probe4/ntt48mt
for round in 1 2 3; do
 for n in 46341 74632 96785 131072 155872 185364 220436 262144 311744 370728 440872; do
  for op in mul sqr; do s=""; [ $op = sqr ] && s=sqr
   for arm in fused old low; do
    case $arm in fused) e="NK16=0";; old) e="NK16=1";; low) e="NK16=2";; esac
    echo "arm $arm round $round w 8 $(env $e $B $n 8 8 11 $s flat)"
   done
  done
 done
done
