for round in 1 2 3; do for n in 131072 185364 262144; do for op in mul sqr; do s=""; [ $op = sqr ] && s=sqr
 for w in 8 1; do for arm in crt nocrt; do k=0; [ $arm = nocrt ] && k=1
  r=15; [ $w = 1 ] && r=5
  echo "arm $arm round $round w $w $(NK16=$k /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/k/pnew/ntt48mt $n 8 $w $r $s flat)"
 done; done; done; done; done
