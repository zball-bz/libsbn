for round in 1 2 3 4; do for n in 240387 251030 262144 273750 285870 298527 311744 571740 597053 623487; do for op in mul sqr; do s=""; [ $op = sqr ] && s=sqr
for arm in old new; do echo "arm $arm round $round $(SVC_ONLY=1 /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/r2/svc_$arm $n 8 15 $s)"; done; done; done; done
