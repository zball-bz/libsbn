B=/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/w8/probe4/ntt48mt
export SBN_PERF_CPUS=2,3,4,5,2,3,4,5 PROBE_HASH=1
for n in 16384 19484 23170 27554 32768 38968 46341 55109 65536 77936 92682 110218 131072 155872 185364 220436 262144 311744 370728 440872 524288 623487 741455 881744 1048576 1246974 1482910 1763488 2097152; do for np in 5 6 7 8 9 10; do for w in 1 8; do for s in "" sqr; do
  a=$(NK16=0 $B $n $np $w 1 $s flat 2>&1 | grep -o 'hash [0-9a-f]*'); b=$(NK16=1 $B $n $np $w 1 $s flat 2>&1 | grep -o 'hash [0-9a-f]*')
  if [ -z "$a" ]; then echo "n $n np $np w $w $s: no candidate"; elif [ "$a" = "$b" ]; then echo "same"; else echo "DIFF n $n np $np w $w $s: $a $b"; fi
done; done; done; done
