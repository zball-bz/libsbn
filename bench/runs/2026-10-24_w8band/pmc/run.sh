B=/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/w8/probe3/ntt48mt
run() { tag=$1; shift; for r in 5 45; do env "$@" > /dev/null; done; }
for n in 131072 185364 262144 339959; do
 for cfg in "flat8 8 8 flat" "flat8p 8 8 flat NK15=1" "flat1 8 1 flat" "bai8 8 8 -" "bai8rt 8 8 - NK15=1" "bai8r 8 8 - NK15=2"; do
  set -- $cfg; tag=$1; np=$2; w=$3; kind=$4; knob=$5
  for op in sqr mul; do
   [ $op = mul ] && [ $n != 262144 ] && continue
   k=""; [ "$kind" = flat ] && k=flat
   s=""; [ $op = sqr ] && s=sqr
   for r in 5 45; do
     env $knob perf stat -x, -e cycles,instructions,l2_fill_rsp_src.local_ccx,l2_fill_rsp_src.dram_io_near,l2_fill_rsp_src.all,ls_any_fills_from_sys.dram_io_all -o /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/w8/pmc_${tag}_${op}_${n}_$r.csv $B $n $np $w $r $s $k > /dev/null
   done
  done
 done
done
