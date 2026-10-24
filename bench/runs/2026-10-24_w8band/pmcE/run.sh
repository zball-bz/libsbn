B=/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/w8/probe4/ntt48mt
for n in 262144 370728; do for op in sqr mul; do s=""; [ $op = sqr ] && s=sqr
 for w in 8 1; do for arm in 0 1; do for r in 5 45; do
  NK16=$arm perf stat -x, -e cycles,instructions,l2_fill_rsp_src.local_ccx,l2_fill_rsp_src.dram_io_near,l2_fill_rsp_src.all,ls_any_fills_from_sys.dram_io_all -o /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/w8/pmcE_${n}_${op}_w${w}_k${arm}_$r.csv $B $n 8 $w $r $s flat > /dev/null
 done; done; done
done; done
