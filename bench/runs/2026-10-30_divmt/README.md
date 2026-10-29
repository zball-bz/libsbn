# Division and radix on teams (2026-10-30)

Owner: "把1,2优化一下，特别是2,优化一下fdiv/div在多线程上的性能" (1: radix's width on 16 ranks at small and mid sizes;
2: fdiv/div on teams). Pinned clock (4.55 GHz), bh's CPU sets (w1 12; w4 12-15; w8 + 8-11; w16 + 0-7), the caller on
CPU 12, under `../2026-10-29_div/pinrun.py` with `PIN_CPUS` = the set, both benchmark locks held. Per call (query +
execute), median of 5 rounds of at least 100 us. No binaries kept.

- `probe.cpp`: `div` (dispatch, forced single and blocks, mul) for 2n/n and 1.7n/0.7n; `parts` (a block's pieces: fp
  inv, fdiv, estimate, mullo, full product, n x n); `ratio` (forced single and blocks over qn/nb 1.25..5, quotient and
  remainder); `tlen` (single and blocks of t = 2, 3, 4, 6; `RATIOS=` overrides the ratios); `blocks` / `fdiv` (one
  method alone, for perf). The `fp` mode (copy width caps and thresholds) ran on a temporary library knob, since removed.
- `radixw.cpp`: sbn4::format / parse (decimal, ASCII) on 4, 8 and 16 ranks of one team, interleaved (radix width cap
  disabled in the library for the measurement).

| file | code state | what |
|---|---|---|
| div1.tsv | before | div: blocks did not scale (1.7n/0.7n 1M: W1 71, W16 60 ms) |
| div2.tsv, parts1/2.tsv | + team residue rings / estimate spectra | |
| div3.tsv | + team_ntt48 (composites' NTT48 products on the team) | blocks 262K W8 11.8 -> 2.8 ms |
| parts3.tsv | + exec_copy (all ranks) | fdiv 1M W16 12.75 -> 10.3 ms, but W16 worse at 65K-262K |
| copycap1.tsv | copy width caps 1/4/8/16 interleaved | 16 ranks: fp inv +6-20 % at 262K-1M vs 8; 4 = 8 |
| copymin1/2.tsv | thresholds 4096..65536 at width 8 | 4096-16384 within 1 %; 8192 kept |
| div4.tsv | + copies capped at 8 ranks from 8192 limbs | 1.7n/0.7n 1M W16 12.3 ms, 2n/n 1M W16 12.0 ms |
| ratio1.tsv | same | blocks at nb 16384 barely scale (PFA ring shapes run serially) |
| ratio2.tsv | + spectrum_query width (rings on shapes the team splits) | nb 4096-16384 blocks 0.57-0.81 on teams; nb 1024 1.04-1.07 (-> residue_team_min 4096) |
| tlen1.tsv, tlen2.tsv | + team copies in div/sqrt/residue, residue_team_min | block counts at nb 16K-524K, qn/nb 0.5..3, W1/W8/W16 -> div_block_long |
| radixw1.tsv | the above, radix cap off | 16 ranks overtake 8: format int ~262K limbs, fraction ~65K, parse 8192 |
