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

## bh (pinned clock; perfrun-v2 and fpbench v4-fpbench-2)

- v4-1030d: the code before this work (2a724a01, rebuilt in this worktree: the same archive, code bdf43b4cb6db7084, so the
  1030d radix curves are its own); v4-1030e: 060df606 (code dd4f714a03b53870). Specs `specs/`, scripts `run_1030.sh`
  (perfrun; 60 s between runs since the second batch) and `run_fp_1030.sh` (fpbench, 16 then 8 ranks, old and new
  interleaved). Drivers and timers built for the runs and deleted after them (identities in the specs' code).
- Hygiene: six runs had a sibling or the server above the limits (div old W16 twice, divrem old W4, format_fraction new
  W16, parse_fraction new W1 twice); tagged invalid and re-timed by single-mode specs (`*-retime.json`).
- New / old (CROSS, different runs):

| method | mode | 4K-16K | 16K-65K | 65K-131K (fp: 65K-262K) | 131K-262K (fp: 262K-1M) | 262K-623K (fp: 1M-4M) |
|---|---|---|---|---|---|---|
| divrem ratio 2 | W4 / W8 / W16 | 0.69 / 0.60 / 0.59 | 0.53 / 0.41 / 0.42 | 0.45 / 0.33 / 0.34 | 0.40 / 0.27 / 0.28 | 0.41 / 0.30 / 0.31 |
| divrem ratio 3 | W4 / W8 / W16 | 0.65 / 0.55 / 0.55 | 0.49 / 0.38 / 0.38 | 0.42 / 0.31 / 0.31 | 0.35 / 0.23 / 0.25 | 0.37 / 0.27 / 0.28 |
| div ratio 2 | W4 / W8 / W16 | 0.99 / 0.99 / 0.99 | 0.97 / 0.96 / 0.95 | 0.96 / 0.93 / 0.92 | 0.95 / 0.92 / 0.90 | 0.96 / 0.95 / 0.92 |
| div ratio 3 | W4 / W8 / W16 | 0.65 / 0.55 / 0.55 | 0.51 / 0.38 / 0.38 | 0.43 / 0.32 / 0.32 | 0.35 / 0.23 / 0.25 | 0.36 / 0.27 / 0.27 |
| inv, fdiv, fsqrt | hot-w8 / hot-w16 | 0.99-1.01 | 0.97-1.00 | 0.94-0.99 | 0.93-0.98 | 0.92-0.96 |

- W1, long divisors (x 98304..623487, ratios 1.5, 2, 2.5, 3, 4): ratios 3 and 4 0.96-0.98 from 131072 (fewer blocks),
  the others 0.998-1.003 (the same block counts); ratio 1.75 (the 1.38x case of tlen2) is not on bh's grid.
- Speed-up over W1 (new; old in brackets), x 131K-262K: divrem ratio 2 W8 0.21 (0.77), W16 0.22 (0.77); div ratio 2
  W16 0.22 (0.24). W16 equals W8 for division: below k 524288 the fp ops' products are NTT48 Flat on 8 workers on
  16 ranks (the middle product's team route; mulmid alone W16/W8 0.89 at 131K-262K, 0.60 at 262K-623K), Bailey on 16
  from 524288 (fp W16/W8 0.69-0.72 at 1M-4M).
- Radix, new / old: W1 1.00 (parse_fraction 0.95 at 262K-1M digits; parse_int 1.016 at 1-4095 digits, within run-to-run
  noise); W16 format_int 0.85 / 0.83 / 0.90 / 0.74 (4K-16K / 16K-65K / 65K-262K / 262K-1M limbs), format_fraction 0.86 /
  0.98 / 1.00 / 0.86, parse_int (digits) 0.95 / 1.00 / 0.83 / 0.42, parse_fraction 0.82 / 0.68 / 0.51 / 0.32. W16 / W8
  new: format_int 1.00 to 262K, 0.84 above (old 1.18 / 1.19 / 1.07 / 0.89); format_fraction 1.00 / 1.00 / 0.90 / 0.72.
  parse_fraction W16 / W1: 0.51 / 0.33 / 0.23 / 0.21 (old 0.62 / 0.49 / 0.45 / 0.61).
- Smoothness (`curves/`, performance_metrics.py): W1 long divrem ratio 3 adjacent max 0.10 (old 0.11); divrem W16 ratio
  2 adjacent p95 0.16, max 0.29, ripple 0.34 (old 0.31, 0.40, 0.54): the steps at 96785 -> 101070 (PQ16 ring -> NTT48
  ring) and 162K, 185K, 298K, 355K (the NTT48 rings' lengths on a team).

## 继续: W16 against W8 (v4-1030f, f6b70c18, code 6183a22322b984f3)

- `fpw.cpp` (fpw1..5.tsv): fdiv / inv and their products on 8 and 16 ranks of one team, interleaved; the modes ran on a
  temporary library knob (`FPW_PROBE_KNOB`, removed): Bailey's routes on Bailey's stored spectrum (1), on Flat's at 8 ranks
  (3). Below k 262144 the products stay on 8 workers on 16 ranks (W16 = W8 is the product layer's); from 365K the middle
  products are Bailey's and the fp levels lost their stored spectrum (inv W16 1.16-1.25 of W8 at 393K-524K).
- bh: `run_fp_1030f.sh` (inv, fdiv, fsqrt, rsqrt; 16, 8, 4 ranks; 1030e and 1030f interleaved, the 1030e timers rebuilt:
  same archive); `specs/*-v4-1030f-mt.json`. 1030f / 1030e: fp 16K-1M 0.96-0.99, 1M-4M 0.90-0.98 at every width (no band
  above 1.003); inv W16 / W8 at 380K-660K 1.167 -> 1.014. div ratio 2 (one fdiv) 0.97-0.99 at 65K-623K.
- divrem 1030f / 1030e looked +2-3.6 % at 262K-623K across sessions; adjacent A/B (`specs/divrem-v4-1030{e,f}-ab.json`, order
  e f f e, the 1030e driver rebuilt: same archive): 0.989-1.011, i.e. drift. One run (1030e W16 of the second pair) tagged
  invalid (sibling 14-18 %); parse_fraction 1030f W16 re-timed (siblings 10-19 %).

## 台阶吧: the team curves' steps (v4-1030g ea4e7e37+ca91bb55, v4-1030h 20c6f0db)

- `probe.cpp` steps (divrem ratio 2: plan, residue ring, the call and its pieces; steps1/2.tsv), rings (the residue on
  each prime count's NTT48 ring, rings1.tsv), mulw (n x n by sbn4::mul with its route; aligned and unaligned outputs),
  splitab (residue_of on the full against the split ring, splitab1.tsv), resk (the residue kinds forced, resk1.tsv).
- The team fold (ca91bb55, foldab1-3.tsv, reverted 86fed8ee): its probe gain was the unaligned output (std::vector's large
  blocks; the linear plan copied 2n limbs on the caller); bh (aligned) mul/sqr 1030g / 1030f 0.98-1.03 per band.
- bh specs `specs/*-v4-1030{f,g,h}-*.json`, `run_1030.sh`; several W16 runs tagged invalid for siblings above 10 % while the
  host was in use (the 1030g W16 divrem three times; its latest valid run is two hours older than 1030h's).
- Smoothness (`curves/divrem_v4-1030{f,h}_*`, n >= 65536): adjacent p95 W8 0.29 -> 0.08 (ratio 2), 0.22 -> 0.06 (ratio 3);
  W16 0.23 -> 0.15, 0.18 -> 0.10; ripple W8 0.37 -> 0.20, W16 0.32 -> 0.29.
