# MT round 2026-10-22: Claude's measurements

All timings: prepared tables, same-shape repeats, `mtprof` (median of 200 products after 30 warm-ups) under
`probe/pinrun.py` (both benchmark locks, bh freq_pin 4.55 GHz on the set + SMT siblings, PM QoS awake latency,
Tctl <= 50 C at the start). CPU set 12,13,14,15,8,9,10,11 (CCD1; rank 0 = CPU 12 = the caller). Shape ct-16b-M1
(16-bit balanced, radix 1), largest equal operands of the shape. These are diagnostics, not the fresh-call protocol:
acceptance needs full fresh calls (AGENTS.md) and is pending (bench/ops driver with team support).

## P1b: parallel emit (rows mode) and the in-place rows split

Library state: branch mt after bf4262a, archive sha256 6696786e4bea5b24 (mode rule of the commit not yet applied;
the modes below are forced by `MT_MODE`, profile build `-DSBN4_MT_PROFILE`).

`mtmul/sweep-modes.sh` (raw output `mtmul/sweep-modes-1.txt`, table by `mtmul/sweep-modes.py`), times in us:

| N | op | W1 | W2 quarters | W2 shared | W2 rows | W4 shared | W4 rows | W8 shared | W8 rows | rows W8 speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | mul | 19.4 | 13.4 | 13.5 | 16.4 | 11.1 | 13.0 | 10.9 | 11.2 | 1.73x |
| 8192 | sqr | 14.1 | 10.1 | 10.4 | 11.8 | 9.1 | 9.3 | 9.0 | 8.6 | 1.64x |
| 16384 | mul | 40.7 | 27.4 | 26.9 | 28.4 | 20.8 | 19.6 | 19.5 | 17.3 | 2.35x |
| 16384 | sqr | 28.7 | 20.5 | 21.7 | 20.8 | 18.0 | 14.8 | 17.1 | 12.9 | 2.22x |
| 32768 | mul | 97.0 | 55.9 | 57.2 | 53.7 | 40.2 | 33.6 | 34.8 | 25.4 | 3.82x |
| 32768 | sqr | 62.4 | 41.6 | 41.7 | 37.0 | 32.1 | 24.3 | 29.2 | 18.9 | 3.30x |
| 65536 | mul | 196.8 | 119.3 | 161.6 | 105.4 | 77.6 | 61.7 | 64.9 | 42.8 | 4.60x |
| 65536 | sqr | 143.0 | 83.0 | 83.3 | 73.4 | 66.1 | 42.9 | 52.0 | 29.4 | 4.86x |
| 131072 | mul | 422.0 | 245.1 | 246.9 | 227.6 | 161.7 | 124.1 | 125.3 | 76.4 | 5.52x |
| 131072 | sqr | 300.2 | 182.0 | 190.4 | 164.7 | 127.4 | 87.0 | 103.7 | 52.9 | 5.67x |

Before P1b (serial emit on rank 0; shared the best mode): W8 mul 2.11x at 16384, 3.39x at 65536, 3.30x at 131072.

Default mode rule from this table (mt.hpp vx_mt_plan): rows from n 32768 at width 2 and from 16384 at widths 4, 8
(where n % 1024 T == 0); below, quarters at width 2 and shared at 4, 8.

### Row buffers vs in place

The first rows form (c25599e) kept each rank's runs in a private slab (input + stage 0 and the inverse stage 0 there,
the units gathering their sub-blocks from the slabs). With the parallel emit, three variants of the slabs were timed
in one build (profile-only switches, removed again), W8 mul, us:

| N | slabs both ways | inverse in place | forward in place | both in place (kept) |
|---|---|---|---|---|
| 32768 | 30.5 | 28.8 | 25.1 | 25.3 |
| 131072 | 98.5 | 92.8 | 79.0 | 77.2 |

(16384: 16.9 / 17.1 / 16.2 / 17.8, within run-to-run noise.) Both in place is the committed form: no slabs (scratch =
the emit's logical limbs only), no gather copy.

### Where the time goes (W8, rows, phases incl. their barrier, rank 0)

| N | in+st0 | units | istage0 | emit part + barrier | close (rank 0) | whole | W1 phases (in, st0, units, ist0, emit) |
|---|---|---|---|---|---|---|---|
| 8192 | 4.22 | 2.51 | 1.55 | 1.78 | 1.05 | 11.3 | 2.8, 2.3, 10.2, 1.2, 2.7 |
| 131072 | 18.6 | 37.5 | 10.1 | 8.9 | 1.25 | 76.6 | 48.1, 48.6, 242, 25.4, 56.2 |

At 131072 the exchange is the cost: istage0 reads 7/8 of its columns from the unit owners' L2s (10.1 us for 256 KiB,
~25 GB/s per core), the units read 7/8 of their sub-blocks from the column owners. probe/results.txt: 4 concurrent
in-CCD handoffs read 214 GB/s in total; 4 MiB (forward) + 2 MiB (inverse) of spectra at ~215 GB/s is ~24 us, about
what the W8 product spends above W1/8 (76.6 vs 52.7). Overlapping the exchange with compute is the next lever at large
N; at small N the fixed costs (barriers, the serial close, short runs) dominate.

Rejected on the way (no gain within noise, removed): `prefetchw` of each unit's sub-blocks before its forward
transform, `prefetchw` one chunk ahead in the inverse stage 0 (both 0.99-1.03x), and earlier `prefetchw` of the slabs
before the input. A second inverse stage 0 reading the now-local lines (writing a cold private copy, so an upper bound)
took 6.2 us at 131072 vs 11.1 for the first: at least ~5 us of that phase is the exchange.

## Staged rows (L1 set conflicts)

PMU counts of the rows input + stage 0 repeated alone (inbench, n 16384, W8, one operand): IPC 1.35 per rank against
7.0 for the serial input, ~1100 L1 demand misses per rank and repetition for 512 lines of data. A rank's runs sit at
power-of-two strides (eighths 8 KiB apart, quarters 64 KiB): all of them fall into 16 of the 64 L1 sets. Fix: each
rank goes through its runs in chunks of C = 8 tiles; the input of a chunk is decoded into a compact 32 KiB staging
block, stage 0 reads it there and writes the spectra; after the units the inverse stage 0 of a chunk writes the
staging block and the r22 output + pack read it from there (the spectra keep no inverse stage-0 result; the gate's
phase check recomputes it into a copy).

| | in place | staged |
|---|---|---|
| phase 0 alone, n 16384 W8, one operand | 2.88 us | 1.54-1.64 us |
| phase 0 alone, n 131072 W8, one operand | 9.96 us | 7.95 us |
| product n 16384 W8 mul (W1 40.7) | 17.6 us | 13.6 us (2.99x) |
| product n 131072 W8 mul (W1 ~422) | 76.5 us | 72.9-73.3 us |

Rejected variants on top of staging (profile switches, removed): stage 0 in the staging block then each (quarter,
eighth) run copied out in one piece (phase alone 2.17 us, product 131072 85.9 us); `prefetchw` of the next item's
destination lines (2.17 us; 75.8 us); the inverse runs copied in one piece before an in-place inverse stage 0 (product
14.0 / 76.5 us). The remaining gap at small n (1.6 us against 0.64 at the serial per-item rate) is the short runs:
8 tiles = 1 KiB per (quarter, eighth) at n 16384 W8, too short for the hardware prefetchers that carry the serial
pass.

## Chunked rows, staging only for short runs, parallel repairs

Two more changes, then the staging rule:

- Every rank works through its runs in chunks of 8 tiles: input then stage 0 per chunk; inverse stage 0 then the r22
  output + pack per chunk. With the staging block (short runs) or in place in the spectra (long runs).
- P1b repairs in parallel: after the phase-3 barrier every rank chains the transfers of all 32T segments (a compact
  8 KiB array, no 80-byte summaries) and repairs its own segments; rank 0 keeps each front's outgoing carry and the
  caller closes the fronts after the region. Rank 0's serial tail at W8 fell from ~1.0-1.25 us to 0.45-0.56 us of
  repairs on every rank + 0.12-0.17 us of closure.

`mtmul/sweep-staged.sh` (raw `mtmul/sweep-staged-1.txt`, two passes): staged / in place by run length L tiles
(min over passes): L 4-8 0.77-0.81, L 16 0.93-0.99, L 32 1.04-1.05, L 64 1.05-1.09, L 128-256 1.03-1.07 (mul and sqr,
widths 2-8). Rule: staged iff L <= 16. Rows from n 8192 at widths 4 and 8 (n 4096: shared 6.1 us vs rows 6.5 at
W4; W8 has no rows split there), from 32768 at width 2.

Final sweep (`mtmul/sweep-modes-2.txt`), us; rows is the default for every W4/W8 entry and W2 from 32768:

| N | op | W1 | W2 quarters | W2 rows | W4 rows | W8 rows | W8 speedup |
|---|---|---|---|---|---|---|---|
| 8192 | mul | 19.7 | 13.7 | 15.0 | 10.9 | 8.7 | 2.26x |
| 8192 | sqr | 14.3 | 10.3 | 11.1 | 8.2 | 6.7 | 2.13x |
| 16384 | mul | 41.9 | 26.9 | 26.7 | 17.5 | 13.5 | 3.10x |
| 16384 | sqr | 29.6 | 20.7 | 19.6 | 12.9 | 10.0 | 2.96x |
| 32768 | mul | 97.0 | 56.2 | 54.0 | 30.3 | 21.6 | 4.49x |
| 32768 | sqr | 62.2 | 41.2 | 37.6 | 21.8 | 15.7 | 3.96x |
| 65536 | mul | 198.7 | 118.5 | 111.6 | 59.6 | 37.7 | 5.27x |
| 65536 | sqr | 140.0 | 84.7 | 79.1 | 42.8 | 27.0 | 5.19x |
| 131072 | mul | 421.3 | 244.9 | 229.5 | 120.4 | 68.9 | 6.11x |
| 131072 | sqr | 300.4 | 179.0 | 163.2 | 87.0 | 50.0 | 6.01x |

(16384 W2: rows 26.7 vs quarters 26.9, a tie; the rule keeps quarters below 32768.)

## P2, first step: vx radix 3, 5, 7 (classic branch plan, lg n >= 14)

The radix-M input is a PFA butterfly at each point j into M branches; each branch then runs the radix-4 level (its
own pass, `pq16_mem_r22_rng`, new in engine.hpp: `pq16_mem_r22` is that range over all iterations) and stage 0.
Rows mode generalizes: a rank owns the same tile runs in every (branch, quarter, eighth); per chunk it decodes the
input groups of its runs (`vx_input_m`, factored out of `vx_forward`), runs the radix-4 level and stage 0 of every
branch; units are branch 0's 16 mirror units plus 32 cross units {(b, k), (M - b, 31 - k)} per branch pair (the cross
pointwise pairs group gl with n/64 - 1 - gl); the inverse runs stage 0 and the radix-4 level per chunk in place, then
the radix-M output and the pack of M fronts, 32 runs each. Segment summaries, transfers and chains moved into the
frame (32 M per rank). Only 16-bit balanced is admitted at these shapes (7 shapes N 49152-229376); all are in
pq16_team_gate (phase by phase, team products byte-identical; native, checked, asan, tsan).

`mtmul/sweep-radix.sh` (raw `mtmul/sweep-radix-1.txt`), W1 = the serial mul_pq16, us:

| M | N | op | limbs | W1 | W2 | W4 | W8 | W8 speedup |
|---|---|---|---|---|---|---|---|---|
| 3 | 49152 | mul | 12287 | 159.4 | 95.9 | 58.7 | 53.9 | 2.96x |
| 3 | 98304 | mul | 24575 | 333.3 | 189.4 | 102.8 | 67.8 | 4.92x |
| 3 | 196608 | mul | 49151 | 708.7 | 386.2 | 202.9 | 114.8 | 6.17x |
| 5 | 81920 | mul | 20479 | 270.4 | 159.8 | 99.3 | 90.7 | 2.98x |
| 5 | 163840 | mul | 40959 | 592.4 | 328.5 | 172.9 | 110.5 | 5.36x |
| 7 | 114688 | mul | 28671 | 391.6 | 230.6 | 137.5 | 110.5 | 3.54x |
| 7 | 229376 | mul | 57343 | 827.8 | 463.4 | 244.0 | 151.1 | 5.48x |

(sqr: 2.85x, 4.78x, 5.96x, 3.18x, 5.04x, 3.37x, 5.12x.) Branches of 16384 at W8 have runs of L = 8 tiles, in place:
the short-run L1 conflict that staging fixed for M = 1.

### Radix 3, 5, 7 short runs staged

Staging for M > 1 (C = 4 tiles, M x 16 KiB a rank; pointer forms `vx_input_m_to`, `vx_radix_out_at`,
`pq16_r22_item` with the passes' operations). `mtmul/sweep-radix-staged.sh` (raw `-1.txt`, two passes): staged / in
place 0.72-0.80 at L 8, 0.99-1.07 at L 16, 1.07-1.17 at L 32-64. Rule: M > 1 staged iff L <= 8.

Final (`mtmul/sweep-radix-2.txt`), W8 speedup over the serial product: M3 N 49152 4.20x (mul) / 4.07x (sqr), 98304
4.78 / 4.69, 196608 5.97 / 5.98; M5 81920 4.53 / 4.27, 163840 5.18 / 4.96; M7 114688 4.80 / 4.52, 229376 5.39 / 5.32.
(M3 49152 W2 read 106.4 us here against 95.8-96.1 in the staged sweep, same code path: run-to-run spread at W2 to be
checked with ab.py.)

## Segments packed straight into the product

A segment that lies wholly inside the product is packed into it directly (its summary read from there); only the
segments that reach past the product (the tail window) go through the logical limbs and the store. W8, before ->
after (`sweep-modes-3.txt`, `sweep-radix-3.txt` against `-2`): M1 mul 8192 8.7 -> 8.6, 16384 13.5 -> 13.3, 32768
21.6 -> 21.4, 65536 37.7 -> 37.1, 131072 68.9 -> 68.0 us; sqr 6.7 -> 6.5, 10.0, 15.7 -> 15.1, 27.0 -> 26.0, 50.0 ->
48.8; radix 3/5/7 between -10 % (M3 98304 sqr) and +4 % (M7 229376 sqr), mostly within the +-2-4 % spread of
single passes. Kept: less memory traffic, same code paths otherwise.

Fixed costs at small n (N 8192 W8, 8.6 us; W1 19.5 = ideal 2.4): fork 0.2, per phase work 2.0-2.2 us against 0.5-1.3
ideal (32 segments of 32 points per rank in phase 3; 1 KiB runs in phase 0), barrier waits ~1.2, repairs 0.45, join
0.15.

## Repairs read one transfer per segment

Every rank used to chain the transfers of all F R T segments (radix 7 at W8: 1792 x 32 B = 57 KiB read from the
other ranks, by every rank). A segment whose high words are not all ones passes a constant carry, so the carry into
a segment comes from its nearest such predecessor (nearly always the one before it) forward. Tail (repairs) at W8,
before -> after: M1 8192 0.37 -> 0.15 us, 32768 0.45 -> 0.15, M3 196608 1.40 -> 0.41, M7 114688 2.9 -> 0.8; whole
products 8192 8.2 -> 7.9 us (2.47x of W1), M7 114688 87.4 -> 82.9 us. (A predicted branch past constant transfers in
the old full chain changed nothing: the reads were the cost, not the dependency.)

## Chunk length, and the serial baseline in the profiles

`mtmul/sweep-chunk.sh` (raw `sweep-chunk-1.txt`): in-place chunks of 16-32 tiles help M = 1 with long runs (L 256 /
128 at C 32: W2 227.9 -> 218.0 us, W4 120.0 -> 115.2 at N 131072; L 64 best at C 16) and hurt radix 3-7 at width 8 (M5
163840 C 16: 108.4 -> 128.7 us; M7 229376: 151.9 -> 177.2): their chunk spans M branches. Rule: M = 1 in place C = 32
from L 128, 16 at L 64, else 8; radix 3-7 C = 8 (staged 4). C = 4 for radix 3-7 in place: same at W8, +8-9 % on one
rank.

mtprof now prints the serial product's phases (profile-only stamps in vx_multiply) and runs radix 3-7 rows on one
rank too. One-rank rows against the serial product: M7 114688 450 vs 402 us, M3 49152 179 vs 158 us (M1 131072: 425
vs 412): beside the pointwise (same) the rows path spends ~14 % more for radix 3-7, mostly in phase 3 (inverse
stage 0 + radix-4 level + output per chunk against the serial per-branch passes).

Final radix 3-7 table against the serial product (`sweep-radix-4.txt`, table by `sweep-radix.py`), W8: M3 49152 4.40x
(mul) / 4.22x (sqr), 98304 5.04 / 4.78, 196608 6.28 / 6.1 (sqr re-timed three times: 82.3-82.6 us; the sweep's 104.3
was a one-off), M5 81920 4.50 / 4.53, 163840 5.43 / 5.39, M7 114688 4.84 / 4.84, 229376 5.55 / 5.09. M1
(`sweep-modes-4.txt`, W1 = the one-rank phases, within ~3 % of the serial product): 8192 2.48x / 2.37x, 16384 3.11 /
2.98, 32768 4.75 / 4.24, 65536 5.40 / 5.41, 131072 6.36 / 6.18.

## Radix 3-7 phase 3: split and a rejected fusion

Profile-only split of phase 3 (M7 114688, one rank): the inverse stage 0 + radix-4 level of the chunks 40.2 us, the
radix-M output + pack 64.8 us (the serial product: whole inverse 49.9 us, emit 60.7 us), so the rows overhead sits in
the two strided levels. Fusing the inverse radix-4 level into the output (per eighth and 4 tiles: every branch's four
quarters through the iterations into an L1 block, then the radix-M output of the 4 quarters) cut those levels to
22.2 us but raised the output to 95.4 us; W8 83 -> 89.9 us (M7 114688), 113 -> 116.9 us (M3 196608). Reverted.

## Full-width check

The gate's teams stop at its 4 CPUs (W2, W4). `verify/mtverify.cpp` runs every split shape (radix 1 N 4096-131072,
radix 3/5/7 classic; mul, sqr, an unequal pair, the minus ring; random and all-ones operands) at W2, W4 and W8 on
CCD1 against mul_pq16 / mul_pq16_cyclic (library 709f270, archive 4057e6bce9690100): 351 team products and 234 team
rings, 0 mismatches (`pinrun.py --cpus 12,13,14,15,8,9,10,11 -- mtverify 12,13,14,15,8,9,10,11 3`).

## Team runtime v3 (mt 7444cf1, `teambench/results-v3.txt`)

Codex M1 found the extra FUTEX_WAKE calls when idle parked ranks exist; looking there turned up a false share. The
controller's region counter (`team::epoch`) shared its line with spin_ticks / park_ticks / mwaitx / barrier_kind,
which every waiting worker rereads in its loop and every rank reads in every barrier: each `++epoch` sent the line to
all of them again. Its own line: empty region w8 215 -> 126 ns (w4 144 -> 96, w2 120 -> 90), a region after 5-20 us
of caller work 290 -> 200 ns. Placement mattered: a line inserted ahead of the flags moved every flag by 64 bytes and
the central barrier w8 went 180 -> 240 ns (central_arrive left its 128-byte pair with mail[0] for the parked line);
epoch at the class end: hot 135-141 ns; kept: parked mask + futex word on the read-mostly first line (written only
when a worker parks or is woken), epoch on the second line, every flag at its old offset (hot 126, central 184).

Parked workers now wait on one futex word with their rank's bit; a region wakes only its parked ranks with one
FUTEX_WAKE_BITSET (old: one FUTEX_WAKE per rank whenever any worker was parked). Parked w8: 5.7-6.0 -> 5.4-5.6 us
(the rest is the CPUs' own wake under QoS 100 us, C2 allowed). `team_wake(t, w)` starts that wake ahead: >= 5 us
ahead, the region is 460 ns. Half-width regions with the other half parked: 310 vs 330 ns (the old extra calls
overlapped the workers' own wake in an empty region).

## Plan-layer prototype (branch mt-plan, `plan/results.txt`)

`plan::mul_team` threads `team_use{team, width}` through mul_routed, mul_folded, mullo and mullo_by. First cut
(f27dc22 before the substitution): the fold band rose only where the mullo's product had a split; `planteam lo` showed
the mullo's top product routed to PFA / 16-bit unsigned shapes (65536: k 16384 full product on N65536 r1 b16u;
68438: N98304 r3 b16u), serial at any width. Substitution (from width 4): a route whose W1 shape has no split takes a
splitting shape. f27dc22 took the smallest 16-bit balanced CT, which doubles the shape at powers of two (only 16u
holds 2^k limbs); 4548c58 prices every wide-codec CT family (16 bal; 17-19 u and bal; 20 bal; radix 1/3/5/7; branch
doubled at most twice to a split) by native_cost: 2048 -> N8192 b17u, 4096 -> N16384 b17u, 8192 -> N32768 b17.
Diagnostic W8 (f27dc22): fold band 25268-71468 4.2-4.6x (M1 driver composition 1.97-3.3x), powers of two 1.5-3.4x.

The classic engine still carries v3's `_w` team paths (sbn_parallel_for / sbn_run_tasks, stubbed serial in v4):
per-stage fork/join, serial input for PFA, serial final inverse stage + emit, 4-8 chunk tasks at n 16384. Not wired:
at W8 it would cap near 3x and the CT substitutes already reach that.

## After Codex M2: small sub-products, cheaper substitutes, the repair walk back, the tail check

Codex M2 (f27dc22): cap 8 continuous T8 everywhere; 71468 limbs 4.27x, 0.46x the M1 driver composition; small folds
4-8 % behind the composition (mullo k ~ 460-530 limbs: their products of ~1000 on the team, one more region).
Then (diagnostics in `plan/results.txt`):
- below an + bn = 1536 a product stays on the caller (2543 limbs W8 16.0 -> 13.4 us; 3072 loses at 9329 and 71468);
- pq16_team_shape prices every splitting wide-codec CT family by native_cost (powers of two no longer double the
  shape: 2048 -> N8192 b17u) and only the families that can split at that size (0.6-1.0 -> 0.12-0.29 us a call);
  width 2 takes a substitute within 1.3x of the W1 shape's modelled cost (1.25-1.56x where it applies);
- the repair's walk back (b69b5b3 / mt 7527b9c): past the product the balanced codec's segments are all ones, every
  transfer has a threshold and each rank walked to the run's start from each of its segments, quadratic in a front's
  segments (256 at W8 radix 3-7): mtprof MT_RADIX=3 MT_AN=8500 N 49152 repairs 10.6-11.2 us a rank. The walk now stops
  at the rank's previous segment, whose carry it knows: M3 N49152 W8 by operand length 37.6-50.4 -> 38.8-42.7 us;
- the close's scan of front F past the product (up to a front of limbs, serial, lines the ranks just wrote) moved into
  each rank's repair (11e338a; the close rescans when a carry reaches the tail or a rank saw a nonzero limb): M3 8500
  42.9 -> 41.3 us.

Small sizes: mtprof MT_BITS=17 MT_UNSIGNED=1 MT_AN=2048 N 8192 (the 2048-limb substitute) W8 8.4 us against 19.6
serial; each phase takes ~2.2 us a rank at W4 and W8 alike (input + stage 0 per rank: W2 2.1-2.4, W4 2.4-3.0, W8
2.0-2.5 us; one rank's share at W8 is ~0.6 us of compute). Each phase hands the spectra (256 KB) to other ranks, about
3600 lines at W8, ~100 GB/s against the ~215 GB/s CCD handoff measured at night: the exchange, not the team runtime
(region + 3 barriers ~0.7 us), bounds the small sizes. Row slabs + gather and prefetching were measured at night and
rejected.
