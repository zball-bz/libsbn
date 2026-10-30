# Memory toward v3, the speed-neutral part (2026-10-30 .. 31)

Owner: "我突然发现了内存占用上的问题。我们有没有办法将我们的内存占用全面优化到v3的水平？" Answer to the policy question:
"先做不影响速度的". Memory here is a plan's quote (`frame_bytes`, bh's `mem`), which a caller allocates. Library code:
eea3f89e, ac726c32, 89904b7a, 3a74f95e on 69af61b5 (bh v4-1031a, code c1b7a2f92366e718; the base rebuilt is v4-1030i,
code 105f1074a967c135).

## What is kept

1. PQ16 quotes as the engine takes: a square and a stored spectrum's application take one spectrum (16 nfull bytes),
   not two (`pq16_scratch_bytes` / `pq16_cyclic_scratch_bytes` / the team quotes and the team mode query take `one`;
   the product, fold, residue and tuner pass the square). A team forward of a stored spectrum quotes only the rows
   split's share (`pq16_forward_team_scratch_bytes`).
2. Buffers whose lives do not overlap share their place: fdiv / fsqrt (H in the products' buffer when y's spectrum
   runs; Q in A / P; the products' buffer taken around each application, so the residual's product runs in its place;
   y's spectrum planned once per query), inv (a PQ16 spectrum level's correction product in A), integer division (Z
   only around the inverse / the fdiv).

## What was tried and taken back (speed)

- Planning y's spectrum a second time to size the buffers: fresh calls plan every time, format_int 664-2435 limbs
  (its root is an fdiv) +3-10 % in ab.py. Now planned once per query; inv keeps H for every level.
- Division blocks' P (2s + 6 limbs) only around the estimate, on top of the ring's hold: same plans, but W16 divrem
  2n / n +8-10 % at 98K-135K, +2-6 % at 135K-230K (3 runs each, base / base within 0.5 %; probe 110218: 1.49 vs 1.41
  ms). P is back in its place (ac726c32).
- The team's logical limbs in the dead second spectrum D: W16 parse_int +4-9 % in clusters at 12K-50K. Taken back
  (89904b7a).
- The exact application quote moved the radix format tree's part frames: W16 format_fraction +5-9 % at 100K-210K. The
  quote stays exact; format's `middle_bytes` holds an application at the full product's quote, so its parts stay put
  (3a74f95e). Attributed by a probe on 16 ranks with variants (each change reverted alone and together).

Lesson: a change that moves big takes can cost 5-10 % in bands on 16 ranks while W1 and W8 stay neutral; check W16.

## Quotes, true base -> final (B per limb; `memaudit.cpp`: each op in a frame of exactly its quote)

`audit_base_w1/w4.tsv` (the base archive) and `audit_final_w1/w4.tsv`. W1:

| op | 1000 | 3001 | 12007 | 50021 | 200003 | 1000003 |
|---|---|---|---|---|---|---|
| sqr | 109 -> 60 | 135 -> 69 | 132 -> 66 | 126 -> 63 | 71 | 69 |
| inv | 150 -> 109 | 140 -> 99 | 136 -> 95 | 139 -> 99 | 80 | 81 |
| fsqrt | 131 -> 93 | 128 -> 97 | 140 -> 95 | 135 -> 97 | 96 -> 84 | 100 -> 85 |
| sqrtrem | 147 -> 109 | 144 -> 113 | 156 -> 111 | 151 -> 113 | 112 -> 100 | 116 -> 101 |
| div (2n / n) | 184 -> 135 | 165 -> 143 | 178 -> 144 | 208 -> 147 | 117 -> 100 | 116 -> 101 |
| divrem (2n / n) | 188 -> 155 | 189 -> 152 | 189 -> 152 | 200 -> 160 | 85 -> 81 | 90 -> 86 |
| fdiv | 117 -> 109 | 147 -> 126 | 148 -> 128 | 151 -> 131 | 101 -> 84 | 100 -> 85 |
| format_int | 179 -> 171 | 203 -> 183 | 215 -> 195 | 214 -> 194 | 165 -> 148 | 141 -> 126 |

mul n x n/3 (blocked, stored spectra) 12007: 69 -> 48. W4: sqr 0.59-0.82, inv / fsqrt 0.70-0.79, divrem 0.82-0.85,
sqrtrem 0.71-0.94, parse 0.93-0.99. mul, mulmid, rsqrt, parse (W1) unchanged.

## Speed (final against the base)

- `bench/ab/ab.py` (paired random layouts, 5 rounds, pinned 4.55 GHz, CPU 3; arms mem-base-* / mem-fin3-*): mul 0.995,
  sqr 1.000, div 1.001, divrem 1.000, sqrt 1.001, sqrtrem 1.000, format_fraction 0.998, format_int 0.997,
  parse_fraction 0.994, parse_int 0.993; no route family flagged, no size band beyond 2 %.
- bh (CROSS, every run's hygiene clean; the rejected ones tagged invalid and re-timed by `retime.py` / `fp_run.py`
  after `quiet.py`):

| method | mode | time | memory |
|---|---|---|---|
| mul / sqr | fresh-w8 | 0.994-1.002 / 0.992-1.004 | 1.00 / 0.72-0.78 (to 32K) |
| mul / sqr | fresh-w16 | 0.996-1.000 / 0.996-1.002 | 1.00 / 0.65-0.78 (to 32K) |
| divrem 2n / n | fresh-w8 | 0.991-1.001 | 0.83-0.85 (to 131K), 0.96 |
| divrem 2n / n | fresh-w16 | 0.991-1.008 (against 4 base runs) | 0.83-0.85, 0.97 |
| format_int | fresh-w16 | 0.989-1.002 | 0.91-0.93 |
| format_fraction | fresh-w16 | 0.998-1.000 | 1.00 |
| parse_int | fresh-w16 | 0.997-1.004 | 1.00, 0.95 above 262K |
| parse_fraction | fresh-w16 | 0.995-0.999 | 0.89-0.99 |
| inv / fdiv / fsqrt | hot (W1) | 0.988-0.999 / 0.983-1.000 / 0.981-1.002 | (fpbench records none) |
| inv / fdiv / fsqrt | hot-w16 | 0.991-0.998 / 0.997-1.013 / 0.979-1.014 | |

## Files

`memaudit.cpp` and its outputs; specs `specs/` (v4-1030i base, v4-1030j / v4-1030k the intermediate states, v4-1031a
final); `quiet.py` (wait for a quiet host: the desktop shares the CPUs; QUIET_N windows, W16 without a time limit),
`retime.py` (perfrun, re-run when the hygiene rejects a run), `fp_run.py` (fpbench the same way), `run_mem.sh` (the
first attempt: its team runs were rejected while the desktop was busy). Drivers, timers and probes were built in the
scratchpad and deleted after the runs.

## What is left above v3 (memory for speed; the owner's decision)

W1 memory, v4-1031a / v3 (main-1008), bands 100-300, ~1K, ~3K, ~12K, ~50K, ~200K, 0.5-1M limbs:

| method | 100-300 | 1K | 3K | 12K | 50K | 200K | 0.5-1M |
|---|---|---|---|---|---|---|---|
| mul | 1.04 | 1.03 | 1.01 | 0.92 | 0.92 | 1.65 | 0.85 |
| sqr | 1.16 | 1.05 | 1.02 | 0.93 | 0.85 | 1.50 | 1.36 |
| divrem (ratio 2) | 0.27 | 1.23 | 1.26 | 1.27 | 1.58 | 0.73 | 1.07 |
| format_int | 1.05 | 0.95 | 0.97 | 1.01 | 1.46 | 1.58 | 1.52 |
| format_fraction | 1.26 | 1.09 | 1.19 | 1.40 | 1.55 | 1.60 | 1.78 |
| parse_int | 0.30 | 0.60 | 0.63 | 0.89 | 0.99 | 0.79 | 0.75 |
| parse_fraction | 0.30 | 0.64 | 0.65 | 0.65 | 0.66 | 0.99 | 0.72 |

- divrem: b's ring spectrum (~34 B/limb) and Y's spectrum (~30) held over the blocks.
- format: the root's fdiv (~130 B/limb at W1) and the powers' stored spectra (~28).
- mul / sqr from ~130K (NTT48 Flat): work 44-57 B/limb, tables 6-8, and a copy for outputs that are not 64-byte
  aligned (16 B/limb in every quote; malloc's large blocks are 16 bytes past a page). Writing unaligned outputs
  directly needs the emit's streaming stores reworked.
- Teams at small sizes: 32 KiB of staging tiles per rank (fixed chunk), W8 1024 limbs about 470 vs W1 138 B/limb.

## Survey: duplicated data and buffers past their lives (2026-10-31, owner: "总体看看有没有因为重复保存或者生存周期失效导致浪费的情况")

`memtrace.cpp` with a library built from `frame_trace.patch` (every take records its call site; at each op's peak the
live takes are listed): `peaks.txt` (W1 3001, 50021, 1000003; W4 12007, 200003). B per limb at W1 50021 unless noted.

Buffers held but not (yet or any more) in use at the peak:

| where | what | B/limb | ops |
|---|---|---|---|
| fp sqrt (`sqrt_run`) | S0, P, W taken before the inverse root, used only after it; the peak is inside the inverse root | 16 | fsqrt, sqrtrem (W1 peak) |
| rsqrt Halley level | Q, C, PF, H taken with the ladder, first written after the level's middle product (the peak); S, XA dead after it | 24 (rsqrt), 12 inside fsqrt | rsqrt, fsqrt, sqrtrem |
| integer div / sqrt single | Qe taken before the fp division / root (a grid copy of Z made after it) | 8 | div, sqrtrem (single) |
| format root | Y (the root's L limbs) taken before the root; z (the fdiv's result) copied into it | 8 | format_int |
| inv | H sized for every level, unused by stored-spectrum levels (all of them at these sizes) | 4 | inv (and fdiv / divrem through it) |
| fdiv / fsqrt with y's spectrum | Y dead after its forward unless a linear application folds | 4 | fdiv, fsqrt, format |
| divrem blocks | P (the estimate) dead during the residue step (scoping it moved the W16 layout: taken back) | 8 | divrem |

The same data in two places:

| where | what | B/limb | ops |
|---|---|---|---|
| middle product, PQ16 ring | the whole ring's result R / V, of which only the window is kept (copied out) | 8-16 | mulmid, fdiv, inv, rsqrt, fsqrt, format, sqrt |
| middle product, fold | x = a mod M, a folded copy of the long operand | 8-16 | the same |
| fdiv / inv / rsqrt | A = [b_K, 0], XA = [x_K, 0^(n+2)]: copies of the input's window with zero limbs, folded again into x | 8-11 | fdiv, inv, rsqrt, fsqrt, format, divrem |
| NTT48 product | a copy for outputs that are not 64-byte aligned (in every quote) | 16 (>= 130K) | mul, sqr, mulmid, divrem |
| divrem residue | X = W mod ring and the product P, then X - P | 9 | divrem |
| divrem split ring | vf = b mod ring, held over all blocks | 7.5 (W4 200K) | divrem |
| fp result -> grid | the fp quotient in A, copied to z, copied to Qe / Y | 8 per copy | div, sqrtrem, format |

Not waste: parse's z (added at an offset that overlaps the low part), P(F) in the format root (not one of the tree's
powers), stored spectra and powers held for later uses (memory for speed), team fork parts (concurrent).

## Doing both (2026-10-31, owner: "把这两种都试着做掉吧")

Library 55914ae3 (lifetimes), ad18b519 (duplicates), 89e548dd (NTT48 output), fab1c027 and efd1c1be (fixes, below)
on 3a74f95e; bh v4-1031b (fab1c027, code 4962304d635513eb) and v4-1031c (efd1c1be, code 587133ca0f48fd17: divrem,
div, sqrtrem, the methods whose code efd1c1be changed). All gates pass, TSAN clean on the team, division and radix
gates.

Buffers taken when they start to live (55914ae3):
- fdiv / fsqrt: only Y before the reciprocal / inverse root, the rest after it; the quote is two phases (`add_after`:
  the later phase within what the first leaves, insufficient when it alone exceeds the limit).
- rsqrt: Y, F and one work area whose parts follow each level's phases (Halley's C, Q, PF, H in the places of the
  buffers its middle product no longer needs).
- inv: H only around a level's high product (stored-spectrum levels take none).
- div / sqrt single method, format_int's root: the fp result written where the integer result goes and zero-filled
  above it (no z, no grid copy).

The same data in two places (ad18b519):
- A middle product may overwrite a spare: the caller's own copy of the long operand ([b_K, 0], [x_K, 0^(n+2)], S
  zero-extended), two limbs longer. The fold's folded operand and the NTT48 ring's result go there
  (`mulmid_query / execute / fresh` spare). Used by fp mul's middle method, inv, fdiv, rsqrt, km_root and stored
  spectra's middle uses.
- A direct PQ16 ring writes its result into its scratch's dead second spectrum (`pq16_cyclic_out_in_scratch`; CT and
  wide-codec shapes).
- Division blocks: the residue product in the spent window W (taken back in efd1c1be: W16, below).

NTT48 output (89e548dd): every store into r already handled any alignment, so outputs that are not 64-byte aligned
(malloc's large blocks start 16 bytes past a page) are written directly; the copy and its an + bn limbs left every
NTT48 quote. Same plans at W1 / W8 / W16 (checked with a plan dump). Unaligned outputs timed directly (probe
`mulalign.cpp`, pinned clock, ABBA): before, the copy cost W1 +1-5 % from 262K limbs, W8 +10-30 %; now unaligned =
aligned within noise.

Quotes (B per limb, `audit_both_w1.tsv` / `_w4.tsv`; v4-1031a -> v4-1031b / c (efd1c1be), one number where unchanged), W1:

| op | 1000 | 3001 | 12007 | 50021 | 200003 | 1000003 |
|---|---|---|---|---|---|---|
| mul | 109 | 135 | 132 | 126 | 81 -> 65 | 77 -> 61 |
| sqr | 60 | 69 | 66 | 63 | 71 -> 55 | 68 -> 52 |
| mulmid | 158 | 151 -> 135 | 148 | 158 -> 143 | 73 | 85 |
| divrem | 155 | 152 | 152 | 160 | 81 | 86 -> 83 |
| div | 135 | 143 -> 126 | 144 -> 136 | 147 | 100 -> 92 | 101 -> 93 |
| sqrtrem | 109 -> 101 | 113 -> 96 | 111 -> 103 | 113 -> 99 | 100 -> 92 | 101 -> 93 |
| inv | 109 -> 105 | 99 -> 95 | 95 -> 91 | 99 -> 80 | 80 -> 76 | 81 -> 77 |
| fdiv | 109 | 126 -> 118 | 128 | 131 -> 115 | 84 | 85 |
| fsqrt | 93 | 97 -> 88 | 95 | 97 -> 91 | 84 | 85 |
| rsqrt | 170 -> 133 | 150 -> 126 | 147 -> 123 | 154 -> 108 | 92 -> 68 | 89 -> 65 |
| format_int | 171 -> 163 | 183 -> 166 | 195 -> 187 | 194 -> 170 | 148 -> 140 | 126 -> 118 |
| parse | 63 | 64 | 82 | 98 | 84 -> 77 | 57 -> 51 |

Against the true base (v4-1030i), W1: sqr 0.50-0.77, inv 0.57-0.95, sqrtrem 0.66-0.82, fsqrt 0.68-0.88, rsqrt
0.71-0.84, div 0.71-0.80, divrem 0.80-0.95, fdiv 0.76-0.93, mul 0.79-1.00, format 0.79-0.91, mulmid 0.89-1.00, parse
0.90-1.00. W4: the same direction (`audit_both_w4.tsv`; teams' quotes 0.59-1.00 of the base).

Speed, W1 (`bench/ab/ab.py`, paired random layouts, 5 rounds, pinned 4.55 GHz, CPU 3; arms mem-fin3-* = v4-1031a
against mem-t3-* / mem-t4-radix): mul 0.994, sqr 0.994, div 0.994, divrem 0.995, sqrt 0.996, sqrtrem 0.994, mulmid
0.997 (bn 65 .. 1.2M, set `req_mulmid` on a quarter-octave grid), format_int 0.995, format_fraction 0.998,
parse_int 1.003, parse_fraction 1.001; no route family flagged, no size band beyond 2.3 % (format_int 1025-2048
0.977: faster). The first radix arm (89e548dd) had format_int at 1.012, +3.5 / +4.7 / +2.2 % at 513-1024 / 1025-2048
/ 2049-4096 limbs (+10 % at 1448): `root_room` called `int_root_of`, which queries the fp division for every operand
pair, so the query and the run planned the root a second time (the trap from 2026-10-30: queries must not plan
more). fab1c027 gives the room and the run the sizes alone (`int_root_of(t, rule, false)`); the run no longer
re-plans the root at all.


bh (CROSS against v4-1031a, every run's hygiene clean; a rejected run tagged invalid and re-timed by `retime.py`,
`run_both.sh` / `run_divfix.sh`). Time = band geomeans, memory = bh's `mem` (the quote):

| method | mode | time | memory |
|---|---|---|---|
| mul / sqr | fresh | 1.001-1.004 / 0.998-1.004 | 1.00 to 65K, 0.78-0.79 / 0.76 above |
| mul / sqr | fresh-w8 | 0.998-1.003 / 0.993-1.003 | 1.00 to 8K, 0.92 to 65K, 0.87 above |
| mul / sqr | fresh-w16 | 0.995-1.004 / 0.996-1.000 | 1.00 to 8K, 0.92 / 0.95 to 65K, 0.87 / 0.84 above |
| divrem 2n / n (v4-1031c) | fresh / -w8 / -w16 | 0.992-1.002 / 0.998-1.005 / 0.999-1.003 | 1.00, 0.95-0.98 above 65K |
| div (v4-1031c) | fresh | 0.993-0.998 | 0.90-0.99 |
| sqrtrem (v4-1031c) | fresh | 0.994-0.998 | 0.83-0.90 |
| format_int | fresh / -w16 | 0.990-1.000 / 0.977-0.995 | 0.91-0.97 / 0.93-0.96 |
| format_fraction | fresh / -w16 | 0.999-1.002 / 0.999-1.004 | 1.00, 0.89-0.94 above 65K / 0.96-0.99 |
| parse_int | fresh / -w16 | 0.997-1.001 / 1.000-1.005 | 1.00, 0.89 above 262K / 1.00 |
| parse_fraction | fresh / -w16 | 0.998-1.007 / 0.990-1.000 | 0.93-0.99 / 0.97-1.00 |
| inv / fdiv / fsqrt | hot | 0.999-1.006 / 0.999-1.006 / 0.998-1.004 | (fpbench records none) |
| inv / fdiv / fsqrt | hot-w16 | 1.000-1.003 / 0.983-1.007 / 0.980-1.005 | |

Taken back on 16 ranks (the lesson again): v4-1031b had divrem 2n / n fresh-w16 at 1.031 in 65K-262K (points +7-8 %
at 110K, 170K, 194K), W1 and W8 neutral. A 16-rank probe (`remprobe`, ABBA, after 24 quiet windows, plans identical
but the quote) reproduced it (+7.2 % at 110218, +5.8 % at 169979, +2.5-4 % at 135K-230K) and a variant with only
the division blocks' residue spare reverted gave 0.989-0.998 of v4-1031a: efd1c1be takes it back (residue.cpp as in
v4-1031a). v4-1031c: fresh-w16 65K-262K 1.002.

What is left above v3 (W1 memory, v4-1031b / c over main-1008, bands 100-300, ~1K, ~3K, ~12K, ~50K, ~200K, 0.5-1M;
the table above for v4-1031a):

| method | 100-300 | 1K | 3K | 12K | 50K | 200K | 0.5-1M |
|---|---|---|---|---|---|---|---|
| mul | 1.04 | 0.93 | 0.97 | 0.92 | 0.92 | 1.31 | 0.66 |
| sqr | 1.16 | 0.96 | 1.01 | 0.92 | 0.85 | 1.15 | 1.03 |
| divrem (ratio 2) | 0.27 | 1.26 | 1.26 | 1.27 | 1.58 | 0.69 | 1.03 |
| format_int | 1.01 | 0.90 | 0.86 | 0.94 | 1.32 | 1.49 | 1.42 |
| format_fraction | 1.26 | 1.13 | 1.21 | 1.40 | 1.55 | 1.45 | 1.58 |
| parse_int | 0.30 | 0.63 | 0.68 | 0.89 | 0.99 | 0.72 | 0.67 |
| parse_fraction | 0.29 | 0.66 | 0.63 | 0.62 | 0.64 | 0.92 | 0.67 |

Not done from the survey: the division blocks' estimate P and residue product (both cost W16; memory for speed
now), divrem's split ring holding b mod ring over the blocks (7.5 B/limb at W4 200K), Y after its forward in fdiv /
fsqrt with y's spectrum (4), and the zero-padded window copies A / XA themselves (now the middle products' spares,
so they replace the ring's own buffer rather than add to it). divrem and format above 50K stay above v3 for the
held spectra (b's ring, Y's, the powers'), which is memory for speed.

Tools added: `mulalign.cpp` (aligned / unaligned outputs), `req_mulmid.tsv` (ab.py mulmid set to bn 1.2M: the driver's
600 s per process ends before 2.1M), `run_both.sh`, `run_divfix.sh`, specs v4-1031b / v4-1031c. The 16-rank probe ran
directly under both locks after `QUIET_N=24 quiet.py` (`ab.py pinned` refuses 16 physical cores: no housekeeping
CPU outside them).
