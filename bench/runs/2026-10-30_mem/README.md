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
