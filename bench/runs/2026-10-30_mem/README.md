# Memory toward v3, the speed-neutral part (2026-10-30)

Owner: "我突然发现了内存占用上的问题。我们有没有办法将我们的内存占用全面优化到v3的水平？" Answer to the policy question:
"先做不影响速度的". Memory here is a plan's quote (`frame_bytes`, bh's `mem`), which a caller allocates; the library
code is commit eea3f89e (on 69af61b5).

## What changed

1. PQ16 quotes as the engine takes: a square and a stored spectrum's application take one spectrum (16 nfull bytes),
   not two. `pq16_scratch_bytes` / `pq16_cyclic_scratch_bytes` / the team quotes and the team mode query take `one`;
   the product, fold, residue and tuner pass the square. A team forward of a stored spectrum quotes only the rows
   split's share (`pq16_forward_team_scratch_bytes`).
2. Team products of two operands keep the rows split's logical limbs in the second spectrum D: no phase reads D after
   the units' barrier, and the emit writes them after it (squares and stored spectra keep their own take).
3. Buffers whose lives do not overlap share their place:
   - fdiv / fsqrt (Karp-Markstein): H in the products' buffer when y's spectrum runs; Q in A (div) / P (sqrt); the
     products' buffer taken around each application, so the residual's product runs in its place.
   - inv: a PQ16 spectrum level's correction product in A.
   - integer division: blocks Z only around the inverse, P only around the estimate; single Z only around the fdiv.

Every op's peak is now at most its quote (`memaudit.cpp`: each op in a frame of exactly its quote, peak / quote 0.88-1.00;
the slack left is the worst-case branches: divrem 200K-1M 9 %, parse >= 200K 8-10 %, div W4 50K 12 %).

## Quotes before -> after (B per limb, W1; memaudit.cpp, exact)

sqr: the base's quote (bh v4-1024u, unchanged since) -> after; the others: `audit_sqrfix_w1.tsv` (the PQ16 quotes
already fixed, the buffers not yet shared) -> `audit_after_w1.tsv` (W4: `audit_after_w4.tsv`).

| op | 3001 | 12007 | 50021 | 200003 |
|---|---|---|---|---|
| sqr | 138 -> 69 | 132 -> 66 | 126 -> 63 | 71 (NTT48) |
| fdiv | 147 -> 126 | 148 -> 128 | 151 -> 131 | 100 -> 84 |
| fsqrt | 109 -> 97 | 107 -> 95 | 109 -> 97 | 96 -> 84 |
| div (2n / n) | 163 -> 143 | 164 -> 144 | 167 -> 147 | 116 -> 100 |
| divrem (2n / n) | 156 -> 144 | 156 -> 144 | 164 -> 152 | 85 -> 81 |
| sqrtrem | 125 -> 113 | 123 -> 111 | 125 -> 113 | 112 -> 100 |
| format_int | 203 -> 183 | 215 -> 195 | 214 -> 194 | 164 -> 148 |

Teams (W8 mul, B/limb): 1024 503 -> 471, 4096 238 -> 214, 16384 169 -> 149 (the logical limbs in D); team squares
take one spectrum less.

## Speed

`bench/ab/ab.py` (paired random layouts, 5 rounds, pinned 4.55 GHz, CPU 3), arms built from 69af61b5 and the final
tree, request sets from the specs (every 4th point; divrem/div ratios 1.5, 2, 3): mul 1.003 +- 0.005, sqr 1.001 +- 0.002,
div 0.995 +- 0.001, divrem 0.999 +- 0.002, sqrt 0.999 +- 0.004, sqrtrem 1.001 +- 0.003, format_int 1.000 +- 0.003,
format_fraction 1.002 +- 0.002, parse_fraction 1.001 +- 0.003, parse_int 1.017 +- 0.008 in one run (rounds 0.87..1.13)
and 1.008 +- 0.010 on the band again (7 rounds): within the noise; no route family flagged.

A trap on the way: sizing buffers by "does this level hold a stored spectrum" re-ran `inv_spec` / `km_spec_plan` in the
query, and fresh calls plan every time: format_int 664-2435 limbs (its root is an fdiv) +3-10 % in ab.py. Fixed by
planning y's spectrum once per query (`div_quote` / `sqrt_quote` take it) and keeping inv's H for every level.

## bh

Specs `specs/`, `quiet.py` (wait for a quiet host: the desktop shares the CPUs), `retime.py` (perfrun, re-run when the
hygiene rejects a run, the rejected run tagged invalid), `fp_run.py` (fpbench the same way), `run_mem.sh` (the first
attempt: its team runs were all rejected while the desktop was busy). v4-1030i = 69af61b5 rebuilt (code
105f1074a967c135, the source of v4-1030h); v4-1030j = eea3f89e (code 696ff9570d1a1e1f). Drivers and timers deleted
after the runs.

New / base on teams (fresh-w8, CROSS: separate runs, each run's hygiene clean):

| method | | 724-2K | 2K-8K | 8K-32K | 32K-262K |
|---|---|---|---|---|---|
| mul | time | 1.003 | 1.004 | 0.999 | 0.998 |
| mul | memory | 0.927 | 0.899 | 0.927 | 1.000 |
| sqr | time | 1.002 | 0.995 | 0.996 | 0.999 |
| sqr | memory | 0.778 | 0.717 | 0.761 | 1.000 |

divrem (ratio 2, fresh-w8), bands 4K-8K, 8K-32K, 32K-131K, 131K-300K: time 0.989, 1.004, 1.004, 0.989; memory 0.825,
0.803, 0.818, 0.959. fp (fpbench hot, W1), bands 1K-4K .. 1M-4M: inv 0.999-1.010, fdiv 0.991-1.002, fsqrt
0.987-1.002 (fpbench records no memory). W16: see below (needs a desktop at rest: every sibling carries it).

W1 memory, v4-1030j / v3 (main-1008), bands 100-300, ~1K, ~3K, ~12K, ~50K, ~200K, 0.5-1M limbs:

| method | 100-300 | 1K | 3K | 12K | 50K | 200K | 0.5-1M |
|---|---|---|---|---|---|---|---|
| mul | 1.04 | 1.03 | 1.01 | 0.92 | 0.92 | 1.65 | 0.85 |
| sqr | 1.16 | 1.05 | 1.02 | 0.93 | 0.85 | 1.50 | 1.36 |
| divrem (ratio 2) | 0.27 | 1.20 | 1.19 | 1.20 | 1.50 | 0.73 | 1.07 |
| format_int | 1.05 | 0.95 | 0.97 | 1.01 | 1.46 | 1.58 | 1.52 |
| format_fraction | 1.26 | 1.09 | 1.19 | 1.40 | 1.55 | 1.60 | 1.78 |
| parse_int | 0.30 | 0.60 | 0.63 | 0.89 | 0.99 | 0.79 | 0.75 |
| parse_fraction | 0.30 | 0.64 | 0.62 | 0.62 | 0.64 | 0.98 | 0.72 |

## What is left above v3 (not speed-neutral; the owner's decision)

- divrem 1K-50K (1.2-1.5x): b's ring spectrum (~34 B/limb) and Y's spectrum (~30) held over the blocks.
- format 50K+ (1.5-1.8x): the root's fdiv (~130 B/limb at W1) and the powers' stored spectra (~28).
- mul / sqr from ~130K (NTT48 Flat): work 44-57 B/limb, tables 6-8, and a copy for outputs that are not 64-byte
  aligned (16 B/limb, in every quote; malloc's large blocks are 16 bytes past a page). Writing unaligned outputs
  directly needs the emit's streaming stores reworked.
- Teams at small sizes: 32 KiB of staging tiles per rank (fixed chunk), W8 1024 limbs 471 vs W1 138 B/limb.
