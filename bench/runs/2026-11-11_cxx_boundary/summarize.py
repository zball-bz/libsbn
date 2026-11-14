#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""R3 tables from the A/B runs (ab_run.py's raw outputs a_NN.txt, b_NN.txt per round; README.md here).

  summarize.py scope DIR1 DIR2   A: per operation and n, without a scope / in a scope (each round's ratio in one process,
                                 the median over rounds) for the old library (arm a) and the new one (arm b), and new / old
                                 without a scope; both runs side by side
  summarize.py ball DIR1 DIR2    B, C: per operation, k and inputs the ns of each form (old -> new, medians over the rounds
                                 of both runs) and new / old (each run's median of per-round ratios)
  summarize.py r3b DIR...        R3b (§12): the same for r3b_ab.cpp's forms (proc, fresh, newval, oper), any number of runs
"""
import statistics
import sys
from pathlib import Path


def rounds(d, arm):
    out = []
    for f in sorted(Path(d).glob(f'{arm}_*.txt')):
        m = {}
        for line in f.read_text().splitlines():
            case, ns = line.split('\t')
            m[case] = float(ns)
        out.append(m)
    return out


def med(xs):
    return statistics.median(xs)


def scope(dirs):
    runs = [(rounds(d, 'a'), rounds(d, 'b')) for d in dirs]
    cases = [c for c in runs[0][0][0] if c.endswith(' free')]
    print('| op | n | old free / scope | new free / scope | new / old (free) | new / old (scope) |')
    print('|---|---|---|---|---|---|')
    for c in cases:
        base = c[:-len(' free')]
        op, n = base.split()
        cols = []
        for arm in (0, 1):
            vals = [f'{med([r[c] / r[base + " scope"] for r in run[arm]]):.3f}' for run in runs]
            cols.append(' / '.join(vals))
        for key in (c, base + ' scope'):
            vals = [f'{med([b[key] / a[key] for a, b in zip(*run)]):.3f}' for run in runs]
            cols.append(' / '.join(vals))
        print(f'| {op} | {n} | ' + ' | '.join(cols) + ' |')


def ball(dirs, forms=('layer', 'needcall', 'proc', 'fresh', 'oper', 'compound')):
    runs = [(rounds(d, 'a'), rounds(d, 'b')) for d in dirs]
    keys = {}
    for c in runs[0][0][0]:
        op, k, kind, form = c.split()
        keys.setdefault((op, k, kind), {})[form] = c
    print('| op | k | inputs | ' + ' | '.join(forms) + ' |')
    print('|---|---|---|' + '---|' * len(forms))
    for (op, k, kind), fc in keys.items():
        cells = []
        for f in forms:
            if f not in fc:
                cells.append('')
                continue
            c = fc[f]
            old = med([r[c] for run in runs for r in run[0]])
            new = med([r[c] for run in runs for r in run[1]])
            ratio = ' / '.join(f'{med([b[c] / a[c] for a, b in zip(*run)]):.2f}' for run in runs)
            cells.append(f'{old:.1f} → {new:.1f} ({ratio})')
        print(f'| {op} | {k[1:]} | {kind} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    {'scope': scope, 'ball': ball, 'r3b': lambda d: ball(d, ('proc', 'fresh', 'newval', 'oper'))}[sys.argv[1]](sys.argv[2:])
