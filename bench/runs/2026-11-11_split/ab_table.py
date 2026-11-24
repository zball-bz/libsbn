#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The fp split's A/B runs side by side (README.md here, section 4): per case the old and new ns of the first run and
B / A with its t of each run (bench/runs/2026-11-11_cxx_boundary/ab_run.py report's report.md), then the families. A
row counts when it is flagged the same way in every run (3 % and |t| >= t(0.975), ab_run.py's rule).
usage: ab_table.py RUN_DIR... > fp_ab_table.md"""
import sys
from pathlib import Path


def rows(path):
    cases, fams = {}, {}
    part = cases
    for line in Path(path).read_text().splitlines():
        if line.startswith('| family'):
            part = fams
        cells = [c.strip() for c in line.strip('|').split('|')]
        if len(cells) < 5 or cells[0] in ('case', 'family') or cells[0].startswith('---'):
            continue
        if part is cases:
            part[cells[0]] = {'a': cells[1], 'b': cells[2], 'r': cells[3], 't': cells[5], 'v': cells[6]}
        else:
            part[cells[0]] = {'r': cells[1], 't': cells[3], 'v': cells[4]}
    return cases, fams


runs = [rows(Path(d) / 'report.md') for d in sys.argv[1:]]
n = len(runs)
head = ' | '.join(f'run {i + 1} B / A (t)' for i in range(n))
print(f'| case | A ns | B ns | {head} | counts |')
print('|---|---|---|' + '---|' * n + '---|')
for c, r0 in runs[0][0].items():
    rs = [run[0][c] for run in runs]
    vs = {r['v'] for r in rs}
    flag = vs.pop() if len(vs) == 1 and '-' not in vs else ''
    cells = ' | '.join(f"{r['r']} ({r['t']})" + (f" {r['v']}" if r['v'] != '-' else '') for r in rs)
    print(f"| {c} | {r0['a']} | {r0['b']} | {cells} | {flag} |")
print()
print(f'| family | {head} |')
print('|---|' + '---|' * n)
for f in runs[0][1]:
    cells = ' | '.join(f"{run[1][f]['r']} ({run[1][f]['t']})" + (f" {run[1][f]['v']}" if run[1][f]['v'] != '-' else '')
                       for run in runs)
    print(f'| {f} | {cells} |')
