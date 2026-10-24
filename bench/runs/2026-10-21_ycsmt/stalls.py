#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dispatch-stall counters of y-cruncher's and v4's product per function (README §1): ../2026-10-21_yc_mul/counters.py
with other event sets (4 per set, each with cycles), then a table per part and per function.

usage: stalls.py OUTDIR DISASSEMBLY op:n [op:n ...]     (under ab.py pinned: both locks, CPU 3 pinned)
       stalls.py --report OUTDIR/counters.json"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '2026-10-21_yc_mul'))
import counters  # noqa: E402

P1, P2 = 'de_dispatch_stall_cycle_dynamic_tokens_part1.', 'de_dispatch_stall_cycle_dynamic_tokens_part2.'
counters.SETS = [
    ['cycles', 'ex_ret_instr', P1 + 'fp_sch_rsrc_stall', P2 + 'retq'],
    ['cycles', 'de_no_dispatch_per_slot.backend_stalls', 'de_no_dispatch_per_slot.no_ops_from_frontend',
     'ex_no_retire.load_not_complete'],
    ['cycles', P1 + 'store_queue_rsrc_stall', P1 + 'load_queue_rsrc_stall', 'fp_ops_retired_by_type.vector_all'],
]
COLS = [('cycles', 'cycles', 1e3), ('IPC', 'ex_ret_instr', 0), ('fp/cyc', 'fp_ops_retired_by_type.vector_all', 0),
        ('fpsch%', P1 + 'fp_sch_rsrc_stall', 100), ('retq%', P2 + 'retq', 100), ('stq%', P1 + 'store_queue_rsrc_stall', 100),
        ('ldq%', P1 + 'load_queue_rsrc_stall', 100), ('back%', 'de_no_dispatch_per_slot.backend_stalls', 12.5),
        ('front%', 'de_no_dispatch_per_slot.no_ops_from_frontend', 12.5), ('ldwait%', 'ex_no_retire.load_not_complete', 100)]


def row(name, c):
    cyc = c.get('cycles', 0) or 1
    out = [f'{name:28s}']
    for label, ev, scale in COLS:
        v = c.get(ev, 0)
        out.append(f'{v / 1e3:8.1f}' if label == 'cycles' else f'{v / cyc:8.2f}' if scale == 0 else f'{v / cyc * scale:8.1f}')
    return ' '.join(out)


def report(path):
    data = json.load(open(path))
    head = f'{"":28s} ' + ' '.join(f'{l:>8s}' for l, _, _ in COLS)
    for case, fns in data.items():
        parts, per = {}, []
        for key, c in fns.items():
            part, fn = key.split('|', 1)
            acc = parts.setdefault(part, {})
            for ev, v in c.items():
                acc[ev] = acc.get(ev, 0) + v
            if part == 'middle':
                per.append((c.get('cycles', 0), fn, c))
        print(f'== {case} (per call; cycles in thousands; % of cycles, back/front % of dispatch slots)')
        print(head)
        for part in ('input', 'middle', 'output', 'other'):
            if part in parts:
                print(row(part, parts[part]))
        print('  middle by function:')
        for _, fn, c in sorted(per, key=lambda x: x[0], reverse=True)[:8]:
            print(row('  ' + fn, c))


if __name__ == '__main__':
    if sys.argv[1] == '--report':
        report(sys.argv[2])
    else:
        counters.main()
        report(os.path.join(os.path.abspath(sys.argv[1]), 'counters.json'))
