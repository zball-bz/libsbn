#!/usr/bin/env python3
"""Tables from counters.py's counters.json: per library, operation and part (input / middle / output / other),
the events per call; then the middle's functions. usage: cntreport.py counters.json"""
import collections
import json
import sys

COLS = [('cycles', 'cycles', 1), ('instr', 'ex_ret_instr', 1), ('ops', 'ex_ret_ops', 1),
        ('loads', 'ls_dispatch.ld_dispatch', 1), ('stores', 'ls_dispatch.store_dispatch', 1), ('add', 'fp_ops_retired_by_type.vector_add', 1),
        ('sub', 'fp_ops_retired_by_type.vector_sub', 1), ('mul', 'fp_ops_retired_by_type.vector_mul', 1),
        ('fma', 'fp_ops_retired_by_type.vector_mac', 1), ('shuf', 'fp_ops_retired_by_type.vector_shuffle', 1),
        ('L1miss', 'ls_dmnd_fills_from_sys.all', 1), ('pf', 'ls_hw_pf_dc_fills.all', 1), ('ldwait', 'ex_no_retire.load_not_complete', 1)]


def main():
    d = json.load(open(sys.argv[1]))
    for key, parts in d.items():
        agg = collections.defaultdict(collections.Counter)
        for pf, ev in parts.items():
            part = pf.split('|')[0]
            agg[part].update(ev)
            agg['total'].update(ev)
        print('== %s (events per call, thousands)' % key)
        print('  %-8s' % 'part' + ''.join('%9s' % c for c, _, _ in COLS) + '      IPC')
        for part in ('input', 'middle', 'output', 'other', 'total'):
            e = agg.get(part)
            if not e:
                continue
            print('  %-8s' % part + ''.join('%9.1f' % (e.get(k, 0) / 1000) for _, k, _ in COLS) +
                  '%9.2f' % (e.get('ex_ret_instr', 0) / max(1, e.get('cycles', 1))))
        print('  middle by function:')
        rows = sorted(((pf.split('|')[1], ev) for pf, ev in parts.items() if pf.startswith('middle|')),
                      key=lambda r: -r[1].get('cycles', 0))
        for fn, e in rows[:10]:
            print('    %-26s' % fn[:26] + ''.join('%9.1f' % (e.get(k, 0) / 1000) for _, k, _ in COLS) +
                  '%9.2f' % (e.get('ex_ret_instr', 0) / max(1, e.get('cycles', 1))))


if __name__ == '__main__':
    main()
