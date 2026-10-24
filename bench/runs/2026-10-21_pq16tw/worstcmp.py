#!/usr/bin/env python3
"""Summarize `pq16_envelope --worst` (stdin): per kind, how the current worst errors compare with the recorded
ones on the recorded worst runs. A quick look only; admission needs the full sweeps.
usage: pq16_envelope --worst | worstcmp.py [--list]"""
import json
import math
import sys


def main():
    rows = [json.loads(l) for l in sys.stdin if l.startswith('{')]
    for kind in ('linear', 'fold'):
        r = [x for x in rows if x['kind'] == kind]
        if not r:
            continue
        q = [x['now'] / x['recorded'] for x in r if x['recorded'] > 0]
        bad = [x for x in r if not x['ok'] or not x['now'] < 0.25]
        up = [x for x in r if x['now'] > x['recorded']]
        print('%s: %d runs; now/recorded geomean %.3f, min %.3f, max %.3f; higher %d, equal %d, lower %d; '
              'not ok or >= 0.25: %d' % (kind, len(r), math.exp(sum(map(math.log, q)) / len(q)), min(q), max(q), len(up),
                                         sum(x['now'] == x['recorded'] for x in r),
                                         sum(x['now'] < x['recorded'] for x in r), len(bad)))
        top = sorted(r, key=lambda x: -x['now'])[:5]
        print('  largest now: ' + '; '.join('N=%d M=%d %d%s %.4g (rec %.4g)' % (
            x['N'], x['M'], x['bits'], 'b' if x['balanced'] else 'u', x['now'], x['recorded']) for x in top))
        for x in bad:
            print('  FAIL', json.dumps(x))
        if '--list' in sys.argv:
            for x in sorted(up, key=lambda x: -x['now'] / x['recorded'])[:15]:
                print('  up', json.dumps(x))


if __name__ == '__main__':
    main()
