#!/usr/bin/env python3
"""Split y-cruncher's sampled product time into kinds of work by each function's instruction mix (README §6).

usage: ycsplit.py DISASSEMBLY profile-<op>-<n>.json [...]
  DISASSEMBLY: `objdump -d --no-show-raw-insn` of the pinned binary; profiles from probe.py.
Kinds (first rule that matches):
  output conversion   double -> integer conversions (vcvt[t]pd2[u]qq / 2[u]dq): rounding, carries, packing
  first stage (int)   integer -> double conversions (vcvt[u]dq2pd / [u]qq2pd): reads digits as integers
  butterflies         other functions with packed double add/sub/mul/FMA
  integer only        vector integer work without packed double arithmetic (digit split, NTT, ...)
  scalar / other      the rest (drivers, plan, scalar code)
"""
import collections
import json
import re
import sys


def load(path):
    funcs = collections.defaultdict(collections.Counter)
    rows = []
    for line in open(path):
        m = re.match(r'\s+([0-9a-f]+):\s+(\S+)', line)
        if m:
            rows.append((int(m.group(1), 16), m.group(2)))
    return rows


def mix(rows, start, size):
    import bisect
    keys = [r[0] for r in rows]
    i = bisect.bisect_left(keys, start)
    c = collections.Counter()
    while i < len(rows) and rows[i][0] < start + size:
        c[rows[i][1]] += 1
        i += 1
    return c


def kind(c):
    ops = set(c)
    if any(re.match(r'vcvtt?pd2u?(qq|dq)$', o) for o in ops):
        return 'output conversion'
    if any(re.match(r'vcvtu?(dq|qq)2pd$', o) for o in ops):
        return 'first stage (int)'
    fp = sum(v for o, v in c.items() if re.match(r'v(add|sub|mul)pd$|vf(n?m)(add|sub)\d+pd$', o))
    if fp:
        return 'butterflies'
    if sum(v for o, v in c.items() if o.startswith('vp')):
        return 'integer only'
    return 'scalar / other'


def main():
    rows = load(sys.argv[1])
    for p in sys.argv[2:]:
        prof = json.load(open(p))
        total = prof['samples']
        by = collections.Counter()
        ex = collections.defaultdict(list)
        for f, n in prof['functions'].items():
            a, s = f.split('+')
            k = kind(mix(rows, int(a, 16), int(s)))
            by[k] += n
            ex[k].append((n, f))
        rest = total - sum(by.values())
        print('%s n=%d: %.0f ns/call, %d samples (%d outside the function table)' % (
            prof['op'], prof['n'], prof['ns_per_call'], total, rest))
        for k, n in by.most_common():
            top = ', '.join('%s %.1f%%' % (f, 100 * c / total) for c, f in sorted(ex[k], reverse=True)[:4])
            print('  %-18s %5.1f%%  %7.0f ns   %s' % (k, 100 * n / total, prof['ns_per_call'] * n / total, top))


if __name__ == '__main__':
    main()
