#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""R2: compare the probes' outputs, old against new (README.md here). cmp.py DIR: ident_{old,new}.txt line by line (entry w n :
hash), quotes_{old,new}.txt line by line (family arg w : quote | one-byte limit); the team_storage_bytes lines apart (R2
changes them by design). Prints the counts, every differing line, and per family a hash of its lines."""
import hashlib
import sys
from collections import OrderedDict
from pathlib import Path


def lines(p):
    return Path(p).read_text().splitlines()


def main():
    d = Path(sys.argv[1])
    out = []
    for name in ('ident', 'quotes'):
        a, b = lines(d / f'{name}_old.txt'), lines(d / f'{name}_new.txt')
        sa = [x for x in a if not x.startswith('team_storage_bytes')]
        sb = [x for x in b if not x.startswith('team_storage_bytes')]
        diff = [(x, y) for x, y in zip(sa, sb) if x != y]
        out.append(f'{name}: {len(sa)} lines old, {len(sb)} new, {len(diff)} differ'
                   + ('' if len(sa) == len(sb) else ' (line counts differ)'))
        for x, y in diff[:40]:
            out.append(f'  old {x}\n  new {y}')
        fams = OrderedDict()
        for x, y in zip(sa, sb):
            f = x.split()[0]
            fams.setdefault(f, [hashlib.sha256(), hashlib.sha256(), 0])
            fams[f][0].update(x.encode()), fams[f][1].update(y.encode())
            fams[f][2] += 1
        for f, (ha, hb, n) in fams.items():
            out.append(f'  {name} {f}: {n} lines, old {ha.hexdigest()[:16]} new {hb.hexdigest()[:16]}'
                       + ('' if ha.digest() == hb.digest() else '  DIFFER'))
        ta = [x for x in a if x.startswith('team_storage_bytes')]
        tb = [x for x in b if x.startswith('team_storage_bytes')]
        for x, y in zip(ta, tb):
            out.append(f'  {x}  ->  {y.split(":")[1].strip()}')
    text = '\n'.join(out) + '\n'
    (d / 'cmp.txt').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
