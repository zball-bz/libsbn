#!/usr/bin/env python3
"""R1b: old against new (README.md here).
  cmp.py ident OLD.txt NEW.txt    ident.cpp's lines "route fn k .. e .. top .. sg .. n .. : hash | GAP ...": outside the gap
                                  the hashes must be equal; in the gap the old status (SIGSEGV ...) and the new decision
  cmp.py quotes OLD.txt NEW.txt   quotes.cpp's lines "family fn k .. w .. : code frame plan-hash | code needed": one FNV
                                  hash a family per side, and the queries whose line differs (family, fn, k range, widths)
"""
import sys
from collections import Counter, defaultdict


def pairs(a, b):
    old = open(a).read().splitlines()
    new = open(b).read().splitlines()
    assert len(old) == len(new), (len(old), len(new))
    for x, y in zip(old, new):
        kx, vx = x.rsplit(' : ', 1)
        ky, vy = y.rsplit(' : ', 1)
        assert kx == ky, (kx, ky)
        yield kx, vx, vy


def ident(a, b):
    tot, diff, gap = Counter(), Counter(), Counter()
    bad = []
    for key, vo, vn in pairs(a, b):
        f = key.split()
        g = (f[0], f[1])   # route, function
        tot[g] += 1
        if vo.startswith('GAP') or vn.startswith('GAP'):
            assert vo.startswith('GAP') and vn.startswith('GAP'), (key, vo, vn)
            gap[(g, vo.split()[1], vn.split()[1])] += 1
            if vn.split()[1] != 'ok':
                bad.append((key, vn))
            continue
        if vo != vn:
            diff[g] += 1
            if diff[g] <= 3:
                print('DIFF', key, vo, vn)
    n = sum(tot.values())
    ng = sum(gap.values())
    print(f'{n} points: {n - ng} outside the gap, {sum(diff.values())} differ; {ng} in the gap, {len(bad)} not within the reference')
    print('| route | function | points | in the gap | differ (outside) |')
    print('|---|---|---|---|---|')
    gby = Counter()
    for (g, _, _), c in gap.items():
        gby[g] += c
    for g in sorted(tot):
        print(f'| {g[0]} | {g[1]} | {tot[g]} | {gby[g]} | {diff[g]} |')
    print()
    print('| route | function | old | new | points |')
    print('|---|---|---|---|---|')
    for (g, so, sn), c in sorted(gap.items()):
        print(f'| {g[0]} | {g[1]} | {so} | {sn} | {c} |')
    for key, vn in bad[:10]:
        print('BAD', key, vn)


def fnv(h, s):
    for ch in s.encode():
        h = ((h ^ ch) * 0x100000001b3) & 0xffffffffffffffff
    return h


def quotes(a, b):
    ho, hn = defaultdict(lambda: 0xcbf29ce484222325), defaultdict(lambda: 0xcbf29ce484222325)
    changed = defaultdict(list)
    lines = 0
    for key, vo, vn in pairs(a, b):
        f = key.split()
        fam = f[0] + ('' if f[0] in ('inv', 'div', 'sqrt', 'rsqrt', 'cbrt', 'mul', 'root', 'pow') else ' ' + f[1])
        ho[fam] = fnv(ho[fam], key + vo)
        hn[fam] = fnv(hn[fam], key + vn)
        lines += 1
        if vo != vn:
            changed[fam].append((int(f[3]), int(f[5]), vo, vn))
    print(f'{lines} queries; families with a changed line: {len(changed)}')
    print('| family | old hash | new hash | changed |')
    print('|---|---|---|---|')
    for fam in sorted(ho):
        print(f'| {fam} | {ho[fam]:016x} | {hn[fam]:016x} | {len(changed.get(fam, []))} |')
    for fam, rows in sorted(changed.items()):
        ks = sorted({r[0] for r in rows})
        ws = sorted({r[1] for r in rows})
        print(f'\n{fam}: {len(rows)} queries changed, k {ks[0]} .. {ks[-1]} ({len(ks)} values), widths {ws}')
        for k, w, vo, vn in rows[:4] + rows[-2:]:
            print(f'  k {k} w {w}: old {vo} -> new {vn}')


if __name__ == '__main__':
    {'ident': ident, 'quotes': quotes}[sys.argv[1]](sys.argv[2], sys.argv[3])
