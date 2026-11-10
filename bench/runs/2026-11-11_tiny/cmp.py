#!/usr/bin/env python3
"""R1 bit-identity: old.txt against new.txt (ident.cpp's lines "tier fn k .. sg .. e .. nx .. short|long tiny|general|- : hash")"""
import sys
from collections import Counter
old = open(sys.argv[1]).read().splitlines()
new = open(sys.argv[2]).read().splitlines()
assert len(old) == len(new), (len(old), len(new))
tot, diff = Counter(), Counter()
for a, b in zip(old, new):
    ka, ha = a.rsplit(' : ', 1)
    kb, hb = b.rsplit(' : ', 1)
    assert ka == kb, (ka, kb)
    f = ka.split()
    key = (f[0], f[1], f[10], f[11])   # tier, function, short / long, path
    tot[key] += 1
    diff[key] += ha != hb
print(f'{len(old)} points, {sum(diff.values())} differ')
print('| tier | function | operand | path | points | differ |')
print('|---|---|---|---|---|---|')
for key in sorted(tot):
    print(f'| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {tot[key]} | {diff[key]} |')
