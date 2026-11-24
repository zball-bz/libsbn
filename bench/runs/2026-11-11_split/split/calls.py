#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""For an object: each function section's size and the functions it still calls (relocations into .text symbols).
usage: calls.py OBJ [--short]   (names demangled, parameters dropped with --short)"""
import re, subprocess, sys, collections

obj = sys.argv[1]
short = '--short' in sys.argv
syms = subprocess.check_output(['llvm-readelf', '-sW', obj], text=True)
funcs = {}
sec_of = {}
for line in syms.splitlines():
    f = line.split()
    if len(f) >= 8 and f[3] == 'FUNC':
        funcs[f[7]] = (int(f[2]), f[4])
rel = subprocess.check_output(['llvm-readelf', '-rW', obj], text=True)
cur = None
calls = collections.defaultdict(collections.Counter)
for line in rel.splitlines():
    m = re.match(r"Relocation section '\.rela(\.text\.\S+)'", line)
    if m:
        cur = m.group(1)[len('.text.'):]
        continue
    if line.startswith('Relocation section'):
        cur = None
        continue
    if cur is None:
        continue
    f = line.split()
    if len(f) >= 5 and ('PLT32' in f[2] or 'PC32' in f[2] or 'GOTPCREL' in f[2]):
        sym = f[4]
        if sym.startswith('.text.'):
            sym = sym[len('.text.'):]
        if sym in funcs or sym.startswith('_Z') or sym.startswith('sbn4'):
            calls[cur][sym] += 1
names = sorted(set(funcs) | set(calls) | {s for c in calls.values() for s in c})
dm = dict(zip(names, subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True).stdout.splitlines()))


def nm(s):
    d = dm.get(s, s)
    if short:
        d = re.sub(r'\(anonymous namespace\)::', '~', d)
        # drop the parameter list (outermost parens)
        depth = 0
        out = ''
        for ch in d:
            if ch == '(':
                depth += 1
                if depth == 1:
                    out += '()'
                continue
            if ch == ')':
                depth -= 1
                continue
            if depth == 0:
                out += ch
        d = out.replace('sbn4::', '')
    return d


for s in sorted(funcs, key=lambda s: nm(s)):
    size, bind = funcs[s]
    cs = ', '.join(f'{nm(c)}' + (f' x{n}' if n > 1 else '') for c, n in sorted(calls.get(s, {}).items(), key=lambda t: nm(t[0])))
    print(f'{size:6d} {bind[0]} {nm(s)} -> {cs}')
