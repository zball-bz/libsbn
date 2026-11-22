#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Strongly bound groups of a file's top-level items: an item that uses a local (anonymous-namespace) function, or a
global function the compiler inlined into it (no call to it left in the object), stays with it.
usage: islands.py SRC OBJ"""
import re, subprocess, sys, collections, importlib.util
from pathlib import Path

S = Path(__file__).resolve().parent
src, obj = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location('xref', S / 'xref.py')
sys.argv = ['xref.py', src, '--none']
xr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xr)
recs = xr.recs

# object: function symbols -> (binding, size), calls
syms = subprocess.check_output(['llvm-readelf', '-sW', obj], text=True)
funcs = {}
for line in syms.splitlines():
    f = line.split()
    if len(f) >= 8 and f[3] == 'FUNC':
        funcs[f[7]] = (f[4], int(f[2]))
rel = subprocess.check_output(['llvm-readelf', '-rW', obj], text=True)
cur, calls = None, collections.defaultdict(set)
for line in rel.splitlines():
    m = re.match(r"Relocation section '\.rela\.text\.(\S+)'", line)
    if m:
        cur = m.group(1); continue
    if line.startswith('Relocation section'):
        cur = None; continue
    f = line.split()
    if cur and len(f) >= 5:
        s = f[4][len('.text.'):] if f[4].startswith('.text.') else f[4]
        calls[cur].add(s)
mangled = sorted(set(funcs) | {c for v in calls.values() for c in v})
dm = dict(zip(mangled, subprocess.run(['c++filt'], input='\n'.join(mangled), capture_output=True, text=True).stdout.splitlines()))


def base(d):   # the unqualified name of a demangled function
    d = re.sub(r'\(anonymous namespace\)::', '', d)
    d = d.split('(')[0]
    d = re.sub(r'<.*>', '', d)
    return d.split('::')[-1].split(' ')[-1]


by_base = collections.defaultdict(list)
for m in funcs:
    by_base[base(dm[m])].append(m)

names = collections.defaultdict(list)
for i, r in enumerate(recs):
    names[r['name']].append(i)


def standalone(name):
    return [m for m in by_base.get(name, [])]


parent = list(range(len(recs)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    parent[find(a)] = find(b)


# edges: strong to a local function with a standalone copy, or to a global one inlined at the caller; a local function
# with no standalone copy (inlined everywhere) can live in an internal header: its own strong targets bind its users
def edges(i):
    r = recs[i]
    mine = standalone(r['name'])
    mycalls = set().union(*[calls.get(m, set()) for m in mine]) if mine else set()
    strong, header = set(), set()
    for d in r['ids']:
        if d not in names or d == r['name']:
            continue
        for j in names[d]:
            t = recs[j]
            if t['kind'] != 'func':
                continue
            local = '<anon>' in t['ns']
            tm = standalone(d)
            if local and tm:
                strong.add(j)
            elif local:
                header.add(j)
            elif mine and tm and not (mycalls & set(tm)):
                strong.add(j)
    return strong, header


E = {i: edges(i) for i, r in enumerate(recs) if r['kind'] == 'func'}


def closure(i, seen=None):
    seen = seen if seen is not None else set()
    strong, header = E[i]
    out = set(strong)
    for h in header:
        if h in seen:
            continue
        seen.add(h)
        out |= closure(h, seen)
    return out


inlined_only = set()
for i, r in enumerate(recs):
    if r['kind'] == 'func' and '<anon>' in r['ns'] and not standalone(r['name']):
        inlined_only.add(i)
for i in E:
    if i in inlined_only:
        continue
    for j in closure(i):
        union(i, j)
groups = collections.defaultdict(list)
for i, r in enumerate(recs):
    if r['kind'] == 'func' and i not in inlined_only:
        groups[find(i)].append(i)
print('header-able (inlined everywhere): ' + ' '.join(f"{recs[i]['name']}@{recs[i]['start']}" for i in sorted(inlined_only)))
for g, idx in sorted(groups.items(), key=lambda t: recs[t[1][0]]['start']):
    lines = sum(recs[i]['end'] - recs[i]['start'] + 1 for i in idx)
    print(f"group of {len(idx)} items, {lines} lines: " + ' '.join(f"{recs[i]['name']}@{recs[i]['start']}" for i in idx))
