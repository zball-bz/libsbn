#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""PQ16 code size of a working tree, by the method of ../2026-10-20_pq16size/measure.py (2026-10-21).

usage: size.py [TREE] [--families N] [--json]

Compiles TREE/src/core/pq16.cpp with the tree's own flags (config/toolchain.json common + cxx + native groups and the
file's extra_flags from config/sources.json), without -g and -Werror, into a temporary directory under both benchmark
locks (L52, then LM: compiles never overlap timing), on CPUs 2-5. Prints the .text / .rodata / .data section sums
(size -A) and the largest function families from llvm-nm (template arguments folded). The root bank
(src/core/pq16/root_bank.cpp) is not recompiled: this script measures the kernels. The object is deleted afterwards."""
import argparse
import collections
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile

LOCKS = ['/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock', '/home/dev/bigint/libsbn_v3/build/benchmark.lock']


def flags(tree, path):
    tc = json.load(open(os.path.join(tree, 'config/toolchain.json')))
    src = json.load(open(os.path.join(tree, 'config/sources.json')))
    base = [f for f in tc['common_flags'] + tc['cxx_flags'] + tc['groups']['native']['flags'] if f not in ('-g', '-Werror')]

    def walk(x):
        if isinstance(x, dict):
            if x.get('path') == path:
                return x.get('extra_flags', [])
            for v in x.values():
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(x, list):
            for v in x:
                r = walk(v)
                if r is not None:
                    return r
        return None
    return base + (walk(src) or [])


def sections(obj):
    s = {'text': 0, 'rodata': 0, 'data': 0}
    for line in subprocess.run(['size', '-A', obj], capture_output=True, text=True, check=True).stdout.splitlines():
        p = line.split()
        if len(p) >= 2 and p[1].isdigit():
            for k in s:
                if p[0].startswith('.' + k):
                    s[k] += int(p[1])
    return s


def families(obj):
    fam, cnt = collections.Counter(), collections.Counter()
    out = subprocess.run(['llvm-nm', '--size-sort', '-S', '-C', '--defined-only', obj], capture_output=True, text=True,
                         check=True).stdout
    for line in out.splitlines():
        p = line.split(None, 3)
        if len(p) < 4 or p[2] not in 'tTwW':
            continue
        name = re.sub(r'\(.*', '', p[3]).replace('sbn4::core::pq16::', '').replace('sbn4::core::', '')
        name = re.sub(r'<[^<>]*(<[^<>]*>[^<>]*)*>', '<>', name)
        fam[name] += int(p[1], 16)
        cnt[name] += 1
    return fam, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tree', nargs='?', default=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
    ap.add_argument('--families', type=int, default=16)
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args()
    path = 'src/core/pq16.cpp'
    held = []
    for p in LOCKS:
        f = open(p, 'a')
        fcntl.flock(f, fcntl.LOCK_EX)
        held.append(f)
    try:
        with tempfile.TemporaryDirectory(prefix='pq16size-') as d:
            obj = os.path.join(d, 'pq16.o')
            subprocess.run(['taskset', '-c', '2-5', 'clang++'] + flags(a.tree, path) + ['-c', os.path.join(a.tree, path),
                                                                                         '-o', obj], cwd=a.tree, check=True)
            sec = sections(obj)
            fam, cnt = families(obj)
    finally:
        for f in held:
            f.close()
    rev = subprocess.run(['git', '-C', a.tree, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', a.tree, 'status', '--porcelain', '--untracked-files=no'], capture_output=True,
                                text=True).stdout.strip())
    if a.json:
        print(json.dumps({'tree': a.tree, 'rev': rev, 'dirty': dirty, 'sections': sec, 'families': dict(fam)}))
        return
    print(f'{a.tree} {rev}{" (+ working tree)" if dirty else ""}: .text {sec["text"]} B, .rodata {sec["rodata"]} B, '
          f'.data {sec["data"]} B')
    for k, v in fam.most_common(a.families):
        print(f'  {v:8d} {cnt[k]:4d}  {k}')


if __name__ == '__main__':
    main()
