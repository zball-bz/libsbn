#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile new translation units with an old object's exact command and compare their code with the old object(s).
usage: cmp_tu.py VARIANT OLD_SRC NEW_SRC... [-v]
  OLD_SRC: the path (relative to the repo) of the original file in the old tree; its object and command come from
  build/scratch/r5_old/build/VARIANT/obj/OLD_SRC.o(.json). NEW_SRC: files of the working tree, compiled with that
  command (the source and the output swapped). Run from the repo root under the locks."""
import json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path('/home/dev/bigint/libsbn_v4')
OLD = ROOT / 'build/scratch/r5_old'
args = [a for a in sys.argv[1:] if not a.startswith('-')]
verbose = ['-v'] if '-v' in sys.argv else []
variant, old_src, news = args[0], args[1], args[2:]
olds = old_src.split(',')
work = ROOT / 'build/scratch/r5_cmp' / variant
work.mkdir(parents=True, exist_ok=True)
oldobjs = []
cmd0 = None
for o in olds:
    rec = OLD / 'build' / variant / 'obj' / (o + '.o.json')
    oldobjs.append(OLD / 'build' / variant / 'obj' / (o + '.o'))
    cmd0 = cmd0 or json.loads(rec.read_text())['command']
objs = []
for src in news:
    obj = work / (src.replace('/', '__') + '.o')
    cmd = []
    skip = False
    for i, c in enumerate(cmd0):
        if skip:
            skip = False; continue
        if c in ('-MD',):
            continue
        if c == '-MF':
            skip = True; continue
        if c == '-c':
            cmd += ['-c', src]; skip = True; continue
        if c == '-o':
            cmd += ['-o', str(obj)]; skip = True; continue
        cmd.append(c)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        sys.exit(f'compile failed: {src}')
    objs.append(obj)
a_old, a_new = work / 'old.a', work / 'new.a'
for a, os_ in ((a_old, oldobjs), (a_new, objs)):
    a.unlink(missing_ok=True)
    subprocess.run(['llvm-ar', 'rcs', str(a), *map(str, os_)], check=True)
r1 = subprocess.run([sys.executable, '-B', str(ROOT / 'tools/same_code.py'), str(a_old), str(a_new), *verbose]).returncode
print('--- resolved:')
r2 = subprocess.run([sys.executable, '-B', str(ROOT / 'bench/runs/2026-11-11_split/same_code_resolved.py'), str(a_old), str(a_new), *verbose]).returncode
sys.exit(r1 or r2)
