#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Move line ranges of a source file into part files (.inc) that the file includes at the same place: the translation
unit's token stream is unchanged. usage: split_inc.py SPEC.py   (SPEC defines SRC, PARTS = [(first, last, path, [header
comment lines], include comment)], optional HEAD_EDIT = (old, new) on the file's own header comment)"""
import runpy, sys, textwrap
from pathlib import Path

ROOT = Path('/home/dev/bigint/libsbn_v4')
spec = runpy.run_path(sys.argv[1])
src = ROOT / spec['SRC']
L = src.read_text().split('\n')
assert L[-1] == ''
L = L[:-1]
parts = sorted(spec['PARTS'])
for (a, b, *_), (c, d, *_) in zip(parts, parts[1:]):
    assert b < c, 'overlap'
out = []
pos = 1
for a, b, path, head, inc_note, *more in parts:
    notice = more[0] if more else ['// SPDX-License-Identifier: LGPL-3.0-or-later']
    out += L[pos - 1:a - 1]
    body = L[a - 1:b]
    while body and not body[0].strip():   # blank lines at the ends stay in the file
        out.append(body.pop(0))
    trail = []
    while body and not body[-1].strip():
        trail.insert(0, body.pop())
    if isinstance(head, str):
        head = ['// ' + l for l in textwrap.wrap(head, 117, break_long_words=False, break_on_hyphens=False)]
    text = '\n'.join(notice + head + [''] + body) + '\n'
    (ROOT / path).write_text(text)
    rel = path[len('src/'):]
    out.append(f'#include "{rel}"' + (f'   // {inc_note}' if inc_note else ''))
    out += trail
    pos = b + 1
    print(f'{path}: {text.count(chr(10))} lines (lines {a}-{b})')
out += L[pos - 1:]
text = '\n'.join(out) + '\n'
if 'HEAD_EDIT' in spec:
    old, new = spec['HEAD_EDIT']
    if not new.startswith('//'):
        new = '\n'.join('// ' + l for l in textwrap.wrap(new, 117, break_long_words=False, break_on_hyphens=False)) + '\n'
    assert text.count(old) == 1, 'HEAD_EDIT'
    text = text.replace(old, new)
src.write_text(text)
print(f'{spec["SRC"]}: {text.count(chr(10))} lines')
