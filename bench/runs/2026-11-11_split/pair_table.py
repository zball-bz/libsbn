#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The functions same_code_resolved.py lists as different, old and new paired by name (the namespace dropped:
(anonymous namespace)::f and fp_parts::f are the same function moved), as a markdown table with both sizes.
usage: pair_table.py RESOLVED_OUTPUT.txt"""
import re, sys
from collections import defaultdict

rows = defaultdict(lambda: {'old': [], 'new': []})
section = None
for line in open(sys.argv[1]):
    if line.startswith('code:'):
        section = 'code'
    elif line.startswith('data:'):
        section = 'data'
    m = re.match(r'\s+only in (old|new):\s+(\d+) B\s+(.*)$', line)
    if not m or section != 'code':
        continue
    side, size, name = m.group(1), int(m.group(2)), m.group(3)
    key = re.sub(r'\(anonymous namespace\)::|fp_parts::', '', name)
    key = re.sub(r'sbn4::', '', key)
    rows[key][side].append(size)
print('| function | old B | new B |')
print('|---|---|---|')
for key in sorted(rows, key=lambda k: k.split('(')[0].split('::')[-1]):
    r = rows[key]
    short = key.split('(')[0]
    print(f"| `{short}` | {', '.join(map(str, r['old'])) or '-'} | {', '.join(map(str, r['new'])) or '-'} |")
