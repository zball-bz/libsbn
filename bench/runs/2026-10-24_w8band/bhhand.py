#!/usr/bin/env python3
"""The handover from bh's service runs (2026-10-24): both earlier sources were biased against PQ16 (the bh handover
runs: PQ16 measured between large NTT48 candidates in the same processes, +4-21 %; probe svc.cpp: its PQ16 team call
at W4 ran 15-25 % over bh's). This sets the candidates file's `handover` from bh's own fresh-call service curves:
'pq16' = OLD (before the handover: v4-1024k, PQ16 routes below 74632), 'ntt48' = NEW (v4-1024n: the L tier from the
first cut), per operation, width and x with FIRST_CUT <= x < 74632 (x as bh resolves the latest data of each version).
The probe's pairs move to `handover_svc`.

    bhhand.py IN.json OUT.json CUT_HEADER OLD NEW
CUT_HEADER: the gen/ntt48_team_rule.hpp NEW was built with. Queries bh read-only under the benchmark lock.
"""
import json
import re
import subprocess
import sys

src, dst, cut_header, old, new = sys.argv[1:6]
rows = re.findall(r'\{(\w+), (\w+)\}', open(cut_header).read().split('ntt48_team_handover')[1])
cut = {c: (int(m) // 2, int(s) // 2) for c, (m, s) in zip((2, 4, 8, 16, 32), rows)}


def curve(op, ver, w):
    out = subprocess.run(['flock', '-w', '60', '/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock', 'taskset', '-c',
                          '2-5', '/home/dev/bigint/bh/bin/bh', 'cmp', f'{op}:libsbn:{ver}', '--modes', f'fresh-w{w}',
                          '--bands', '16384-80000', '--json'], capture_output=True, text=True, check=True).stdout
    line = json.loads(out)['lines'][0]
    return {int(x): y for x, y in zip(line['x'], line['y']) if y}


out = json.load(open(src))
out['handover_svc'] = out.pop('handover')
out['handover'] = {'mul': {}, 'sqr': {}}
for w in (2, 4, 8, 16):
    for op, i in (('mul', 0), ('sqr', 1)):
        a, b = curve(op, old, w), curve(op, new, w)
        for x in sorted(set(a) & set(b)):
            if cut[w][i] <= x < 74632:
                out['handover'][op].setdefault(str(w), {})[str(x)] = {'pq16': a[x], 'ntt48': b[x]}
out['what'] += (f' | handover: bh fresh-call service curves {old} (PQ16) and {new} (the L tier from the first cut) '
                f'(bench/runs/2026-10-24_w8band/bhhand.py)')
json.dump(out, open(dst, 'w'), indent=1, sort_keys=True)
print(dst, {op: {w: len(p) for w, p in v.items()} for op, v in out['handover'].items()})
