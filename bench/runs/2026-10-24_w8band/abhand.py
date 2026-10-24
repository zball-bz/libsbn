#!/usr/bin/env python3
"""The handover from the clean service A/B (2026-10-24): the bh handover runs measured the PQ16 service interleaved
with large NTT48 candidates in the same processes, which inflated PQ16 by 4-21 % (against the clean v4-1024k service
runs). This replaces the candidates file's `handover` by alternating-process service pairs of probe svc.cpp
(SVC_ONLY): old = the library before the handover (PQ16 routes), new = with it (the L tier from the first cut). Per
operation, class width and x where the new call took the L tier (x >= the first cut, below 74632): 'pq16' = old,
'ntt48' = new (each the smaller of the rounds' medians). The first cut's own runs move to `handover_hand`.

    abhand.py IN.json OUT.json HEADER CUT_HEADER hab_w2.txt hab_w4.txt hab_w8.txt hab_w16.txt
CUT_HEADER: the gen/ntt48_team_rule.hpp the new arm was built with (its handover is the first cut).
"""
import collections
import json
import re
import sys

src, dst, cut_header = sys.argv[1], sys.argv[2], sys.argv[3]
rows = re.findall(r'\{(\w+), (\w+)\}', open(cut_header).read().split('ntt48_team_handover')[1])
cut = {c: (int(m) // 2, int(s) // 2) for c, (m, s) in zip((2, 4, 8, 16, 32), rows)}
out = json.load(open(src))
out['handover_hand'] = out.pop('handover')
out['handover'] = {'mul': {}, 'sqr': {}}
for path in sys.argv[4:]:
    w = int(re.search(r'hab_w(\d+)', path).group(1))
    d = collections.defaultdict(list)
    for line in open(path):
        m = re.match(r'arm (\w+) round \d w \d+ n (\d+) (mul|sqr) width \d+: service ([\d.]+) us', line)
        if m:
            d[(int(m[2]), m[3], m[1])].append(float(m[4]) * 1e3)
    for op, i in (('mul', 0), ('sqr', 1)):
        for x in sorted({k[0] for k in d if k[1] == op}):
            if cut[w][i] <= x < 74632:
                out['handover'][op].setdefault(str(w), {})[str(x)] = {'pq16': min(d[(x, op, 'old')]),
                                                                     'ntt48': min(d[(x, op, 'new')])}
out['what'] += (' | handover: alternating-process service pairs (bench/runs/2026-10-24_w8band/abhand.py, hab_w*.txt), '
                'library before (e166521f) and after (c5a736ab) the first cut')
json.dump(out, open(dst, 'w'), indent=1, sort_keys=True)
print(dst, {op: {w: len(p) for w, p in v.items()} for op, v in out['handover'].items()})
