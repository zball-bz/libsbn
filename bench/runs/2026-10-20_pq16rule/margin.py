#!/usr/bin/env python3
"""Service time of the measured PQ16 rule under three admission sets, from one set of timings
(pq16-shapes-2026-10-20.json): the current envelope (capacity lengths, < 0.25), the
dense sweep (docs/proofs/pq16-envelope/sweep.jsonl.gz: also every 1/32-octave balanced total over the upper half of each
shape's capacity) at < 0.25, and at < 0.125. Family runs: segments_1020.jsonl (pq16shape segments,
current admission; the stricter sets drop rejected shapes from them). Above each band end the
service runs NTT48. Prints margin.txt."""
import collections, gzip, json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import measured_rule as G

data = json.loads((HERE / 'pq16-shapes-2026-10-20.json').read_text())
fam = lambda s: (True, 16, 0, 0) if s == 'classic' else (False, *map(int, s.split('.')))
segs = [(fam(r['family']), r['lo'], r['hi'], r['shape']) for r in map(json.loads, open(HERE / 'segments_1020.jsonl'))]
worst, bad = collections.defaultdict(float), set()
for line in gzip.open(ROOT / 'docs/proofs/pq16-envelope/sweep.jsonl.gz', 'rt'):
    r = json.loads(line)
    name = f"{r['recipe']}-{r['bits']}{'b' if r['balanced'] else 'u'}-M{r['M']}-{r['N']}"
    worst[name] = max(worst[name], r['max_error'])
    if not (r['equal'] and not r['missing'] and not r['extra'] and not r['bad']):
        bad.add(name)
res = {}
for name, thr in (('current', None), ('dense<0.25', 0.25), ('dense<0.125', 0.125)):
    sg = [x for x in segs if thr is None or (worst.get(x[3], 9) < thr and x[3] not in bad)]
    r = G.rule(data, sg)
    tm = r['times']
    svc = {}
    for t in range(256, 114688):
        if t <= r['end']:
            s = r['cand'](t)[r['chosen'][t - 256]][0]
            svc[t] = (tm['mul'][s].at(t), tm['sqr'][s].at(t))
        else:
            svc[t] = (tm['mul']['ntt48'].at(t), tm['sqr']['ntt48'].at(t))
    res[name] = svc
    print(f"{name}: {len({x[3] for x in sg})} shapes, {len(r['runs'])} runs, band end {r['end']}, "
          f"rule against the fastest family per total: geomean {r['geomean_loss']:.4f}, worst {r['worst_loss']:.3f}")
cur = {}
tm = G.rule(data, segs)['times']
for line in open(HERE / 'currule.txt'):
    t, s = line.split()
    if s in tm['mul'] and s in tm['sqr']:
        cur[int(t)] = (tm['mul'][s].at(int(t)), tm['sqr'][s].at(int(t)))
for t in range(49153, 114688):
    cur[t] = (tm['mul']['ntt48'].at(t), tm['sqr']['ntt48'].at(t))
res['service now'] = cur
for a, b in (('service now', 'dense<0.25'), ('service now', 'dense<0.125'), ('dense<0.25', 'dense<0.125')):
    print(f'== {b} / {a}')
    for lo, hi in ((256, 1023), (1024, 4095), (4096, 16383), (16384, 49152), (49153, 65535), (65536, 114687)):
        for k, op in ((0, 'mul'), (1, 'sqr')):
            rr = [res[b][t][k] / res[a][t][k] for t in range(lo, hi + 1) if t in res[a] and t in res[b]]
            print(f'   {lo}-{hi} {op}: geomean {math.exp(sum(map(math.log, rr)) / len(rr)):.3f}, '
                  f'range {min(rr):.3f}-{max(rr):.3f}')
