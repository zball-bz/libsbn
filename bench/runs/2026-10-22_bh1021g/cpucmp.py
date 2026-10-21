#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Band ratios behind README §2-3: bh runs of v4-1021f/g before and after the 2026-10-21 18:45 reboot, and the same
driver on CPU 12 (bh's W1 CPU) vs CPU 3 (ab.py's CPU).

usage: cpucmp.py
Raw inputs: bh archives (~/.local/share/bh/archive, archive-local/, ../2026-10-21_bh1021ef/archive-interleaved/),
ab.py outputs under build/ab/runs (ignored). A value of (op, n) is the median over its samples; a band is the geomean
of the per-n ratios over the n both sides have."""
import collections
import glob
import json
import lzma
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '../../..'))
ARCHIVE = os.path.expanduser('~/.local/share/bh/archive')
ABRUNS = os.path.join(ROOT, 'build/ab/runs')
BOOT1_AB = os.path.join(ABRUNS, 's225-vs-byteD-1021-171934')   # arm b = 906cf583 (v4-1021f code), CPU 3, before reboot
CPU = os.path.join(ABRUNS, 'bh1021g-cpu12')                   # perf_mul_v4 of v4-1021f, default layout, after reboot
BANDS = [(1, 128), (129, 512), (513, 2048), (2049, 8192), (8193, 32768), (32769, 131072)]


def gm(v):
    return '%.3f' % math.exp(sum(map(math.log, v)) / len(v)) if v else '  -  '


def bh(path):
    d = collections.defaultdict(list)
    with lzma.open(path, 'rt') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get('t') == 'm' and 'ns' in r:
                    d[(r['a']['op'], r['x'][0])].append(r['ns'])
    return {k: statistics.median(v) for k, v in d.items()}


def ab(files, requests):
    rq = {p[0]: (p[1], int(p[2])) for p in (l.split() for l in open(requests) if l.strip())}
    d = collections.defaultdict(list)
    for path in files:
        for line in open(path):
            if line.startswith('{'):
                r = json.loads(line)
                if r['kind'] == 'sample' and r['status'] == 'ok' and r['implementation'] == 'v4.service':
                    d[rq[r['case_id']]].append(r['ns_per_call'])
    return {k: statistics.median(v) for k, v in d.items()}


def table(title, ref, rows, ops=('mul', 'sqr')):
    print(title)
    print('  %-34s %s' % ('', ' '.join('%5s' % ('%d-' % lo if hi == 131072 else '%d' % hi) for lo, hi in BANDS)))
    for op in ops:
        for name, run in rows:
            out = []
            for lo, hi in BANDS:
                out.append(gm([run[k] / ref[k] for k in run
                               if k in ref and (op is None or k[0] == op) and lo <= k[1] <= (hi if hi < 131072 else 1 << 30)]))
            print('  %-34s %s' % ((op + ' ' if op else '') + name, ' '.join('%5s' % x for x in out)))


def main():
    one = lambda pat: bh(glob.glob(os.path.join(ARCHIVE, pat))[0])
    f0, g0 = one('f37289c6*'), one('951418c3*')
    loc = {u[:8]: bh(p) for p in glob.glob(os.path.join(HERE, 'archive-local', '*.xz')) for u in [os.path.basename(p)]}
    f1, g1, f2, g2 = loc['db25ca94'], loc['f1f39975'], loc['ff260b77'], loc['dc9cfefd']
    y = {}
    for p in sorted(glob.glob(os.path.join(HERE, '../2026-10-21_bh1021ef/archive-interleaved/*.xz'))):
        with lzma.open(p, 'rt') as f:
            v = next(json.loads(l)['a']['ver'] for l in f if '"t":"m"' in l)
        y['%s (%s)' % (v, os.path.basename(p)[:8])] = bh(p)
    table('bh runs, CPU 12, pinned 4.55 GHz; run / f1 (v4-1021f, local, after the reboot)', f1,
          [('f0 official v4-1021f, before', f0)] + [(k + ', before', v) for k, v in y.items()] +
          [('g0 official v4-1021g, after', g0), ('g1 local, after', g1), ('f2 local, after', f2), ('g2 local, after', g2)])
    table('same boot: g / f', f1, [('g1 / f1', g1)])
    table('same boot: g / f', f2, [('g2 / f2', g2)])
    req = os.path.join(BOOT1_AB, 'requests.tsv')
    old3 = ab(sorted(glob.glob(os.path.join(BOOT1_AB, 'b_*.out'))), req)
    c3 = ab(sorted(glob.glob(os.path.join(CPU, 'c3_*.out'))), req)
    c12 = ab(sorted(glob.glob(os.path.join(CPU, 'c12_*.out'))), req)
    spin = ab([os.path.join(CPU, 's12spin_1.out')], req)
    idle = ab([os.path.join(CPU, 's12idle_1.out')], req)
    table('perf_mul_v4 --run (322 points), mul and sqr together', c3,
          [('cpu12 / cpu3, after', c12), ('cpu3 before (5 layouts) / cpu3 after', old3),
           ('cpu12, CPU 15 busy / cpu3', spin), ('cpu12, CPU 15 idle / cpu3', idle)], ops=(None,))
    for name in sorted(glob.glob(os.path.join(CPU, '*.perf'))):
        t = {l.split(',')[2]: float(l.split(',')[0]) for l in open(name) if l.count(',') > 3}
        print('  %-14s %.3f GHz' % (os.path.basename(name)[:-5], t['cycles'] / t['task-clock'] / 1e6))


if __name__ == '__main__':
    main()
