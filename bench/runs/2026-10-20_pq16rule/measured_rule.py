#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Research copy (2026-10-20): the first measured-rule generator, superseded by plan::tune (src/plan/tune.cpp).
margin.py imports rule() from here. The measured PQ16 shape rule (contract 05) from timings on bh.

  gen_pq16_rule.py import RUN...   bench/rules/pq16-shapes-<date>.json from bh runs of
                                   bench/ndjson/pq16shape (run mode), ~/.local/share/bh/archive
  gen_pq16_rule.py                 regenerate src/gen/pq16_rule.hpp from the newest such file
  gen_pq16_rule.py --check         fail if the header is stale

The timings are fresh-call ns (tables prepared, then mul_pq16) of every supported, admitted shape
at the measured totals an+bn (balanced split; squares n x n), with NTT48 and u52 as candidates at
the band ends. The family runs (which shape each family gives at each total) come from the
current code: pq16_rule_gate --segments. A shape's time at a total is interpolated linearly
between its measured totals. At every total of the band the rule takes the family whose mul and
sqr times have the smallest geometric mean relative to the fastest family there (one table for
both; separate tables measured 0.01 % faster on average), then merges runs the noise left short:
a run shorter than 2 % of its first total takes a neighbour's family when that costs at most
1 % at every total of the run. The band ends at the last total with an admitted shape (the
largest supported shape's capacity) unless NTT48 is faster at every measured total from some
point on, then before that point. route_inputs() gives tools/gen_route.py the u52 hand-over
(the stable crossover of u52 and the rule's PQ16 at even totals, per op) and the band end.
"""
import argparse
import bisect
import datetime
import json
import lzma
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'src/gen/pq16_rule.hpp'
RULES = ROOT / 'bench/rules'
ARCHIVE = Path.home() / '.local/share/bh/archive'
FIRST = 256
SHORT, COST = 0.02, 1.01
PLACEHOLDER = '''#pragma once
#include "core/pq16/kernels.hpp"
#include <cstdint>
namespace sbn4::gen {
inline constexpr uint64_t pq16_rule_first_total = 0;
inline constexpr unsigned pq16_rule_runs = 1;
inline constexpr uint64_t pq16_rule_last[] = {0};
inline constexpr sbn4::core::pq16::Family pq16_rule_family[] = {{true, 16, 0, 0}};
inline constexpr const char *pq16_rule_shape_at_last[] = {""};
}
'''


def newest():
    files = sorted(RULES.glob('pq16-shapes-*.json'))
    if not files:
        sys.exit('no bench/rules/pq16-shapes-*.json')
    return files[-1]


def do_import(runs):
    ops = {'mul': defaultdict(dict), 'sqr': defaultdict(dict)}
    meta = {}
    for u in runs:
        with lzma.open(ARCHIVE / f'{u}.ndjson.xz', 'rt') as f:
            for line in f:
                if '"t":"run"' in line and not meta:
                    meta = json.loads(line)
                if '"t":"m"' not in line:
                    continue
                r = json.loads(line)
                op = {'pq16mul': 'mul', 'pq16sqr': 'sqr'}.get(r['a']['op'])
                if op:
                    ops[op][r['a']['ver']][r['x'][0]] = round(r['ns'], 1)
    # Keep the band-end candidates and every shape within 1.5x of the fastest PQ16 shape at
    # some total: the others cannot win (smaller file).
    for op, shapes in ops.items():
        best = defaultdict(lambda: math.inf)
        for s, pts in shapes.items():
            if s not in ('u52', 'ntt48'):
                for t, ns in pts.items():
                    best[t] = min(best[t], ns)
        for s in [s for s in shapes if s not in ('u52', 'ntt48')]:
            if all(ns > 1.5 * best[t] for t, ns in shapes[s].items()):
                del shapes[s]
    out = {'schema': 1,
           'what': 'PQ16 rule candidates: fresh-call ns (tables prepared, then mul_pq16) of every supported, admitted '
                   'shape per measured total an+bn (mul balanced split, sqr n x n with n = ceil(total/2)), NTT48 '
                   '(query, prepare, execute) from total 8192, core::mul_u52 to 1536; shapes never within 1.5x of '
                   'the fastest left out',
           'bh_runs': runs, 'harness': meta.get('harness'), 'driver': 'bench/ndjson/pq16shape.cpp (run mode)',
           'host': 'dev-nucboxevox2, CPU 12, bh run (lean, cooled)',
           'ops': {op: {s: [[t, v[t]] for t in sorted(v)] for s, v in sorted(shapes.items())} for op, shapes in ops.items()}}
    path = RULES / f'pq16-shapes-{datetime.date.today().isoformat()}.json'
    path.write_text(json.dumps(out, separators=(',', ':')) + '\n')
    print(f'wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)')


def segments():
    """Family runs of the current code: [(family tuple, lo, hi, shape name)]."""
    if not OUT.exists():
        OUT.write_text(PLACEHOLDER)
    subprocess.run([sys.executable, '-B', str(ROOT / 'tools/build.py'), 'check', '--only', 'pq16_rule_gate',
                    '--build-only'], check=True, stdout=subprocess.DEVNULL)
    text = subprocess.run([str(ROOT / 'build/native/gates/pq16_rule_gate'), '--segments'], check=True,
                          capture_output=True, text=True).stdout
    out = []
    for line in text.splitlines():
        r = json.loads(line)
        out.append((tuple(r['family']), r['lo'], r['hi'], r['shape']))
    return out


class Times:
    def __init__(self, pts):
        self.x = [t for t, _ in pts]
        self.y = [v for _, v in pts]

    def at(self, t):
        x, y = self.x, self.y
        if t <= x[0]:
            return y[0]
        if t >= x[-1]:
            return y[-1]
        i = bisect.bisect_left(x, t)
        if x[i] == t:
            return y[i]
        return y[i - 1] + (y[i] - y[i - 1]) * (t - x[i - 1]) / (x[i] - x[i - 1])


def model(data, segs):
    times = {op: {s: Times(p) for s, p in shapes.items()} for op, shapes in data['ops'].items()}
    fam = defaultdict(list)
    for f, lo, hi, s in segs:
        fam[f].append((lo, hi, s))
    families = list(fam)
    top = max(hi for _, _, hi, _ in segs)

    def cand(t):
        """{family: (shape, mul ns, sqr ns)} at total t, for families whose shape was timed."""
        out = {}
        for f in families:
            for lo, hi, s in fam[f]:
                if lo <= t <= hi:
                    if s in times['mul'] and s in times['sqr']:
                        out[f] = (s, times['mul'][s].at(t), times['sqr'][s].at(t))
                    break
        return out
    return families, top, cand, times


def rule(data, segs):
    families, top, cand, times = model(data, segs)
    # Band end: the last total with an admitted shape, or before NTT48 wins for good.
    end = top
    ntt = times['mul'].get('ntt48')
    if ntt:
        win = [t for t in ntt.x if t <= top and (c := cand(t)) and min(v[1] for v in c.values()) < ntt.at(t)]
        lose_from = [t for t in ntt.x if t <= top and t > (max(win) if win else 0)]
        if lose_from:
            end = min(lose_from) - 1
    per, cost = [], []
    for t in range(FIRST, end + 1):
        c = cand(t)
        if not c:
            sys.exit(f'no timed family at total {t}')
        bm, bs = min(v[1] for v in c.values()), min(v[2] for v in c.values())
        rel = {f: math.sqrt(v[1] / bm * v[2] / bs) for f, v in c.items()}
        per.append(min(rel, key=lambda f: (rel[f], families.index(f))))
        cost.append(rel)
    runs = []   # [first index, last index, family]
    for i, f in enumerate(per):
        if runs and runs[-1][2] == f:
            runs[-1][1] = i
        else:
            runs.append([i, i, f])
    merged = True
    while merged:
        merged = False
        for k in sorted(range(len(runs)), key=lambda k: runs[k][1] - runs[k][0]):
            a, b, f = runs[k]
            if b - a + 1 >= SHORT * (FIRST + a):
                break
            best = None
            for j in (k - 1, k + 1):
                if 0 <= j < len(runs):
                    g = runs[j][2]
                    worst = max(cost[i].get(g, math.inf) / cost[i][f] for i in range(a, b + 1))
                    if worst <= COST and (best is None or worst < best[0]):
                        best = (worst, g)
            if best:
                runs[k][2] = best[1]
                out = []
                for r in runs:
                    if out and out[-1][2] == r[2]:
                        out[-1][1] = r[1]
                    else:
                        out.append(list(r))
                runs = out
                merged = True
                break
    chosen = [None] * len(per)
    for a, b, f in runs:
        for i in range(a, b + 1):
            chosen[i] = f
    loss = [cost[i][chosen[i]] for i in range(len(per))]
    shape_at_last = [cand(FIRST + b)[f][0] for a, b, f in runs]
    return {'runs': [(FIRST + b, f) for a, b, f in runs], 'shape_at_last': shape_at_last, 'end': end,
            'geomean_loss': math.exp(sum(map(math.log, loss)) / len(loss)), 'worst_loss': max(loss), 'cand': cand,
            'times': times, 'chosen': chosen}


def stable_crossover(lower, upper):
    """Smallest n with upper[m] < lower[m] for every common m >= n; returns the last n of lower."""
    common = sorted(set(lower) & set(upper))
    for i in range(len(common) - 1, -1, -1):
        m = common[i]
        if upper[m] >= lower[m]:
            return m
    return common[0] - 1


def route_inputs():
    """{'mul': u52_max, 'sqr': u52_max (balanced n), 'pq16_total_max': band end} from the newest timings."""
    path = newest()
    data = json.loads(path.read_text())
    r = rule(data, segments())
    out = {'pq16_total_max': r['end'], 'source': str(path.relative_to(ROOT))}
    for op in ('mul', 'sqr'):
        u52 = r['times'][op]['u52']
        lower, upper = {}, {}
        for t in u52.x:
            if t % 2 or t < FIRST or t > r['end']:
                continue
            f = r['chosen'][t - FIRST]
            s = r['cand'](t)[f][0]
            lower[t // 2] = u52.at(t)
            upper[t // 2] = r['times'][op][s].at(t)
        out[op] = stable_crossover(lower, upper)
    return out


def render(path, r):
    def fam(f):
        return f'{{{"true" if f[0] else "false"}, {f[1]}, {f[2]}, {f[3]}}}'
    runs = r['runs']
    lines = ['// SPDX-License-Identifier: LGPL-3.0-or-later',
             f'// Generated by tools/gen_pq16_rule.py from {path.relative_to(ROOT)}; do not edit.',
             '// PQ16 shape family by total length an+bn (contract 05: thresholds from fresh-call timings on bh of',
             '// every admitted shape, mul and sqr; the joint winner per total, short noisy runs merged).',
             f'// Against the fastest family at each total: geomean {r["geomean_loss"]:.4f}, worst {r["worst_loss"]:.4f}.',
             '// pq16_rule_shape_at_last: the shape the family gave at the run\'s last total when measured',
             '// (pq16_rule_gate fails if the code now gives another: re-measure).',
             '#pragma once', '#include "core/pq16/kernels.hpp"', '#include <cstdint>', '', 'namespace sbn4::gen {', '',
             f'inline constexpr uint64_t pq16_rule_first_total = {FIRST};',
             f'inline constexpr unsigned pq16_rule_runs = {len(runs)};',
             '// Run k covers totals up to pq16_rule_last[k] (inclusive) after run k-1.',
             'inline constexpr uint64_t pq16_rule_last[] = {']
    for k in range(0, len(runs), 10):
        lines.append('    ' + ' '.join(f'{t},' for t, _ in runs[k:k + 10]))
    lines.append('};')
    lines.append('inline constexpr sbn4::core::pq16::Family pq16_rule_family[] = {')
    lines += [f'    {fam(f)},' for _, f in runs]
    lines.append('};')
    lines.append('inline constexpr const char *pq16_rule_shape_at_last[] = {')
    for k in range(0, len(runs), 4):
        lines.append('    ' + ' '.join(f'"{s}",' for s in r['shape_at_last'][k:k + 4]))
    lines += ['};', '', '}  // namespace sbn4::gen', '']
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='*')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if args.cmd and args.cmd[0] == 'import':
        return do_import(args.cmd[1:])
    path = newest()
    r = rule(json.loads(path.read_text()), segments())
    text = render(path, r)
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            sys.exit('src/gen/pq16_rule.hpp is stale: run tools/gen_pq16_rule.py')
        print('OK: pq16 rule')
        return
    OUT.write_text(text)
    print(f'wrote {OUT.relative_to(ROOT)}: {len(r["runs"])} runs to total {r["end"]}, '
          f'geomean {r["geomean_loss"]:.4f}, worst {r["worst_loss"]:.4f} against the fastest family')


if __name__ == '__main__':
    main()
