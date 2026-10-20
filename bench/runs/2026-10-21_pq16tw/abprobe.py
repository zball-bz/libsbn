#!/usr/bin/env python3
"""A/B of two libsbn v4 archives on the product loop probe (../2026-10-21_yc_mul/v4_probe.cpp), for direction
while optimizing (acceptance uses the production driver, README).

usage: abprobe.py OUTDIR A.a B.a [--rounds R] [--seconds S] [--cases mul:1024,sqr:4096,...]

Links v4_probe against each archive, then per case runs A and B alternately (ABBA order per round) on CPU 3,
each a loop of S seconds, and reports the median of B/A ns per call over the rounds; then exact perf stat
counts per call (instructions, FP add/sub, mul, FMA) for A and B. Run under both benchmark locks.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
PROBE = os.path.join(V4, 'bench', 'runs', '2026-10-21_yc_mul', 'v4_probe.cpp')
FLAGS = ['-O2', '-g', '-Wall', '-Wextra', '-Werror', '-Isrc', '-march=x86-64-v4', '-madx', '-mavx512ifma',
         '-mavx512vbmi', '-mavx512vbmi2', '-mavx512vpopcntdq', '-mpclmul', '-mvpclmulqdq', '-mtune=znver5',
         '-std=c++20', '-fno-exceptions', '-fno-rtti']
CASES = 'mul:1024,sqr:1024,mul:2048,sqr:2048,mul:4096,sqr:4096,mul:8192,sqr:8192,mul:32768,sqr:32768,mul:65536,sqr:65536'
EVENTS = ['ex_ret_instr:u', 'fp_ops_retired_by_type.vector_add:u', 'fp_ops_retired_by_type.vector_sub:u',
          'fp_ops_retired_by_type.vector_mul:u', 'fp_ops_retired_by_type.vector_mac:u']


def link(archive, out):
    subprocess.run(['clang++', *FLAGS, PROBE, archive, '-pthread', '-o', out], check=True, cwd=V4)


def loop(binary, op, n, seconds):
    r = subprocess.run(['taskset', '-c', '3', binary, op, str(n), str(seconds)], capture_output=True, text=True,
                       check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def counts(binary, op, n):
    r = subprocess.run(['taskset', '-c', '3', 'perf', 'stat', '-x,', '-e', ','.join(EVENTS), binary, op, str(n), '0.3'],
                       capture_output=True, text=True, check=True)
    calls = json.loads(r.stdout.strip().splitlines()[-1])['calls']
    out = {}
    for line in r.stderr.splitlines():
        p = line.split(',')
        if len(p) > 3 and p[0].isdigit():
            if p[4] != '100.00':
                raise SystemExit('multiplexed counter: ' + line)
            out[p[2].replace(':u', '').split('.')[-1]] = int(p[0]) / calls
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--rounds', type=int, default=10)
    ap.add_argument('--seconds', type=float, default=0.2)
    ap.add_argument('--cases', default=CASES)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    bins = {}
    for k, ar in (('A', args.a), ('B', args.b)):
        bins[k] = os.path.join(args.outdir, 'probe_' + k)
        link(os.path.abspath(ar), bins[k])
    cases = [(c.split(':')[0], int(c.split(':')[1])) for c in args.cases.split(',')]
    res = {}
    for op, n in cases:
        t = {'A': [], 'B': []}
        for r in range(args.rounds):
            for k in ('AB' if r % 2 == 0 else 'BA'):
                t[k].append(loop(bins[k], op, n, args.seconds)['ns_per_call'])
        ratio = statistics.median(b / a for a, b in zip(t['A'], t['B']))
        ca, cb = counts(bins['A'], op, n), counts(bins['B'], op, n)
        res['%s:%d' % (op, n)] = {'A_ns': statistics.median(t['A']), 'B_ns': statistics.median(t['B']), 'ratio': ratio,
                                  'A_counts': ca, 'B_counts': cb, 'A_all': t['A'], 'B_all': t['B']}
        fa = sum(ca[k] for k in ('vector_add', 'vector_sub', 'vector_mul', 'vector_mac'))
        fb = sum(cb[k] for k in ('vector_add', 'vector_sub', 'vector_mul', 'vector_mac'))
        print('%s:%-6d A %10.0f ns  B %10.0f ns  B/A %.3f   instr B/A %.3f  fp B/A %.3f (A %.0fk, B %.0fk)' % (
            op, n, statistics.median(t['A']), statistics.median(t['B']), ratio, cb['ex_ret_instr'] / ca['ex_ret_instr'],
            fb / fa, fa / 1000, fb / 1000), flush=True)
    g = statistics.geometric_mean([v['ratio'] for v in res.values()])
    print('geomean B/A %.3f' % g)
    with open(os.path.join(args.outdir, 'ab.json'), 'w') as f:
        json.dump(res, f, indent=0)


if __name__ == '__main__':
    sys.exit(main())
