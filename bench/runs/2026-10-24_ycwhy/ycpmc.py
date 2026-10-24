#!/usr/bin/env python3
"""y-cruncher per-call core counters (2026-10-24, "why is y-cruncher efficient on this range"): its product entry
through the bh helper (build/yc_mul_mt, launcher.py, -TD:W), one case per launch under perf stat (the gdb-launched
y-cruncher inherits the counters). Two launches per case, R0 and R1 samples of about K calls each; per call =
(counts(R1) - counts(R0)) / (calls(R1) - calls(R0)), calls = the samples' calls + warm calls from samples.jsonl:
y-cruncher's start-up, tables and the helper's set-up cancel. Run it under pinrun_mt.py (locks, pinned clock,
SBN_PERF_CPU/S on the set).

    ycpmc.py OUTDIR W op:x[:ms] ...        (ms: the call's expected time, for K calls per sample)
"""
import json
import os
import subprocess
import sys

ART = '/home/dev/bigint/libsbn_v4-port/build/yc_mul_mt/artifact.json'
LAUNCHER = '/home/dev/bigint/libsbn_v4-port/build/yc_mul_mt/launcher.py'
EVENTS = ('cycles,instructions,l2_fill_rsp_src.local_ccx,l2_fill_rsp_src.dram_io_near,l2_fill_rsp_src.all,'
          'ls_any_fills_from_sys.dram_io_all')
K = 20


def launch(out, w, op, x, reps, target_ns):
    os.makedirs(out, exist_ok=False)
    tsv = os.path.join(out, 'requests.tsv')
    sel = 'yc.product:' + ','.join(map(str, range(reps)))
    with open(tsv, 'w') as f:
        f.write(f'{"%024x" % (x * 7 + reps)} {op} {x} {x} 10 0 0 {w} 1 20261017 normalized_random '
                f'warm_engine_fresh_call 1 34359738368 {target_ns} 1 {sel} residue\n')
    csv = os.path.join(out, 'perf.csv')
    p = subprocess.run(['perf', 'stat', '-x,', '-e', EVENTS, '-o', csv, '--', sys.executable, '-B', LAUNCHER, ART,
                        '--run', tsv, '300'], capture_output=True, text=True)
    counts = {}
    for line in open(csv):
        f = line.strip().split(',')
        if len(f) > 3 and f[0] and f[0][0].isdigit():
            counts[f[2]] = float(f[0])
    calls = 0
    for line in open(os.path.join(out, 'yc-runtime', 'samples.jsonl')):
        r = json.loads(line)
        if r.get('kind') == 'sample':
            calls += (r.get('calls') or 0) + (r.get('warm_calls') or 0)
    return counts, calls, p.returncode


def main():
    outdir, w = sys.argv[1], int(sys.argv[2])
    for arg in sys.argv[3:]:
        op, x, ms = (arg.split(':') + ['1'])[:3]
        x, target = int(x), int(float(ms) * 1e6 * K)
        base = os.path.join(outdir, f'{op}_{x}_w{w}')
        c0, n0, s0 = launch(base + '_r1', w, op, x, 1, target)
        c1, n1, s1 = launch(base + '_r4', w, op, x, 4, target)
        per = {k: (c1[k] - c0[k]) / (n1 - n0) for k in c1} if n1 > n0 else {}
        rec = {'op': op, 'x': x, 'w': w, 'calls': [n0, n1], 'exit': [s0, s1], 'per_call': per}
        print(json.dumps(rec), flush=True)


main()
