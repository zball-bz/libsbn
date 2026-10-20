#!/usr/bin/env python3
"""Where y-cruncher's product time goes (README §6): yc_probe.cpp in its process, perf cycles:u samples.

usage: probe.py OUTDIR op:n [op:n ...]      (e.g. mul:4096 sqr:4096)

Builds yc_probe.so into build/yc_mul/probe/, then per case launches y-cruncher through the 2026-10-17 launch.gdb
(the helper takes over at its first raw multiply), attaches `perf record -p` to the pid, lets the helper loop the
product for PROBE_SECONDS on CPU 3 and buckets the samples by the function table of ../2026-10-20_yc_fftsize
(functions.tsv, from .eh_frame) and the module ranges found there. Run under both benchmark locks, CPUs 2-5;
not a bh timing (diagnostic only).
"""
import bisect
import collections
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(V4, 'build', 'yc_mul', 'probe')
LM = '/home/dev/bigint/libsbn_v3'
GDB = '/home/dev/bigint/libsbn_v3-u52/experiments/results/libsbn_bench_2026-10-17/build/int/drivers/yc_divrem/launch.gdb'
YC = '/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/Binaries/24-ZN5 ~ Komari'
YC_SHA = '828c5e5ac08b610eeb5f2aeaa9b939b96d2e44f2681a79f5bec7495cf28fbb23'
SECONDS = 2.0
# ../2026-10-20_yc_fftsize/README.md
RANGES = [
    (0x55e780, 0x5cbbc0, 'FFTv4 large-transform kernels'),
    (0x5d5a90, 0x5fbaf0, 'FFTv4 integer <-> FFT conversion'),
    (0x5fbaf0, 0x614290, 'FFTv4 small-transform kernels'),
    (0x55d600, 0x61b580, 'FFTv4 other (setup, plan, drivers)'),
    (0x7c0000, 0xa40000, 'integer/NTT region 1'),
    (0xb40000, 0x1040000, 'integer/NTT region 2'),
    (0x1040000, 0x1100000, 'basecase / low-level integer'),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def functions():
    starts, rows = [], []
    with open(os.path.join(HERE, '..', '2026-10-20_yc_fftsize', 'functions.tsv')) as f:
        next(f)
        for line in f:
            p = line.split('\t')
            starts.append(int(p[0], 16))
            rows.append((int(p[0], 16), int(p[1])))
    return starts, rows


def category(ip):
    for lo, hi, name in RANGES:
        if lo <= ip < hi:
            return name
    return 'other y-cruncher code'


def build():
    os.makedirs(OUT, exist_ok=True)
    so = os.path.join(OUT, 'yc_probe.so')
    subprocess.run(['clang++', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-march=x86-64-v3', '-fPIC', '-shared',
                    '-std=c++20', os.path.join(HERE, 'yc_probe.cpp'), '-o', so], check=True)
    return so


def launch(so, d, op, n, perf_args=('-e', 'cycles:u', '-F', '4999')):
    """Run the helper in a fresh y-cruncher process with `perf record PERF_ARGS -p pid` around its loop.
    Returns (perf.data path, the helper's records)."""
    os.makedirs(d, exist_ok=False)
    go = os.path.join(d, 'go')
    os.makedirs(os.path.join(d, 'yc'))  # y-cruncher's -o directory must exist
    env = dict(os.environ, YC_HELPER=so, YC_PIDFILE=os.path.join(d, 'pid.json'), YC_TD='1',
               YC_RESULT=os.path.join(d, 'probe.jsonl'), PROBE_OP=op, PROBE_N=str(n), PROBE_SECONDS=str(SECONDS),
               PROBE_CPU='3', PROBE_GO=go)
    cmd = ['gdb', '-q', '-nx', '-batch', '-x', GDB, '--args', YC, 'custom', 'sqrt:2', '-dec:1000000', '-hex:0', '-od:0',
           '-verify:0', '-mode:ram', '-TD:1', '-PF:none', '-MA:mmap', '-o', os.path.join(d, 'yc')]
    with open(os.path.join(d, 'launch.log'), 'w') as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)
    pid = json.load(open(os.path.join(d, 'pid.json')))['pid']
    data = os.path.join(d, 'perf.data')
    perf = subprocess.Popen(['taskset', '-c', '2', 'perf', 'record', '-q', *perf_args, '-p', str(pid), '-o', data],
                            stdout=subprocess.DEVNULL, stderr=open(os.path.join(d, 'perf.log'), 'w'))
    time.sleep(0.5)
    open(go, 'w').close()
    pidfd = os.pidfd_open(pid)
    import select
    select.select([pidfd], [], [], SECONDS + 30)
    os.close(pidfd)
    perf.wait(timeout=30)
    return data, [json.loads(l) for l in open(os.path.join(d, 'probe.jsonl'))]


def one(so, outdir, op, n, starts, rows):
    data, probe = launch(so, os.path.join(outdir, '%s-%d' % (op, n)), op, n)
    script = subprocess.run(['perf', 'script', '-i', data, '-F', 'ip,dso'], capture_output=True, text=True, check=True)
    cats, funcs, total = collections.Counter(), collections.Counter(), 0
    for line in script.stdout.splitlines():
        p = line.split()
        if len(p) < 2:
            continue
        total += 1
        ip, dso = int(p[0], 16), p[1]
        if 'Komari' not in line:
            cats['outside the binary: ' + os.path.basename(dso.strip('()'))] += 1
            continue
        cats[category(ip)] += 1
        i = bisect.bisect_right(starts, ip) - 1
        if i >= 0 and rows[i][0] <= ip < rows[i][0] + rows[i][1]:
            funcs['%#x+%d' % rows[i]] += 1
    loop = next(r for r in probe if r['kind'] == 'loop')
    return {'op': op, 'n': n, 'ns_per_call': loop['ns_per_call'], 'calls': loop['calls'], 'samples': total,
            'categories': {k: round(v / total, 4) for k, v in cats.most_common()},
            'top_functions': [(k, round(v / total, 4)) for k, v in funcs.most_common(12)],
            'functions': {k: v for k, v in funcs.most_common()},
            'plan': next(r for r in probe if r['kind'] == 'plan'),
            'list': [r for r in probe if r['kind'] == 'list']}


def main():
    outdir = os.path.abspath(sys.argv[1])
    if sha(YC) != YC_SHA:
        raise SystemExit('y-cruncher binary hash mismatch')
    so = build()
    starts, rows = functions()
    os.makedirs(outdir, exist_ok=True)
    res = []
    for c in sys.argv[2:]:
        op, n = c.split(':')
        r = one(so, outdir, op, int(n), starts, rows)
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ('list', 'functions')}), flush=True)
        with open(os.path.join(outdir, 'profile-%s-%d.json' % (op, int(n))), 'w') as f:
            json.dump({k: v for k, v in r.items() if k != 'list'}, f, indent=0)
    with open(os.path.join(outdir, 'list.json'), 'w') as f:
        json.dump(res[0]['list'], f, indent=0)


if __name__ == '__main__':
    main()
