#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""SMT throughput and energy per product, v4 against y-cruncher (README §2).

usage: smt.py OUTDIR op:n [op:n ...]      (under ab.py pinned --cpu 3: both locks, CPUs 3 and 19 pinned, fans held)

Per case and library, alternating, REPS times: one process looping the product on CPU 3, then two at once on CPU 3
and its SMT sibling 19 (y-cruncher through the launch.gdb helper of ../2026-10-21_yc_mul, v4 through v4_probe). Every
run starts at Tctl <= 50 C. Power: the APU's package power (amdgpu hwmon PPT, readable without privileges; RAPL needs
root), sampled every 20 ms in the middle of the loop, less the idle power measured right before. Energy per product =
(busy - idle power) x seconds / products."""
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '2026-10-21_yc_mul'))
import probe  # noqa: E402

SECONDS = 2.0
REPS = 3
SIB = {3: 19}


def hwmon(name):
    for h in glob.glob('/sys/class/hwmon/hwmon*'):
        if open(os.path.join(h, 'name')).read().strip() == name:
            return h
    raise SystemExit('no hwmon ' + name)


PPT = os.path.join(hwmon('amdgpu'), 'power1_input')
TCTL = os.path.join(hwmon('k10temp'), 'temp1_input')


def watts():
    return int(open(PPT).read()) / 1e6


def cool(limit=50.0, timeout=60):
    t = time.monotonic()
    while int(open(TCTL).read()) > limit * 1000 and time.monotonic() - t < timeout:
        time.sleep(0.25)


def sample(seconds, skip=0.6, tail=0.4):
    """power samples between skip and seconds - tail after now"""
    t0 = time.monotonic()
    out = []
    while time.monotonic() - t0 < seconds - tail:
        if time.monotonic() - t0 >= skip:
            out.append(watts())
        time.sleep(0.02)
    return out


def v4_run(v4, op, n, cpus):
    procs = [subprocess.Popen(['taskset', '-c', str(c), v4, op, str(n), str(SECONDS)], stdout=subprocess.PIPE, text=True)
             for c in cpus]
    p = sample(SECONDS)
    loops = [json.loads(pr.communicate()[0].strip().splitlines()[-1]) for pr in procs]
    return loops, p


def yc_run(so, d, op, n, cpus):
    gos, results, pids = [], [], []
    for c in cpus:
        dd = os.path.join(d, 'cpu%d' % c)
        os.makedirs(os.path.join(dd, 'yc'))
        go = os.path.join(dd, 'go')
        env = dict(os.environ, YC_HELPER=so, YC_PIDFILE=os.path.join(dd, 'pid.json'), YC_TD='1',
                   YC_RESULT=os.path.join(dd, 'probe.jsonl'), PROBE_OP=op, PROBE_N=str(n), PROBE_SECONDS=str(SECONDS),
                   PROBE_CPU=str(c), PROBE_GO=go)
        cmd = ['gdb', '-q', '-nx', '-batch', '-x', probe.GDB, '--args', probe.YC, 'custom', 'sqrt:2', '-dec:1000000',
               '-hex:0', '-od:0', '-verify:0', '-mode:ram', '-TD:1', '-PF:none', '-MA:mmap', '-o', os.path.join(dd, 'yc')]
        with open(os.path.join(dd, 'launch.log'), 'w') as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)
        pids.append(json.load(open(os.path.join(dd, 'pid.json')))['pid'])
        gos.append(go)
        results.append(os.path.join(dd, 'probe.jsonl'))
    time.sleep(0.3)
    cool()
    idle = statistics.median(sample(1.2, skip=0.2, tail=0.0))
    for g in gos:
        open(g, 'w').close()
    p = sample(SECONDS)
    for pid in pids:
        while os.path.exists('/proc/%d' % pid):
            time.sleep(0.05)
    loops = [next(json.loads(l) for l in open(r) if '"loop"' in l) for r in results]
    return loops, p, idle


def main():
    outdir = os.path.abspath(sys.argv[1])
    os.makedirs(outdir, exist_ok=True)
    so = probe.build()
    v4 = os.path.join(probe.OUT, 'v4_probe')
    subprocess.run(['clang++', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-Isrc', '-march=x86-64-v4', '-madx',
                    '-mavx512ifma', '-mavx512vbmi', '-mavx512vbmi2', '-mavx512vpopcntdq', '-mpclmul', '-mvpclmulqdq',
                    '-mtune=znver5', '-std=c++20', '-fno-exceptions', '-fno-rtti',
                    os.path.join(HERE, '..', '2026-10-21_yc_mul', 'v4_probe.cpp'), 'build/native/libsbn4.a', '-pthread',
                    '-o', v4], check=True, cwd=probe.V4)
    rows = []
    try:
        for c in sys.argv[2:]:
            op, n = c.split(':')
            n = int(n)
            for rep in range(REPS):
                for lib in ('v4', 'yc'):
                    for cpus in ([3], [3, SIB[3]]):
                        if lib == 'v4':
                            cool()
                            idle = statistics.median(sample(1.2, skip=0.2, tail=0.0))
                            loops, p = v4_run(v4, op, n, cpus)
                        else:
                            loops, p, idle = yc_run(so, os.path.join(outdir, '%s-%d-%d-%d' % (op, n, rep, len(cpus))),
                                                    op, n, cpus)
                        calls = sum(l['calls'] for l in loops)
                        busy = statistics.median(p)
                        r = {'lib': lib, 'op': op, 'n': n, 'rep': rep, 'threads': len(cpus),
                             'ns_per_call': [l['ns_per_call'] for l in loops], 'calls': calls,
                             'products_per_s': sum(1e9 / l['ns_per_call'] for l in loops),
                             'idle_w': idle, 'busy_w': busy, 'samples': len(p), 'distinct_samples': len(set(p)),
                             'uj_per_product': (busy - idle) * 1e6 / sum(1e9 / l['ns_per_call'] for l in loops)}
                        rows.append(r)
                        print(json.dumps(r), flush=True)
    finally:
        with open(os.path.join(outdir, 'smt.json'), 'w') as f:
            json.dump(rows, f, indent=0)
        shutil.move(v4, os.path.join(outdir, "v4_probe.discard"))   # no kept binaries: the caller moves OUTDIR aside


if __name__ == '__main__':
    main()
