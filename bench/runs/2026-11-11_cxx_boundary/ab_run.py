#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""R3 A/B over paired random code layouts (bench/ab's method; R2's ab_run.py, bench/runs/2026-11-11_backstops) for this
run's timers: scope_ab.cpp, pilot_ab.cpp, ball_ab.cpp. The one change: the timer is compiled once per arm, against that
arm's own tree (its headers: the old Ball operators return values, the new ones proxies), and both objects' functions
take part in the layout. README.md here has the commands and results.

  ab_run.py link DIR TIMER.cpp A_TREE A.a B_TREE B.a [--rounds 5]
        the timer's object per arm (-I<tree>/src), then per round one seed (tools/layout.py order of every function of
        both archives and both objects) and both arms linked with it (run under both locks on CPUs 2-5)
  ab_run.py time DIR --cpus LIST [--reps 7] [--arg-cpus] [--args A1,A2]
        under both locks, the clock pinned at bh's freq_pin on LIST and its SMT siblings (bh/freqpin.py), quiet.py on LIST
        first: the rounds' arms alternately (A B, B A, ...), each process from Tctl <= 50 C, run as
        `taskset -c LIST TIMER REPS [ARGS]`; every binary deleted after its process
  ab_run.py report DIR      B / A per case, median over rounds, its standard error and t; the verdict rule of bench/ab
                            (3 % and |t| >= t(0.975)); per family (the case's first word) and all
"""
import argparse
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'bench/ab'))
sys.dont_write_bytecode = True
import layout  # noqa: E402

FLAGS = ['-O2', '-g', '-Wall', '-Wextra', '-Werror', '-ffunction-sections', '-march=x86-64-v4', '-madx',
         '-mavx512ifma', '-mavx512vbmi', '-mavx512vbmi2', '-mavx512vpopcntdq', '-mpclmul', '-mvpclmulqdq', '-mtune=znver5',
         '-std=c++20', '-fno-exceptions', '-fno-rtti']
T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}


def link(a):
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    arms = {'a': Path(a.A).resolve(), 'b': Path(a.B).resolve()}
    trees = {'a': Path(a.A_tree).resolve(), 'b': Path(a.B_tree).resolve()}
    objs = {}
    for arm in arms:
        objs[arm] = d / f'timer_{arm}.o'
        subprocess.run(['clang++', *FLAGS, f'-I{trees[arm] / "src"}', '-c', str(Path(a.timer).resolve()), '-o',
                        str(objs[arm])], cwd=ROOT, check=True)
    names = layout.function_symbols([arms['a'], arms['b'], objs['a'], objs['b']])
    rng = random.SystemRandom()
    seeds = []
    for r in range(1, a.rounds + 1):
        seed = rng.randrange(1, 2 ** 31)
        order = d / f'order{r}.txt'
        layout.write_order(seed, names, order)
        for arm, lib in arms.items():
            subprocess.run(['clang++', '-fuse-ld=lld', str(objs[arm]), str(lib), '-pthread', '-lm',
                            f'-Wl,--symbol-ordering-file={order}', *layout.LINK_FLAGS, '-o', str(d / f'{arm}{r}')], check=True)
        order.unlink()
        seeds.append({'round': r, 'seed': seed})
    for o in objs.values():
        o.unlink()
    ident = {arm: {'archive': str(lib), 'tree': str(trees[arm]),
                   'sha256': subprocess.check_output(['sha256sum', str(lib)], text=True).split()[0]}
             for arm, lib in arms.items()}
    (d / 'arms.json').write_text(json.dumps({'timer': str(a.timer), 'arms': ident, 'seeds': seeds}, indent=1) + '\n')


def cpus_of(arg):
    out = []
    for part in arg.split(','):
        lo, _, hi = part.partition('-')
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def time_(a):
    import ab  # bench/ab/ab.py: locks(), cool()
    sys.path.insert(0, '/home/dev/bigint/bh')
    from bh import freqpin, runner as bhrunner
    d = Path(a.dir)
    rounds = len(json.loads((d / 'arms.json').read_text())['seeds'])
    cpus = cpus_of(a.cpus)
    held = ab.locks()
    pin = freqpin.Pin(bhrunner.load_config()['freq_pin'], cpus)
    waits = []
    try:
        pin.apply()
        clock = dict(pin.info(), label=pin.label(), timing_cpus=cpus)
        (d / 'clock.json').write_text(json.dumps(clock) + '\n')
        q = subprocess.run([sys.executable, '-B', str(ROOT / 'bench/runs/2026-10-31_gcd/quiet.py'),
                            ','.join(map(str, cpus))], capture_output=True, text=True,
                           env={'QUIET_N': '10' if len(cpus) >= 16 else '5', 'PATH': '/usr/bin:/bin'})
        (d / 'quiet.txt').write_text(q.stdout)
        print(f'{clock["label"]} on {clock["cpus"]}; {q.stdout.strip()}', flush=True)
        listed = ','.join(map(str, cpus))
        for r in range(1, rounds + 1):
            for arm in (('a', 'b') if r % 2 else ('b', 'a')):
                waits.append(round(ab.cool(50), 2))
                exe = d / f'{arm}{r}'
                cmd = ['taskset', '-c', listed, str(exe), str(a.reps)] + ([listed] if a.arg_cpus else []) + \
                      (a.args.split(',') if a.args else [])
                with open(d / f'{arm}_{r:02d}.txt', 'w') as f:
                    subprocess.run(cmd, stdout=f, check=True)
                exe.unlink()
            print(f'round {r}/{rounds}', flush=True)
    finally:
        try:
            pin.restore()
        finally:
            for f in held:
                f.close()
    (d / 'cool_waits.json').write_text(json.dumps(waits) + '\n')


def load(f):
    out = {}
    for line in Path(f).read_text().splitlines():
        case, ns = line.split('\t')
        out[case] = float(ns)
    return out


def report(a):
    d = Path(a.dir)
    rounds = len(json.loads((d / 'arms.json').read_text())['seeds'])
    A = [load(d / f'a_{r:02d}.txt') for r in range(1, rounds + 1)]
    B = [load(d / f'b_{r:02d}.txt') for r in range(1, rounds + 1)]
    tcrit = T975.get(rounds - 1, 2.0)

    def stats(per_round):
        m = statistics.median(per_round)
        se = statistics.stdev(per_round) / math.sqrt(len(per_round)) if len(per_round) > 1 else 0.0
        mean = statistics.fmean(per_round)
        t = (mean - 1) / se if se > 0 else 0.0
        verdict = 'SLOWER' if m - 1 >= 0.03 and t >= tcrit else 'FASTER' if 1 - m >= 0.03 and t <= -tcrit else '-'
        return m, se, t, verdict

    lines = [f'rounds {rounds}; B / A per case (median over rounds); A ns, B ns: medians over rounds',
             '| case | A ns | B ns | B / A | SE | t | verdict |', '|---|---|---|---|---|---|---|']
    fams = {}
    for c in A[0]:
        per_round = [B[r][c] / A[r][c] for r in range(rounds)]
        fams.setdefault(c.split()[0], []).append(per_round)
        m, se, t, v = stats(per_round)
        an = statistics.median(A[r][c] for r in range(rounds))
        bn = statistics.median(B[r][c] for r in range(rounds))
        lines.append(f'| {c} | {an:.1f} | {bn:.1f} | {m:.3f} | {se:.3f} | {t:+.2f} | {v} |')
    lines += ['', '| family | B / A | SE | t | verdict |', '|---|---|---|---|---|']
    allr = []
    for fam, rows in fams.items():
        per_round = [math.exp(statistics.fmean(math.log(row[r]) for row in rows)) for r in range(rounds)]
        allr.append(per_round)
        m, se, t, v = stats(per_round)
        lines.append(f'| {fam} | {m:.3f} | {se:.3f} | {t:+.2f} | {v} |')
    per_round = [math.exp(statistics.fmean(math.log(row[r]) for row in allr)) for r in range(rounds)]
    m, se, t, v = stats(per_round)
    lines.append(f'| all | {m:.3f} | {se:.3f} | {t:+.2f} | {v} |')
    text = '\n'.join(lines) + '\n'
    (d / 'report.md').write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('link')
    p.add_argument('dir'), p.add_argument('timer'), p.add_argument('A_tree'), p.add_argument('A'), p.add_argument('B_tree')
    p.add_argument('B')
    p.add_argument('--rounds', type=int, default=5)
    p = sub.add_parser('time')
    p.add_argument('dir'), p.add_argument('--cpus', required=True), p.add_argument('--reps', type=int, default=7)
    p.add_argument('--arg-cpus', action='store_true')
    p.add_argument('--args', default='')
    p = sub.add_parser('report')
    p.add_argument('dir')
    a = ap.parse_args()
    {'link': link, 'time': time_, 'report': report}[a.cmd](a)


if __name__ == '__main__':
    main()
