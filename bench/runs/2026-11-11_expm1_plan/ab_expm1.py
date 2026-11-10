#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""R1b A/B of expm1 and sinh over paired random code layouts (bench/ab/README.md's method on ab_expm1.cpp; no
fp driver is an ab.py arm). README.md here has the commands and the result.

  ab_expm1.py link DIR A.a B.a [--rounds 5]  the timer's object once, then per round one seed (tools/layout.py order of
                                             every function of both archives and the timer) and both arms linked with it
                                             (run under both locks on CPUs 2-5)
  ab_expm1.py time DIR [--reps 7]            under bench/ab/ab.py pinned --cpu 3 (locks, pinned clock): the rounds' arms
                                             alternately (A B, B A, ...), each process from Tctl <= 50 C; arm b (the new
                                             library) also times the gap's cases ("gap": the old one dies there), after
                                             the common ones; every binary deleted after its process
  ab_expm1.py report DIR                     B / A per case (function, k, argument), median over rounds, its standard
                                             error and t; the verdict rule of bench/ab (3 % and |t| >= t(0.975)); the
                                             gap's cases (B only): their ns
"""
import argparse
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'bench/ab'))
sys.dont_write_bytecode = True
import layout  # noqa: E402

FLAGS = ['-O2', '-g', '-Wall', '-Wextra', '-Werror', '-Isrc', '-ffunction-sections', '-march=x86-64-v4', '-madx',
         '-mavx512ifma', '-mavx512vbmi', '-mavx512vbmi2', '-mavx512vpopcntdq', '-mpclmul', '-mvpclmulqdq', '-mtune=znver5',
         '-std=c++20', '-fno-exceptions', '-fno-rtti']
T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}


def link(a):
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    obj = d / 'ab_expm1.o'
    subprocess.run(['clang++', *FLAGS, '-c', str(HERE / 'ab_expm1.cpp'), '-o', str(obj)], cwd=ROOT, check=True)
    arms = {'a': Path(a.A).resolve(), 'b': Path(a.B).resolve()}
    names = layout.function_symbols([arms['a'], arms['b'], obj])
    rng = random.SystemRandom()
    seeds = []
    for r in range(1, a.rounds + 1):
        seed = rng.randrange(1, 2 ** 31)
        order = d / f'order{r}.txt'
        layout.write_order(seed, names, order)
        for arm, lib in arms.items():
            subprocess.run(['clang++', '-fuse-ld=lld', str(obj), str(lib), '-pthread', '-lm',
                            f'-Wl,--symbol-ordering-file={order}', *layout.LINK_FLAGS, '-o', str(d / f'{arm}{r}')], check=True)
        order.unlink()
        seeds.append({'round': r, 'seed': seed})
    obj.unlink()
    ident = {arm: {'archive': str(lib), 'sha256': subprocess.check_output(['sha256sum', str(lib)], text=True).split()[0]}
             for arm, lib in arms.items()}
    (d / 'arms.json').write_text(json.dumps({'arms': ident, 'seeds': seeds}, indent=1) + '\n')


def time_(a):
    import ab  # bench/ab/ab.py: cool()
    d = Path(a.dir)
    rounds = len(json.loads((d / 'arms.json').read_text())['seeds'])
    waits = []
    for r in range(1, rounds + 1):
        for arm in (('a', 'b') if r % 2 else ('b', 'a')):
            waits.append(round(ab.cool(50), 2))
            exe = d / f'{arm}{r}'
            with open(d / f'{arm}_{r:02d}.txt', 'w') as f:
                subprocess.run([str(exe), str(a.reps)] + (['gap'] if arm == 'b' else []), stdout=f, check=True)
            exe.unlink()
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

    lines = [f'rounds {rounds}; B / A = new / old per case, the median over rounds',
             '| function | k | argument | A ns | B ns | B / A | SE | t | verdict |', '|---|---|---|---|---|---|---|---|---|']
    per_fn = {}
    for case in A[0]:
        fn, k, arg = case.split()
        per_round = [B[r][case] / A[r][case] for r in range(rounds)]
        per_fn.setdefault(fn, []).append(per_round)
        m, se, t, v = stats(per_round)
        an = statistics.median(A[r][case] for r in range(rounds))
        bn = statistics.median(B[r][case] for r in range(rounds))
        lines.append(f'| {fn} | {k[1:]} | {arg} | {an:.1f} | {bn:.1f} | {m:.3f} | {se:.3f} | {t:+.2f} | {v} |')
    lines.append('')
    lines.append('| function (all cases) | B / A | SE | t | verdict |')
    lines.append('|---|---|---|---|---|')
    allr = []
    for fn, rows in per_fn.items():
        per_round = [math.exp(statistics.fmean(math.log(row[r]) for row in rows)) for r in range(rounds)]
        allr.append(per_round)
        m, se, t, v = stats(per_round)
        lines.append(f'| {fn} | {m:.3f} | {se:.3f} | {t:+.2f} | {v} |')
    per_round = [math.exp(statistics.fmean(math.log(row[r]) for row in allr)) for r in range(rounds)]
    m, se, t, v = stats(per_round)
    lines.append(f'| all | {m:.3f} | {se:.3f} | {t:+.2f} | {v} |')
    gap = [c for c in B[0] if c not in A[0]]
    if gap:
        lines.append('')
        lines.append('the gap (B only: the old library dies there): median ns over rounds (min .. max)')
        lines.append('| function | k | argument | B ns | range |')
        lines.append('|---|---|---|---|---|')
        for case in gap:
            fn, k, arg = case.split()
            v = [B[r][case] for r in range(rounds)]
            lines.append(f'| {fn} | {k[1:]} | {arg} | {statistics.median(v):.1f} | {min(v):.1f} .. {max(v):.1f} |')
    text = '\n'.join(lines) + '\n'
    (d / 'report.md').write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('link')
    p.add_argument('dir'), p.add_argument('A'), p.add_argument('B'), p.add_argument('--rounds', type=int, default=5)
    p = sub.add_parser('time')
    p.add_argument('dir'), p.add_argument('--reps', type=int, default=7)
    p = sub.add_parser('report')
    p.add_argument('dir')
    a = ap.parse_args()
    {'link': link, 'time': time_, 'report': report}[a.cmd](a)


if __name__ == '__main__':
    main()
