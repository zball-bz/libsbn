#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Library A/B over random code layouts (2026-10-21; why: bench/runs/2026-10-21_layout).

The same code runs a few per cent faster or slower per route depending on where the linker puts it
(a PQ16 route's hot code is larger than the op cache), and a user's link puts the library anywhere.
So a comparison is a mean over layouts: every round draws a seed and orders all library and driver
functions by hash(seed, name) (lld --symbol-ordering-file; the library is compiled with
-ffunction-sections, config/toolchain.json); both arms link with that order (about 0.06 s), so the
functions they share keep the same relative order and only what the change itself moves differs
(common random numbers: the layout noise the arms share cancels in the round's ratio). Drivers are
deleted after their process. --unpaired: an independent lld --shuffle-sections seed per process.

  ab.py arm NAME [--rev REV]   the production driver's link inputs (library archive, driver objects,
                               routes of the compiled tuning table) from the working tree, or from a
                               git revision built in a temporary worktree, into build/ab/NAME
  ab.py run A B [--rounds 5] [--set all|strat|FILE] [--out DIR] [--cpu 3] [--unpaired]
                               alternate the arms (A B, B A, ...), one fresh layout per round, under
                               both benchmark locks; then the report
  ab.py report DIR [--band 0.02] [--points]
                               B / A per route family (rounds paired) and per size band; --points: per point too
  ab.py pinned [--cpu 3] -- CMD   one probe command under run's conditions (locks, pinned clock, cool start)
  ab.py strat ARM              rewrite bench/ab/req_all.tsv from the newest mul-v4-service spec and
                               bench/ab/req_strat.tsv (a few points per route family) from ARM's routes

Frequency (2026-10-21, bench/runs/2026-10-21_layout): single-core boost moves 1.5-2 % between processes
(temperature: back-to-back processes settle near 70 C, about 1.5 % slower than a cold start; and boost
itself). Every process therefore starts at <= --cool C (Tctl, k10temp; about 1-2 s of waiting) and runs
under perf stat (cycles, task-clock): for points up to --norm-max limbs per operand the ratios compare
cycles (time x the process's mean frequency), which halves the process noise there; above it the code is
memory-bound and does not follow the core clock, so those compare time.

Clock (2026-10-21, owner): the timing CPU and its SMT sibling run pinned at bh's host.json freq_pin clock
(bh/freqpin.py: amd-pstate passive, min = max; fans held), restored afterwards; --no-pin opts out. With a pinned
clock the cycle comparison above changes nothing but stays as a check.

Noise (2026-10-21, A/A runs in bench/runs/2026-10-21_layout): unpaired random layouts move the whole
set +-3-4 % per process; with paired layouts (identical binaries) a route family still moves +-2-3 %
per process (data placement, physical pages). Five rounds therefore resolve about 1 % on the whole set
and about 3 % on one route family. Verdict per route family, from the per-round ratios (geomean over
the family's points of B / A):
  -        |median - 1| < band (3 %) or |t| < t(0.975, rounds - 1): within the noise, no further work
  FASTER / SLOWER   beyond both: a candidate; act on it only if a second run repeats it
"""
import argparse
import fcntl
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import layout  # noqa: E402  the function orders, shared with tools/build.py
HERE = Path(__file__).resolve().parent
ARMS = ROOT / 'build/ab'
DRIVER = 'perf_mul_v4'
WRAPPED = ['malloc', 'calloc', 'realloc', 'free', 'aligned_alloc', 'posix_memalign',
           'mmap', 'munmap', 'mprotect', 'mlock', 'madvise']   # tools/build.py WRAPPED
TCRIT = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}   # t(0.975, n - 1)
BANDS = [(128, 263), (264, 512), (513, 1024), (1025, 2048), (2049, 4096), (4097, 8192), (8193, 16384),
         (16385, 32768), (32769, 74368), (74369, 131072)]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def locks():
    cfg = json.loads((ROOT / 'config/toolchain.json').read_text())
    held = []
    for p in cfg['locks']['order']:
        f = open(p, 'a')
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'waiting for {p}', flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        held.append(f)
    return held


# ---------------------------------------------------------------- arms
def driver_spec(tree):
    spec = json.loads((tree / 'config/bench.json').read_text())
    return next(d for d in spec['drivers'] if d['name'] == DRIVER)


def arm(args):
    dst = ARMS / args.name
    if dst.exists():
        sys.exit(f'{dst} exists (an arm is built once; pick a new name)')
    tree, wt = ROOT, None
    patched = False
    if args.rev:
        wt = Path(tempfile.mkdtemp(prefix='ab-src-', dir=ARMS.parent if ARMS.parent.exists() else None))
        shutil.rmtree(wt)
        sh(['git', '-C', str(ROOT), 'worktree', 'add', '-q', '--detach', str(wt), args.rev])
        tree = wt
        # one section per function, as in the current toolchain config (the same code either way)
        tc = tree / 'config/toolchain.json'
        cfg = json.loads(tc.read_text())
        if '-ffunction-sections' not in cfg['common_flags']:
            cfg['common_flags'].append('-ffunction-sections')
            tc.write_text(json.dumps(cfg, indent=2) + '\n')
            patched = True
    try:
        py = [sys.executable, '-B', str(tree / 'tools/build.py')]
        cpus = ['taskset', '-c', '2-5']
        sh(cpus + py + ['bench', '--only', DRIVER], cwd=tree)
        nd = Path(tempfile.mkdtemp(prefix='ab-nd-'))
        sh(cpus + py + ['ndjson', '--out', str(nd)], cwd=tree, stdout=subprocess.DEVNULL)
        src = re.search(r'tuning_source = "([^"]*)"', (tree / 'src/gen/tuning_default.hpp').read_text()).group(1)
        routes = subprocess.run([str(nd / 'tune'), 'show', str(tree / src)], check=True, capture_output=True,
                                text=True).stdout
        shutil.rmtree(nd)
        d = driver_spec(tree)
        (dst / 'obj').mkdir(parents=True)
        objs = []
        for i, s in enumerate(d['sources']):
            path = s if isinstance(s, str) else s['path']
            o = dst / 'obj' / f'{i}-{Path(path).name}.o'
            shutil.copy2(tree / 'build/native/obj/bench' / (path + '.o'), o)
            objs.append(o.name)
        shutil.copy2(tree / 'build/native/libsbn4.a', dst / 'libsbn4.a')
        extra = []
        for i, a in enumerate(d.get('link_archives', [])):
            try:
                os.link(a, dst / f'extra{i}.a')   # a hard link keeps this content if the source is rebuilt
            except OSError:
                shutil.copy2(a, dst / f'extra{i}.a')
            extra.append(f'extra{i}.a')
        (dst / 'routes.txt').write_text(routes)
        syms = layout.function_symbols([dst / 'libsbn4.a'] + [dst / 'obj' / o for o in objs])
        (dst / 'symbols.txt').write_text(''.join(x + '\n' for x in sorted(syms)))
        rev = subprocess.run(['git', '-C', str(tree), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                             text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(tree), 'status', '--porcelain', '--untracked-files=no'],
                                    capture_output=True, text=True).stdout.strip())
        import hashlib
        ident = {'name': args.name, 'rev': rev, 'dirty_tree': dirty and not patched, 'function_sections_patched': patched,
                 'library_sha256': hashlib.sha256((dst / 'libsbn4.a').read_bytes()).hexdigest(),
                 'tuning': src, 'objects': objs, 'extra_archives': extra, 'wrap': bool(d.get('wrap_allocations')),
                 'link_flags': d.get('link_flags', [])}
        (dst / 'arm.json').write_text(json.dumps(ident, indent=1) + '\n')
        print(f'arm {args.name}: rev {rev}{" (+ working tree changes)" if ident["dirty_tree"] else ""}, '
              f'library {ident["library_sha256"][:16]}, tuning {src}')
    finally:
        if wt:
            sh(['git', '-C', str(ROOT), 'worktree', 'remove', '--force', str(wt)])


def tctl_path():
    for h in Path('/sys/class/hwmon').iterdir():
        try:
            if (h / 'name').read_text().strip() == 'k10temp':
                return h / 'temp1_input'
        except OSError:
            pass
    return None


def cool(limit_c, timeout_s=60):
    """wait until Tctl <= limit_c (the hot spot drops in 1-2 s once the core idles); returns the wait"""
    t, p = time.monotonic(), tctl_path()
    while p and limit_c and int(p.read_text()) > 1000 * limit_c and time.monotonic() - t < timeout_s:
        time.sleep(0.25)
    return time.monotonic() - t


def link(armdir, order, exe):
    """order: an ordering file (paired) or an int seed for lld --shuffle-sections (unpaired)"""
    a = json.loads((armdir / 'arm.json').read_text())
    wrap = [f'-Wl,--wrap={w}' for w in WRAPPED] if a['wrap'] else []
    lay = [f'-Wl,--shuffle-sections=.text*={order}'] if isinstance(order, int) else \
          [f'-Wl,--symbol-ordering-file={order}', *layout.LINK_FLAGS]
    sh(['clang++', '-fuse-ld=lld', *wrap, *[str(armdir / 'obj' / o) for o in a['objects']], str(armdir / 'libsbn4.a'),
        *[str(armdir / e) for e in a['extra_archives']], '-pthread', '-lm', *a['link_flags'], *lay, '-o', str(exe)])


def ordering(seed, names, path):
    layout.write_order(seed, names, path)


# ---------------------------------------------------------------- run
def request_file(s):
    return HERE / f'req_{s}.tsv' if s in ('strat', 'all') else Path(s)


def run(args):
    A, B = ARMS / args.a, ARMS / args.b
    for d in (A, B):
        if not (d / 'arm.json').exists():
            sys.exit(f'no arm {d} (ab.py arm NAME)')
    req = request_file(args.set)
    out = Path(args.out) if args.out else ARMS / 'runs' / f'{args.a}-vs-{args.b}-{time.strftime("%m%d-%H%M%S")}'
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(req, out / 'requests.tsv')
    for name, d in (('a', A), ('b', B)):
        shutil.copy2(d / 'arm.json', out / f'arm-{name}.json')
        shutil.copy2(d / 'routes.txt', out / f'routes-{name}.txt')
    rng = random.SystemRandom()
    seeds = []
    sys.path.insert(0, '/home/dev/bigint/bh')
    from bh import freqpin, runner as bhrunner
    pc = bhrunner.load_config().get('freq_pin')
    pin = freqpin.Pin(pc, [args.cpu]) if pc and not args.no_pin else None
    names = set((A / 'symbols.txt').read_text().split()) | set((B / 'symbols.txt').read_text().split())
    held = locks()
    t0 = time.monotonic()
    try:
        if pin:
            pin.apply()
            (out / 'clock.json').write_text(json.dumps(dict(pin.info(), label=pin.label())) + '\n')
            print(f'clock {pin.label()} on cpus {pin.info()["cpus"]}', flush=True)
        with tempfile.TemporaryDirectory(prefix='ab-drv-') as tmp:
            for r in range(1, args.rounds + 1):
                seed = rng.randrange(1, 2 ** 31)
                order = Path(tmp) / f'order{r}.txt'
                if not args.unpaired:
                    ordering(seed, names, order)
                for name, d in ((('a', A), ('b', B)) if r % 2 else (('b', B), ('a', A))):
                    if args.unpaired:
                        seed = rng.randrange(1, 2 ** 31)
                    exe = Path(tmp) / f'{name}{r}'
                    link(d, seed if args.unpaired else order, exe)
                    waited = cool(args.cool)
                    with open(out / f'{name}_{r:02d}.out', 'w') as f:
                        env = dict(os.environ, SBN_PERF_CPU=str(args.cpu))
                        subprocess.run(['perf', 'stat', '-x,', '-e', 'cycles,task-clock', '-o',
                                        str(out / f'{name}_{r:02d}.perf'), 'taskset', '-c', str(args.cpu), str(exe),
                                        '--run', str(req), '600'], stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
                    exe.unlink()
                    seeds.append({'arm': name, 'round': r, 'seed': seed, 'paired': not args.unpaired,
                                  'cool_wait_s': round(waited, 2)})
                print(f'round {r}/{args.rounds} done ({time.monotonic() - t0:.0f} s)', flush=True)
    finally:
        if pin:
            pin.restore()
        for f in held:
            f.close()
    (out / 'seeds.json').write_text(json.dumps(seeds, indent=1) + '\n')
    print(f'raw output: {out}')
    report(argparse.Namespace(dir=str(out), band=args.band, quiet=args.quiet, norm_max=args.norm_max,
                              points=args.points))


def pinned(args):
    """one probe command under the timing conditions of run: both locks, the pinned clock, Tctl <= --cool"""
    cmd = args.cmd[1:] if args.cmd[:1] == ['--'] else args.cmd
    if not cmd:
        sys.exit('ab.py pinned [--cpu 3] [--cool 50] -- CMD ...')
    sys.path.insert(0, '/home/dev/bigint/bh')
    from bh import freqpin, runner as bhrunner
    pc = bhrunner.load_config().get('freq_pin')
    pin = freqpin.Pin(pc, [args.cpu]) if pc and not args.no_pin else None
    held = locks()
    try:
        if pin:
            pin.apply()
            print(f'clock {pin.label()} on cpus {pin.info()["cpus"]}', file=sys.stderr, flush=True)
        cool(args.cool)
        rc = subprocess.run(['taskset', '-c', str(args.cpu), *cmd]).returncode
    finally:
        if pin:
            pin.restore()
        for f in held:
            f.close()
    sys.exit(rc)


# ---------------------------------------------------------------- report
def parse_routes(path):
    routes = {'mul': [], 'sqr': []}
    op = None
    for line in open(path):
        m = re.match(r'(mul|sqr):', line)
        if m:
            op = m.group(1)
            continue
        if line.startswith(('mullo', 'sqrlo')):
            op = None
        m = re.match(r'\s+(\d+) \.\.\s+(\d*)\s+(\S.*)', line)
        if m and op:
            routes[op].append((int(m.group(1)), int(m.group(2)) if m.group(2) else 1 << 62, m.group(3).strip()))
    return routes


def route_of(routes, op, total):
    return next((r for lo, hi, r in routes[op] if lo <= total <= hi), '?')


def family(route):
    m = re.search(r'((?:pfa|ct)-\d+[ub]-M\d)', route)
    if m:
        return ('fold ' if route.startswith('fold') else '') + m.group(1)
    return route.split()[0]


def load(f):
    d = {}
    for line in open(f):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('kind') == 'sample' and r.get('status') == 'ok':
            d.setdefault(r['case_id'], []).append(r['ns_per_call'])
    return {k: statistics.median(v) for k, v in d.items()}


def ghz(f):
    """mean frequency of the process while it ran (perf stat cycles / task-clock), or None"""
    try:
        v = {}
        for line in open(f):
            p = line.strip().split(',')
            if len(p) > 2:
                try:
                    v[p[2].split(':')[0]] = float(p[0])
                except ValueError:
                    pass
        return v['cycles'] / (v['task-clock'] * 1e6)
    except (OSError, KeyError, ZeroDivisionError):
        return None


def gmean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')


def report(args):
    d = Path(args.dir)
    cases = {}
    for line in open(d / 'requests.tsv'):
        p = line.split()
        cases[p[0]] = (p[1], int(p[2]), int(p[3]))
    ra, rb = parse_routes(d / 'routes-a.txt'), parse_routes(d / 'routes-b.txt')
    key = lambda f: int(re.search(r'_(\d+)\.out$', str(f)).group(1))
    A = [load(f) for f in sorted(d.glob('a_*.out'), key=key)]
    B = [load(f) for f in sorted(d.glob('b_*.out'), key=key)]
    n = min(len(A), len(B))
    GA = [ghz(f.with_suffix('.perf')) for f in sorted(d.glob('a_*.out'), key=key)][:n]
    GB = [ghz(f.with_suffix('.perf')) for f in sorted(d.glob('b_*.out'), key=key)][:n]
    freq = all(GA) and all(GB) and args.norm_max > 0

    def ratio(r, c):   # B / A in round r: cycles up to norm_max limbs per operand, else time
        x = B[r][c] / A[r][c]
        return x * GB[r] / GA[r] if freq and cases[c][1] <= args.norm_max else x
    arms = [json.loads((d / f'arm-{x}.json').read_text()) for x in 'ab']
    seeds = json.loads((d / 'seeds.json').read_text()) if (d / 'seeds.json').exists() else []
    paired = 'paired' if seeds and seeds[0].get('paired') else 'unpaired'
    clock = json.loads((d / 'clock.json').read_text())['label'] if (d / 'clock.json').exists() else 'clock free'
    print(f'{arms[1]["name"]} / {arms[0]["name"]}: {n} rounds, one random layout per round ({paired}), {clock}; '
          f'band {args.band:.1%}')
    print(f'  a: rev {arms[0]["rev"]} library {arms[0]["library_sha256"][:16]}; '
          f'b: rev {arms[1]["rev"]} library {arms[1]["library_sha256"][:16]}')
    if freq:
        print(f'  process GHz a {" ".join(f"{x:.3f}" for x in GA)}; b {" ".join(f"{x:.3f}" for x in GB)}; '
              f'n <= {args.norm_max} compared in cycles, above in time')
    moved = []
    for op in ('mul', 'sqr'):
        fams = {}
        for cid, (o, an, bn) in cases.items():
            if o != op or not all(cid in A[r] and cid in B[r] for r in range(n)):
                continue
            ro, rn = route_of(ra, op, an + bn), route_of(rb, op, an + bn)
            if ro != rn:
                moved.append(f'{op} {an}: {ro} -> {rn}')
            fams.setdefault(family(ro), []).append(cid)
        print(f'{op}:')
        print(f'  {"route family (of a)":22s} {"pts":>3s}  {"b/a":>6s}  {"rounds":>13s}  {"t":>5s}  verdict')
        for f, cs in sorted(fams.items(), key=lambda x: min(cases[c][1] for c in x[1])):
            per = [gmean([ratio(r, c) for c in cs]) for r in range(n)]
            med = statistics.median(per)
            lg = [math.log(x) for x in per]
            t = statistics.mean(lg) / (statistics.stdev(lg) / math.sqrt(n)) if n > 1 and statistics.stdev(lg) > 0 else 0.0
            v = ('SLOWER' if med > 1 else 'FASTER') if abs(med - 1) >= args.band and abs(t) >= TCRIT.get(n, 2.0) else '-'
            if v != '-' or not args.quiet:
                print(f'  {f:22s} {len(cs):3d}  {med:6.3f}  {min(per):6.3f}..{max(per):5.3f}  {t:5.1f}  {v}')
        allc = [c for cs in fams.values() for c in cs]

        def band_stat(cs):   # median over rounds of the per-round geomean, and its standard error
            per = [gmean([ratio(r, c) for c in cs]) for r in range(n)]
            se = statistics.stdev([math.log(x) for x in per]) / math.sqrt(n) if n > 1 else float('nan')
            return f'{statistics.median(per):.3f}+-{se:.3f}'
        bands = [f'{lo}-{hi} {band_stat(cs)}' for lo, hi in BANDS
                 for cs in [[c for c in allc if lo <= cases[c][1] <= hi]] if cs]
        print(f'  all {band_stat(allc)}')
        print('  ' + '  '.join(bands))
        if args.points:   # per point: the routes of both arms, B / A per round
            print(f'  {"n":>6s}  {"route a -> b":34s}  {"b/a":>6s}  {"rounds":>13s}  {"t":>5s}')
            for c in sorted(allc, key=lambda c: cases[c][1:]):
                per = [ratio(r, c) for r in range(n)]
                lg = [math.log(x) for x in per]
                t = statistics.mean(lg) / (statistics.stdev(lg) / math.sqrt(n)) if n > 1 and statistics.stdev(lg) > 0 else 0.0
                _, an, bn = cases[c]
                ro, rn = route_of(ra, op, an + bn), route_of(rb, op, an + bn)
                r = ro if ro == rn else f'{ro} -> {rn}'
                print(f'  {an if an == bn else f"{an}x{bn}":>6}  {r:34s}  {statistics.median(per):6.3f}  '
                      f'{min(per):6.3f}..{max(per):5.3f}  {t:5.1f}')
    if moved:
        print(f'routes that differ between the arms ({len(moved)}): ' + '; '.join(moved[:12]) + (' ...' if len(moved) > 12 else ''))


# ---------------------------------------------------------------- request sets
def strat(args):
    sys.path.insert(0, '/home/dev/bigint/bh')
    from bh import perfrun
    specs = sorted((ROOT / 'bench/specs').glob('mul-v4-service-*.json'), key=lambda p: p.stat().st_mtime)
    s = perfrun.load(str(specs[-1]))
    r = perfrun.Plan(s).runs[0]
    lines = [r['lines'][c] for c in r['order']]
    lines = [l for l in lines if 128 <= int(l.split()[2]) <= 131072]
    (HERE / 'req_all.tsv').write_text(''.join(lines))
    routes = parse_routes(ARMS / args.arm / 'routes.txt')
    groups = {}
    for l in lines:
        p = l.split()
        groups.setdefault((p[1], family(route_of(routes, p[1], int(p[2]) + int(p[3])))), []).append((int(p[2]), l))
    pick = []
    for g, xs in groups.items():
        xs.sort()
        k = 1 if len(xs) <= 2 else 2 if len(xs) <= 7 else 3
        idx = sorted({round((i + 0.5) * len(xs) / k - 0.5) for i in range(k)})
        pick += [xs[i][1] for i in idx]
    order = {l: i for i, l in enumerate(lines)}
    pick.sort(key=order.get)
    (HERE / 'req_strat.tsv').write_text(''.join(pick))
    print(f'req_all.tsv: {len(lines)} cases from {specs[-1].name}; req_strat.tsv: {len(pick)} cases, '
          f'{len(groups)} (operation, route family) groups, routes of arm {args.arm}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('arm')
    p.add_argument('name')
    p.add_argument('--rev')
    p.set_defaults(fn=arm)
    p = sub.add_parser('run')
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--set', default='all')
    p.add_argument('--unpaired', action='store_true')
    p.add_argument('--out')
    p.add_argument('--cpu', type=int, default=3)
    p.add_argument('--band', type=float, default=0.03)
    p.add_argument('--quiet', action='store_true', help='report: only the flagged families')
    p.add_argument('--points', action='store_true', help='report: B / A per point as well')
    p.add_argument('--cool', type=float, default=50, help='start every process at Tctl <= this (C); 0: no wait')
    p.add_argument('--norm-max', type=int, default=32768, help='compare cycles up to this an; 0: time everywhere')
    p.add_argument('--no-pin', action='store_true', help='leave the clock free (diagnostics)')
    p.set_defaults(fn=run)
    p = sub.add_parser('report')
    p.add_argument('dir')
    p.add_argument('--band', type=float, default=0.03)
    p.add_argument('--quiet', action='store_true', help='only the flagged families')
    p.add_argument('--points', action='store_true', help='B / A per point as well (with both arms\' routes)')
    p.add_argument('--norm-max', type=int, default=32768, help='compare cycles up to this an; 0: time everywhere')
    p.set_defaults(fn=report)
    p = sub.add_parser('pinned', help='run one probe command pinned under both locks')
    p.add_argument('--cpu', type=int, default=3)
    p.add_argument('--cool', type=float, default=50)
    p.add_argument('--no-pin', action='store_true')
    p.add_argument('cmd', nargs=argparse.REMAINDER)
    p.set_defaults(fn=pinned)
    p = sub.add_parser('strat')
    p.add_argument('arm')
    p.set_defaults(fn=strat)
    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
