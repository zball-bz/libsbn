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

  ab.py arm NAME [--rev REV] [--driver perf_mulmid_v4]
                               the production driver's link inputs (library archive, driver objects,
                               routes of the compiled tuning table) from the working tree, or from a
                               git revision built in a temporary worktree, into build/ab/NAME; --driver: another
                               driver of config/bench.json (the middle product's: op mulmid, banded by bn)
  ab.py run A B [--rounds 5] [--set all|strat|FILE] [--out DIR] [--cpu 3] [--unpaired]
                               alternate the arms (A B, B A, ...), one fresh layout per round, under
                               both benchmark locks; then the report
  ab.py report DIR [--band 0.02] [--points]
                               B / A per route family (rounds paired) and per size band; --points: per point too
  ab.py pinned [--cpu 3] -- CMD   one probe command under run's conditions (locks, pinned clock, cool start)
  ab.py pinned --cpus 12-15 --plan   read-only topology / launch plan (no locks, pin, link or child)
  ab.py run A B --cpus 12,13 --driver-cpus-env --set MT.tsv
                               physical-core CPU set; SBN_PERF_CPUS-aware driver, wall ns/call only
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

sys.dont_write_bytecode = True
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
         (16385, 32768), (32769, 74368), (74369, 131072), (131073, 262144), (262145, 524288), (524289, 1048576),
         (1048577, 2097152), (2097153, 4194304), (4194305, 8388608)]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def locks():
    cfg = json.loads((ROOT / 'config/toolchain.json').read_text())
    held = []
    try:
        for p in cfg['locks']['order']:
            f = open(p, 'a')
            held.append(f)
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f'waiting for {p}', flush=True)
                fcntl.flock(f, fcntl.LOCK_EX)
    except BaseException:
        for f in held:
            f.close()
        raise
    return held


# ---------------------------------------------------------------- arms
def driver_spec(tree, name=DRIVER):
    spec = json.loads((tree / 'config/bench.json').read_text())
    return next(d for d in spec['drivers'] if d['name'] == name)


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
        sh(cpus + py + ['bench', '--only', args.driver], cwd=tree)
        nd = Path(tempfile.mkdtemp(prefix='ab-nd-'))
        sh(cpus + py + ['ndjson', '--out', str(nd)], cwd=tree, stdout=subprocess.DEVNULL)
        tdef = tree / 'src/gen/znver5/tuning_default.hpp'
        if not tdef.exists():
            tdef = tree / 'src/gen/tuning_default.hpp'
        src = re.search(r'tuning_source = "([^"]*)"', tdef.read_text()).group(1)
        routes = subprocess.run([str(nd / 'tune'), 'show', str(tree / src)], check=True, capture_output=True,
                                text=True).stdout
        shutil.rmtree(nd)
        d = driver_spec(tree, args.driver)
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
        ident = {'name': args.name, 'driver': args.driver, 'rev': rev, 'dirty_tree': dirty and not patched, 'function_sections_patched': patched,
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
    sh(['taskset', '-c', '2-5', 'clang++', '-fuse-ld=lld', *wrap, *[str(armdir / 'obj' / o) for o in a['objects']], str(armdir / 'libsbn4.a'),
        *[str(armdir / e) for e in a['extra_archives']], '-pthread', '-lm', *a['link_flags'], *lay, '-o', str(exe)])


def ordering(seed, names, path):
    layout.write_order(seed, names, path)


# ---------------------------------------------------------------- run
def request_file(s):
    return HERE / f'req_{s}.tsv' if s in ('strat', 'all') else Path(s)


def load_bh_config():
    sys.path.insert(0, '/home/dev/bigint/bh')
    from bh import runner
    return runner.load_config()  # create=False: --plan must not write host configuration


def validate_requests(path, workers, allow_multiple=False):
    """Do not relabel W1 requests as MT or rewrite case identities behind the caller's back."""
    from mt_records import parse_requests
    return len(parse_requests(path, workers, allow_multiple=allow_multiple))


def build_plan(args, cfg):
    """Read sysfs and configuration only. Dynamic idle/cooling checks happen under the locks later."""
    import mt_topology
    group = getattr(args, 'cpus', None) is not None
    cpus = mt_topology.parse_cpu_list(args.cpus) if group else [args.cpu]
    plan = mt_topology.topology(cpus)
    serial_driver = bool(getattr(args, 'serial_driver', False))
    worker_cpus = cpus[:1] if serial_driver else cpus
    excluded = set(plan['all_siblings']) | set(cpus)
    allowed = set(os.sched_getaffinity(0))
    hk = [c for c in cfg.get('mt_housekeeping', []) if c in allowed and c not in excluded]
    l3_set = {c for domain in plan.get('l3_domains', []) for c in domain['cpus']}
    outside_l3 = sorted(allowed - excluded - l3_set)
    if l3_set and outside_l3:
        hk = [c for c in hk if c not in l3_set] or outside_l3[:1]
    if not hk:
        hk = sorted(allowed - excluded)
    env = {'SBN_PERF_CPU': str(cpus[0])}
    if group:
        env.update(SBN_PERF_CPUS=','.join(map(str, worker_cpus)), BH_CPUS=','.join(map(str, worker_cpus)),
                   BH_THREADS=str(len(worker_cpus)))
    pin = cfg.get('freq_pin') or {}
    blockers = []
    if group:
        if not hk:
            blockers.append('no housekeeping CPU outside the selected cores and their SMT siblings')
        if getattr(args, 'no_pin', False) or not pin:
            blockers.append('CPU-set execution requires bh freq_pin configuration; --no-pin is single-CPU only')
        if len(cpus) > 1 and not serial_driver and not getattr(args, 'driver_cpus_env', False):
            blockers.append('declare --driver-cpus-env only for a driver/probe that honours SBN_PERF_CPUS')
        if not math.isfinite(args.cool) or args.cool <= 0:
            blockers.append('CPU-set execution requires a positive pre-process cooling limit')
        khz = pin.get('mt_khz' if len(cpus) > 1 else 'w1_khz')
        if not isinstance(khz, (int, float)) or not math.isfinite(khz) or khz <= 0:
            blockers.append('freq_pin must specify a positive clock for this CPU set')
        if not cfg.get('sensor') or not cfg.get('power_sensor'):
            blockers.append('CPU-set execution requires configured Tctl and package-power sensors')
        if pin.get('awake_latency_us') != 100 or pin.get('awake_settle_s') != 1.5:
            blockers.append('CPU-set execution requires PM QoS 100 us and explicit awake_settle_s 1.5')
        if not 0 < getattr(args, 'max_timing_seconds', 5) <= 5:
            blockers.append('--max-timing-seconds must be positive and at most 5')
        if not 0 < getattr(args, 'max_seconds', 120) <= 120:
            blockers.append('--max-seconds must be positive and at most 120 in CPU-set mode')
        if hasattr(args, 'rounds') and args.rounds <= 0:
            blockers.append('CPU-set A/B requires at least one round')
        if getattr(args, 'repeat', 1) <= 0:
            blockers.append('--repeat must be positive')
        outside = sorted(set(cpus) - allowed)
        if outside:
            blockers.append(f'timing CPUs {outside} are outside the launcher affinity; widen it for execution')
    if hasattr(args, 'a'):
        try:
            points = validate_requests(request_file(args.set), len(cpus)) if group else None
        except (OSError, ValueError) as exc:
            points = None
            blockers.append(str(exc))
    else:
        points = None
        if hasattr(args, 'cmd') and isinstance(args.cmd, list):
            from mt_process_plan import process_specs
            specs = process_specs(args)
        else:
            specs = []
        if any(spec['requests'] for spec in specs):
            try:
                points = sum(validate_requests(spec['requests'], len(worker_cpus), spec['multi_impl'])
                             for spec in specs if spec['requests'])
            except (OSError, ValueError) as exc:
                blockers.append(str(exc))
        plan['pinned_processes'] = specs
    plan.update(schema=1, mode='cpu_set' if group else 'single',
                metric='wall_ns' if group else 'legacy_cycles_below_norm_max',
                housekeeping=hk, launcher_affinity=sorted(allowed), driver_env=env,
                driver_cpus_env=bool(getattr(args, 'driver_cpus_env', False)),
                cool_limit=args.cool, cool_timeout_s=60,
                telemetry_hz=cfg.get('telemetry_hz', 5),
                frequency_pin={'config': pin, 'requested_khz': pin.get('mt_khz' if len(cpus) > 1 else 'w1_khz'),
                               'cpus': plan['all_siblings']},
                sensors={'temperature': cfg.get('sensor'), 'power': cfg.get('power_sensor'),
                         'scope': 'Tctl and PPT are package sensors; frequency is sampled per selected CPU'},
                request_count=points, blockers=blockers, ready=not blockers,
                max_seconds=getattr(args, 'max_seconds', 120),
                max_timing_seconds=getattr(args, 'max_timing_seconds', 5),
                m0_conditions=group, strict_l3_idle=bool(getattr(args, 'strict_l3_idle', False)),
                l3_neighbour_policy='reject' if getattr(args, 'strict_l3_idle', False) else 'record_and_flag',
                worker_cpus=worker_cpus, request_workers=len(worker_cpus),
                launch_cpu_list=','.join(map(str, worker_cpus)),
                measurement_role='serial_driver_smoke' if serial_driver else 'cpu_set',
                smt_policy='bh_whole_process_gt10',
                pending_checks=['SMT whole-process busy <= 10% per sibling; under-5-tick windows flagged',
                                'topology unchanged, readable telemetry, requested frequency applied',
                                'Tctl at or below the cooling limit before every process'],
                side_effects='none in --plan: no locks, frequency/fan writes, linking, subprocess or result directory')
    return plan


def show_plan(args):
    plan = build_plan(args, load_bh_config())
    if hasattr(args, 'a'):
        plan['arms'] = [str(ARMS / args.a), str(ARMS / args.b)]
        plan['request_file'] = str(request_file(args.set))
    else:
        if getattr(args, 'process_plan', None):
            plan['process_plan_file'] = str(Path(args.process_plan).resolve())
        else:
            cmd = args.cmd[1:] if args.cmd[:1] == ['--'] else args.cmd
            plan['command'] = ['taskset', '-c', plan.get('launch_cpu_list', plan['cpu_list']), *cmd]
    print(json.dumps(plan, indent=2))


def cpu_set_plan(args):
    cfg = load_bh_config()
    plan = build_plan(args, cfg)
    if plan['blockers']:
        raise ValueError('; '.join(plan['blockers']))
    return plan, cfg


def group_env(plan):
    # A stale BH_CPUSET name or a caller's W1 setting must not describe the new set.
    env = {k: v for k, v in os.environ.items()
           if k not in ('SBN_PERF_CPU', 'SBN_PERF_CPUS', 'BH_CPUS', 'BH_THREADS', 'BH_CPUSET', 'BH_TELE')}
    return dict(env, **plan['driver_env'])


def run_cpu_set(args):
    plan, cfg = cpu_set_plan(args)
    from mt_session import MultiSession
    from mt_records import parse_requests, validate_output, validate_run
    from bh import freqpin, runner
    A, B = ARMS / args.a, ARMS / args.b
    for d in (A, B):
        if not (d / 'arm.json').exists():
            raise ValueError(f'no arm {d} (ab.py arm NAME)')
    req = request_file(args.set)
    out = Path(args.out) if args.out else ARMS / 'runs' / f'{args.a}-vs-{args.b}-mt-{time.strftime("%m%d-%H%M%S")}'
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(req, out / 'requests.tsv')
    req = (out / 'requests.tsv').resolve()
    plan['request_count'] = validate_requests(req, len(plan['cpus']))
    expected = parse_requests(req, len(plan['cpus']))
    for name, d in (('a', A), ('b', B)):
        shutil.copy2(d / 'arm.json', out / f'arm-{name}.json')
        shutil.copy2(d / 'routes.txt', out / f'routes-{name}.txt')
    metadata = dict(plan, status='running', rounds=args.rounds, processes=[])
    def save():
        (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    save()
    seeds = []
    held = []
    session = None
    try:
        held = locks()
        session = MultiSession(plan, cfg, runner, freqpin, cool)
        with session:
            clock = dict(session.pin.info(), label=session.pin.label(), timing_cpus=plan['cpus'], metric='wall_ns')
            (out / 'clock.json').write_text(json.dumps(clock) + '\n')
            print(f'clock {clock["label"]} on cpus {clock["cpus"]}; timing {plan["cpu_list"]}, wall ns/call', flush=True)
            names = set((A / 'symbols.txt').read_text().split()) | set((B / 'symbols.txt').read_text().split())
            rng, t0 = random.SystemRandom(), time.monotonic()
            # Transient executables stay in this worktree, including when TMPDIR is unset.
            tmp_root = ROOT / 'build/tmp'
            tmp_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='ab-mt-', dir=tmp_root) as tmp:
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
                        prefix = f'{name}_{r:02d}'
                        metadata['processes'].append(prefix + '.process.json')
                        seeds.append({'arm': name, 'round': r, 'seed': seed, 'paired': not args.unpaired,
                                      'cool_wait_s': None})
                        save()
                        cmd = ['perf', 'stat', '-x,', '-e', 'cycles,task-clock', '-o', str(out / (prefix + '.perf')),
                               str(exe), '--run', str(req), '600']
                        # perf's aggregate cycles remain diagnostics, never the MT denominator.
                        result = session.run_process(cmd, group_env(plan), out / (prefix + '.out'), subprocess.STDOUT,
                                                     out / (prefix + '.process.json'), out / (prefix + '.tele'))
                        exe.unlink()
                        seeds[-1]['cool_wait_s'] = result.get('cool_wait_s')
                        save()
                        if not result.get('valid'):
                            raise RuntimeError(f'{prefix}: invalid CPU-set process; see its receipt')
                        try:
                            result['output_validation'] = validate_output(out / (prefix + '.out'), expected,
                                                                          controller_cpu=plan['cpus'][0])
                        except ValueError as exc:
                            # MultiSession persists this same receipt again during cleanup.
                            result['valid'] = False
                            result.setdefault('reasons', []).append(f'driver records: {exc}')
                            raise
                    print(f'round {r}/{args.rounds} done ({time.monotonic() - t0:.0f} s)', flush=True)
        metadata['status'] = 'complete'
        metadata['output_validation'] = validate_run(out, metadata)
    except BaseException as exc:
        metadata.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for f in held:
            f.close()
        if session is not None:
            metadata['session'] = getattr(session, 'info', {})
        (out / 'seeds.json').write_text(json.dumps(seeds, indent=1) + '\n')
        save()
    print(f'raw output: {out}')
    report(argparse.Namespace(dir=str(out), band=args.band, quiet=args.quiet, norm_max=0, points=args.points))


def pinned_cpu_set(args):
    plan, cfg = cpu_set_plan(args)
    from mt_session import MultiSession
    from mt_process_plan import process_specs
    from mt_records import parse_requests, validate_output
    from bh import freqpin, runner
    specs = plan.get('pinned_processes') or process_specs(args)
    if not specs or any(not spec['command'] for spec in specs):
        raise ValueError('ab.py pinned --cpus LIST --driver-cpus-env -- CMD ...')
    for spec in specs:
        cmd, request = spec['command'], spec['requests']
        if request and ('--run' not in cmd or cmd.index('--run') + 1 >= len(cmd) or
                        Path(cmd[cmd.index('--run') + 1]).resolve() != Path(request).resolve()):
            raise ValueError('--requests must name the same file as the driver --run argument')
    out = Path(args.out) if args.out else ARMS / 'runs' / f'pinned-mt-{time.strftime("%m%d-%H%M%S")}'
    out.mkdir(parents=True, exist_ok=False)
    prefixes = [spec['name'] for spec in specs]
    metadata = dict(plan, status='running', processes=[prefix + '.json' for prefix in prefixes])
    jobs = []
    snapshots = {}
    metadata['request_files'] = {}
    for spec in specs:
        cmd, request, expected = list(spec['command']), spec['requests'], None
        if request:
            source = str(Path(request).resolve())
            snapshot_key = spec['name'] if getattr(args, 'process_plan', None) else source
            if snapshot_key not in snapshots:
                name = spec['name'] + '.requests.tsv' if getattr(args, 'process_plan', None) else 'requests.tsv'
                snapshot = (out / name).resolve()
                shutil.copy2(source, snapshot)
                snapshots[snapshot_key] = snapshot
            snapshot = snapshots[snapshot_key]
            expected = parse_requests(snapshot, plan['request_workers'], allow_multiple=spec['multi_impl'])
            cmd[cmd.index('--run') + 1] = str(snapshot)
            metadata['request_files'][spec['name']] = str(snapshot)
            if not getattr(args, 'process_plan', None):
                metadata['request_file'] = str(snapshot)
        jobs.append((spec, cmd, expected))
    (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    held = []
    session = None
    try:
        held = locks()
        session = MultiSession(plan, cfg, runner, freqpin, cool)
        with session:
            clock = dict(session.pin.info(), label=session.pin.label(), timing_cpus=plan['cpus'], metric='wall_ns')
            (out / 'clock.json').write_text(json.dumps(clock) + '\n')
            print(f'clock {clock["label"]} on cpus {clock["cpus"]}; receipt {out}', file=sys.stderr, flush=True)
            for spec, cmd, expected in jobs:
                prefix = spec['name']
                output = out / (prefix + '.out') if expected is not None else None
                env = dict(group_env(plan), **spec['env'])
                result = session.run_process(cmd, env, output,
                                             subprocess.STDOUT if expected is not None else None,
                                             out / (prefix + '.json'), out / (prefix + '.tele'))
                result['process_environment'] = spec['env']
                if not result.get('valid'):
                    raise RuntimeError(f'invalid CPU-set process; see {out / (prefix + ".json")}')
                if expected is not None:
                    try:
                        result['output_validation'] = validate_output(output, expected, controller_cpu=plan['cpus'][0])
                    except ValueError as exc:
                        result['valid'] = False
                        result.setdefault('reasons', []).append(f'driver records: {exc}')
                        raise
                    finally:
                        # MultiSession also persists this same object after
                        # restoring the session, including its cleanup receipt.
                        (out / (prefix + '.json')).write_text(json.dumps(result, indent=2) + '\n')
        metadata['status'] = 'complete'
    except BaseException as exc:
        metadata.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for f in held:
            f.close()
        if session is not None:
            metadata['session'] = getattr(session, 'info', {})
        (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')


def run(args):
    if getattr(args, 'plan', False):
        return show_plan(args)
    if getattr(args, 'cpus', None) is not None:
        return run_cpu_set(args)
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
        try:
            if pin:
                pin.restore()
        finally:
            for f in held:
                f.close()
    (out / 'seeds.json').write_text(json.dumps(seeds, indent=1) + '\n')
    print(f'raw output: {out}')
    report(argparse.Namespace(dir=str(out), band=args.band, quiet=args.quiet, norm_max=args.norm_max,
                              points=args.points))


def pinned(args):
    """one probe command under the timing conditions of run: both locks, the pinned clock, Tctl <= --cool"""
    if getattr(args, 'plan', False):
        return show_plan(args)
    if getattr(args, 'cpus', None) is not None:
        return pinned_cpu_set(args)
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
        try:
            if pin:
                pin.restore()
        finally:
            for f in held:
                f.close()
    sys.exit(rc)


# ---------------------------------------------------------------- report
def parse_routes(path):
    routes = {'mul': [], 'sqr': []}
    op = None
    for line in Path(path).read_text().splitlines():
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
    return next((r for lo, hi, r in routes.get(op, []) if lo <= total <= hi), '?')


def family(route):
    m = re.search(r'((?:pfa|ct)-\d+[ub]-M\d)', route)
    if m:
        return ('fold ' if route.startswith('fold') else '') + m.group(1)
    return route.split()[0]


def load(f):
    d = {}
    for line in Path(f).read_text().splitlines():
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
        for line in Path(f).read_text().splitlines():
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
    metadata_path = d / 'run.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    clock_info = json.loads((d / 'clock.json').read_text()) if (d / 'clock.json').exists() else {}
    group = bool(metadata and metadata.get('mode') == 'cpu_set')
    if clock_info.get('metric') == 'wall_ns' and not group:
        raise ValueError('CPU-set clock receipt requires run.json; refusing legacy cycle normalization')
    if group:
        if metadata.get('metric') != 'wall_ns' or metadata.get('status') != 'complete' or not metadata.get('cpus'):
            raise ValueError('CPU-set report requires a complete wall_ns run with a CPU set')
        from mt_records import validate_run
        validate_run(d, metadata)
    cases = {}
    for line in (d / 'requests.tsv').read_text().splitlines():
        p = line.split()
        cases[p[0]] = (p[1], int(p[2]), int(p[3]))
    ra, rb = parse_routes(d / 'routes-a.txt'), parse_routes(d / 'routes-b.txt')
    key = lambda f: int(re.search(r'_(\d+)\.out$', str(f)).group(1))
    A = [load(f) for f in sorted(d.glob('a_*.out'), key=key)]
    B = [load(f) for f in sorted(d.glob('b_*.out'), key=key)]
    n = min(len(A), len(B))
    GA = [ghz(f.with_suffix('.perf')) for f in sorted(d.glob('a_*.out'), key=key)][:n]
    GB = [ghz(f.with_suffix('.perf')) for f in sorted(d.glob('b_*.out'), key=key)][:n]
    freq = not group and all(GA) and all(GB) and args.norm_max > 0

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
    if group:
        print(f'  timing CPUs {",".join(map(str, metadata["cpus"]))}: wall ns/call; '
              'aggregate perf cycles are diagnostic only')
    if freq:
        print(f'  process GHz a {" ".join(f"{x:.3f}" for x in GA)}; b {" ".join(f"{x:.3f}" for x in GB)}; '
              f'n <= {args.norm_max} compared in cycles, above in time')
    moved = []
    size = lambda c: cases[c][2] if cases[c][0] == 'mulmid' else cases[c][1]   # mulmid: (2n - 1) x n by n
    # the products first, then any other operation in the set (no routes: one family, its bands; e.g. sqrtrem)
    ops = [o for o in ('mul', 'sqr', 'mulmid') if any(c[0] == o for c in cases.values())]
    ops += sorted({c[0] for c in cases.values()} - set(ops))
    for op in ops:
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
        for f, cs in sorted(fams.items(), key=lambda x: min(size(c) for c in x[1])):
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
                 for cs in [[c for c in allc if lo <= size(c) <= hi]] if cs]
        print(f'  all {band_stat(allc)}')
        print('  ' + '  '.join(bands))
        if args.points:   # per point: the routes of both arms, B / A per round
            print(f'  {"n":>6s}  {"route a -> b":34s}  {"b/a":>6s}  {"rounds":>13s}  {"t":>5s}')
            for c in sorted(allc, key=lambda c: (size(c), cases[c][1:])):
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
    p.add_argument('--driver', default=DRIVER, help='a driver of config/bench.json (default perf_mul_v4)')
    p.set_defaults(fn=arm)
    p = sub.add_parser('run')
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--set', default='all')
    p.add_argument('--unpaired', action='store_true')
    p.add_argument('--out')
    cpu = p.add_mutually_exclusive_group()
    cpu.add_argument('--cpu', type=int, default=3)
    cpu.add_argument('--cpus', help='ordered physical-core CPU list/ranges, e.g. 12,13 or 12-15; wall time mode')
    p.add_argument('--driver-cpus-env', action='store_true', help='driver honours SBN_PERF_CPUS (required for >1 CPU)')
    p.add_argument('--plan', action='store_true', help='read-only topology/launch plan; no locks, pin, linking or process')
    p.add_argument('--max-seconds', type=float, default=120, help='CPU-set session time budget, at most 120 seconds')
    p.add_argument('--max-timing-seconds', type=float, default=5, help='total child-process time in one CPU-set session, at most 5 seconds')
    p.add_argument('--strict-l3-idle', action='store_true', help='reject any observed L3 peer activity (default: record and flag)')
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
    cpu = p.add_mutually_exclusive_group()
    cpu.add_argument('--cpu', type=int, default=3)
    cpu.add_argument('--cpus', help='ordered physical-core CPU list/ranges; wall time mode')
    p.add_argument('--driver-cpus-env', action='store_true', help='probe honours SBN_PERF_CPUS (required for >1 CPU)')
    p.add_argument('--plan', action='store_true', help='read-only topology/launch plan; command may be omitted')
    p.add_argument('--max-seconds', type=float, default=120, help='CPU-set session time budget, at most 120 seconds')
    p.add_argument('--max-timing-seconds', type=float, default=5, help='child timing budget, at most 5 seconds; setup/settle is separate')
    p.add_argument('--strict-l3-idle', action='store_true', help='reject any observed L3 peer activity (default: record and flag)')
    p.add_argument('--serial-driver', action='store_true', help='explicit diagnostic: launch one worker on the first selected CPU; no MT claim')
    p.add_argument('--requests', help='validate this perf_mul_v4 request file and all driver records; run an immutable snapshot')
    p.add_argument('--multi-impl', action='store_true', help='pinned --requests: explicitly allow same-case implementation pairing')
    p.add_argument('--process-plan', help='schema-1 JSON list of independent command/request/env items sharing one Pin session')
    p.add_argument('--repeat', type=int, default=1, help='CPU-set command repetitions within one 5-second timing batch')
    p.add_argument('--out', help='CPU-set telemetry/receipts directory (legacy single-CPU mode is unchanged)')
    p.add_argument('--cool', type=float, default=50)
    p.add_argument('--no-pin', action='store_true')
    p.add_argument('cmd', nargs=argparse.REMAINDER)
    p.set_defaults(fn=pinned)
    p = sub.add_parser('strat')
    p.add_argument('arm')
    p.set_defaults(fn=strat)
    args = ap.parse_args()
    if getattr(args, 'cpus', None) is not None or getattr(args, 'plan', False):
        try:
            args.fn(args)
        except (OSError, ValueError, RuntimeError) as exc:
            ap.error(str(exc))
    else:
        args.fn(args)


if __name__ == '__main__':
    main()
