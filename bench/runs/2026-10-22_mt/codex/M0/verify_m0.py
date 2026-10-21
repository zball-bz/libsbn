#!/usr/bin/env python3
"""M0 acceptance only; every native child is launched by ab.py pinned.

Run the controller on CPU 0,1 with python3 -B. It gives ab.py its explicitly
recorded original machine mask so ab can move itself to housekeeping and launch
the requested CPU set. No direct frequency writes or compilation occur here.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
AB = ROOT / 'bench/ab/ab.py'
DRIVER = ROOT / 'build/tmp/m0_perf_mul_v4'
REQUESTS = HERE / 'requests.tsv'
MASK = '0-31'


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    sys.path.insert(0, str(AB.parent))
    import ab
    source = Path('/home/dev/bigint/libsbn_v4/build/native/bench/perf_mul_v4')
    DRIVER.parent.mkdir(parents=True, exist_ok=True)
    held = ab.locks()
    try:
        shutil.copy2(source, DRIVER)
        identity = {'source': str(source), 'sha256': sha(DRIVER), 'bytes': DRIVER.stat().st_size,
                    'launcher_mask': MASK, 'role': 'existing W1 service driver; CPU-set harness smoke only',
                    'new_compilation': False,
                    'driver_build_record_sha256': sha(source.with_suffix('.json'))}
    finally:
        for lock in held:
            lock.close()
    rows = []
    for line in (ROOT / 'bench/ab/req_all.tsv').read_text().splitlines():
        fields = line.split()
        if fields[1] in ('mul', 'sqr') and fields[2] == fields[3] and int(fields[2]) in (128, 1024, 4096):
            fields[7], fields[14], fields[15], fields[16] = '1', '2000000', '1000000', 'v4.service:0,1,2'
            fields[0] = hashlib.sha256(' '.join(fields[1:]).encode()).hexdigest()[:24]
            rows.append(' '.join(fields))
    if len(rows) != 6:
        raise RuntimeError('expected six representative requests')
    REQUESTS.write_text('\n'.join(rows) + '\n')
    identity['requests_sha256'] = sha(REQUESTS)
    write(HERE / 'driver_identity.json', identity)
    print(json.dumps(identity), flush=True)


def command(cpus, output, *, budget=4, repeats=1, requests=True, child=None):
    argv = ['taskset', '-c', MASK, sys.executable, '-B', str(AB), 'pinned', '--cpus', cpus,
            '--serial-driver', '--cool', '48', '--max-seconds', '30', '--max-timing-seconds', str(budget),
            '--repeat', str(repeats), '--out', str(output)]
    if requests:
        argv += ['--requests', str(REQUESTS)]
    return argv + ['--', *(child or [str(DRIVER), '--run', str(REQUESTS), '4'])]


def launch(name, cpus, **kwargs):
    output = HERE / name
    if output.exists():
        raise RuntimeError('result already exists: ' + str(output))
    argv = command(cpus, output, **kwargs)
    with (HERE / (name + '.log')).open('w') as log:
        completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)
    write(HERE / (name + '.launch.json'), {'command': argv, 'returncode': completed.returncode})
    print(f'{name}: exit {completed.returncode}', flush=True)
    return completed.returncode


def smoke(groups, rounds):
    for label, cpus in groups:
        previous = list(HERE.glob(label + '-r*/run.json'))
        complete = sum(json.loads(path.read_text())['status'] == 'complete' for path in previous)
        round_id = max([int(path.parent.name.rsplit('-r', 1)[1]) for path in previous] + [0])
        while complete < rounds:
            round_id += 1
            if round_id > rounds + 10:
                raise RuntimeError(f'{label}: too many rejected hygiene attempts')
            name = f'{label}-r{round_id}'
            if launch(name, cpus, repeats=2):
                log = (HERE / (name + '.log')).read_text()
                if any(reason in log for reason in ('busy ticks', 'Tctl rose', 'cool-down failed')):
                    print(name + ': hygiene rejection retained; retry whole pair', flush=True)
                    continue
                raise RuntimeError(f'{label} failed; inspect the receipt before continuing')
            complete += 1


def faults():
    # Python, not the numerical library; all children remain in ab's process
    # group. The pid marker is used only to send SIGINT after actual launch.
    failure = launch('exit7-verified', '2,3', requests=False,
                     child=[sys.executable, '-B', '-c', 'raise SystemExit(7)'])
    if failure == 0:
        raise RuntimeError('nonzero child was accepted')
    hanging = [sys.executable, '-B', '-c',
               'import subprocess,time; subprocess.Popen(["sleep","30"]); time.sleep(30)']
    if launch('timeout-verified', '2,3', budget=0.4, requests=False, child=hanging) == 0:
        raise RuntimeError('timeout was accepted')
    output = HERE / 'sigint-verified'
    marker = HERE / 'sigint-verified-child.pid'
    code = ('import os,pathlib,subprocess,time; '
            'subprocess.Popen(["sleep","30"]); '
            f'pathlib.Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30)')
    argv = command('2,3', output, budget=4, requests=False,
                   child=[sys.executable, '-B', '-c', code])
    with (HERE / 'sigint-verified.log').open('w') as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            while not marker.exists():
                if process.poll() is not None:
                    raise RuntimeError('harness exited before SIGINT test child launched')
                time.sleep(0.05)
            process.send_signal(signal.SIGINT)
            rc = process.wait(timeout=8)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                process.wait(timeout=8)
    write(HERE / 'sigint-verified.launch.json', {'command': argv, 'returncode': rc})
    if rc == 0:
        raise RuntimeError('SIGINT was accepted')
    print(f'sigint: exit {rc}', flush=True)
    sys.path.insert(0, str(AB.parent))
    import ab
    held = ab.locks()
    try:
        checks = {'both_locks_reacquired': True, 'cases': {}}
        for name in ('exit7', 'timeout', 'sigint'):
            run = json.loads((HERE / (name + '-verified') / 'run.json').read_text())
            receipt = json.loads((HERE / (name + '-verified') / 'process.json').read_text())
            if run['status'] != 'failed' or receipt['valid']:
                raise RuntimeError('fault case was accepted: ' + name)
            if 'pid' not in receipt:
                raise RuntimeError('fault case never launched its child: ' + name)
            if name == 'exit7' and receipt['rc'] != 7:
                raise RuntimeError('exit7 failed for another reason')
            if name == 'timeout' and not any('timing batch' in reason for reason in receipt['reasons']):
                raise RuntimeError('timeout failed for another reason')
            if name == 'sigint' and receipt['signal'] != signal.SIGINT:
                raise RuntimeError('SIGINT was not recorded')
            alive = []
            for stat in Path('/proc').glob('[0-9]*/stat'):
                try:
                    tail = stat.read_text().rsplit(')', 1)[1].split()
                    if int(tail[2]) == receipt['pid'] and tail[0] != 'Z':
                        alive.append(int(stat.parent.name))
                except (FileNotFoundError, ProcessLookupError):
                    pass
            if alive:
                raise RuntimeError(f'{name}: live child group members {alive}')
            checks['cases'][name] = {'pid': receipt['pid'], 'live_process_group_members': alive,
                                      'cleanup': run['session']['cleanup']}
        write(HERE / 'fault_cleanup.json', checks)
    finally:
        for lock in held:
            lock.close()


def analyse():
    sys.path.insert(0, str(AB.parent))
    from mt_records import parse_requests, validate_output
    summary = {'runs': [], 'aa': {}}
    for path in sorted(HERE.glob('*/run.json')):
        run = json.loads(path.read_text())
        cleanup = run.get('session', {}).get('cleanup', {})
        sandbox_block = 'Read-only file system' in run.get('error', '')
        if cleanup.get('errors') and not sandbox_block:
            raise RuntimeError(f'{path}: cleanup errors {cleanup["errors"]}')
        if cleanup.get('affinity_restored') is not True:
            raise RuntimeError(f'{path}: affinity was not restored')
        if not cleanup.get('qos_after_restore') or any(cleanup['qos_after_restore'].values()):
            raise RuntimeError(f'{path}: PM QoS restore not proven')
        receipts = [json.loads((path.parent / name).read_text()) for name in run['processes']
                    if (path.parent / name).exists()]
        entry = {'directory': path.parent.name, 'status': run['status'], 'cpus': run['cpus'],
                 'sandbox_prelaunch_rejection': sandbox_block,
                 'worker_cpus': run['worker_cpus'], 'cleanup': cleanup,
                 'processes': [{'valid': r['valid'], 'rc': r['rc'], 'wall_s': r['wall_s'],
                                'busy_frequency': r.get('busy_frequency'),
                                'l3_busy_cpus': r.get('l3_neighbours', {}).get('busy_cpus'),
                                'output_validation': r.get('output_validation')} for r in receipts]}
        summary['runs'].append(entry)
        if '-r' in path.parent.name and run['status'] == 'complete':
            if not receipts or not all(r['valid'] for r in receipts):
                raise RuntimeError('complete run has an invalid receipt')
            expected = parse_requests(path.parent / 'requests.tsv', 1)
            values = []
            for name in run['processes']:
                validate_output(path.parent / Path(name).with_suffix('.out'), expected, controller_cpu=run['cpus'][0])
                samples = {}
                for text in (path.parent / Path(name).with_suffix('.out')).read_text().splitlines():
                    row = json.loads(text)
                    if row['kind'] == 'sample':
                        samples.setdefault(row['case_id'], []).append(row['ns_per_call'])
                values.append({cid: statistics.median(v) for cid, v in samples.items()})
            if len(values) != 2 or set(values[0]) != set(values[1]):
                raise RuntimeError('A/A coverage mismatch')
            ratio = math.exp(statistics.mean(math.log(values[1][cid] / values[0][cid]) for cid in values[0]))
            label = path.parent.name.rsplit('-r', 1)[0]
            summary['aa'].setdefault(label, []).append(ratio)
    write(HERE / 'summary.json', summary)
    print(json.dumps({'runs': len(summary['runs']), 'aa': summary['aa']}, indent=2), flush=True)


def check_faults():
    """Select actual target faults, retaining every rejected preflight attempt."""
    sys.path.insert(0, str(AB.parent))
    import ab
    chosen = {}
    for kind in ('exit7', 'timeout', 'sigint'):
        for path in sorted(HERE.glob(kind + '*/process.json')):
            receipt = json.loads(path.read_text())
            if 'pid' not in receipt:
                continue
            matched = (receipt['rc'] == 7 if kind == 'exit7' else
                       receipt['signal'] == signal.SIGINT if kind == 'sigint' else
                       any('timing batch' in reason for reason in receipt['reasons']))
            if matched:
                chosen[kind] = (path, receipt)
        if kind not in chosen:
            raise RuntimeError('target fault not exercised: ' + kind)
    held = ab.locks()
    try:
        result = {'both_locks_reacquired': True, 'cases': {}}
        for kind, (path, receipt) in chosen.items():
            run = json.loads((path.parent / 'run.json').read_text())
            cleanup = run['session']['cleanup']
            if receipt['valid'] or run['status'] != 'failed' or cleanup['errors']:
                raise RuntimeError('invalid fault classification/cleanup: ' + kind)
            if any(cleanup['qos_after_restore'].values()) or not cleanup['affinity_restored']:
                raise RuntimeError('fault did not restore conditions: ' + kind)
            alive = []
            for stat in Path('/proc').glob('[0-9]*/stat'):
                try:
                    tail = stat.read_text().rsplit(')', 1)[1].split()
                    if int(tail[2]) == receipt['pid'] and tail[0] != 'Z':
                        alive.append(int(stat.parent.name))
                except (FileNotFoundError, ProcessLookupError):
                    pass
            if alive:
                raise RuntimeError(f'{kind}: live group members {alive}')
            result['cases'][kind] = {'directory': path.parent.name, 'pid': receipt['pid'],
                                     'rc': receipt['rc'], 'signal': receipt['signal'],
                                     'live_process_group_members': alive, 'cleanup': cleanup}
        write(HERE / 'fault_cleanup.json', result)
        print(json.dumps({'faults': list(result['cases']), 'both_locks_reacquired': True}), flush=True)
    finally:
        for lock in held:
            lock.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['prepare', 'smoke', 'faults', 'check-faults', 'analyse', 'cleanup'])
    ap.add_argument('--groups', default='w1:3;ccd0w2:2,3;ccd1w2:12,13')
    ap.add_argument('--rounds', type=int, default=5)
    args = ap.parse_args()
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'smoke':
        # Semicolons delimit groups; commas retain CPU rank order.
        smoke([tuple(item.split(':', 1)) for item in args.groups.split(';')], args.rounds)
    elif args.mode == 'faults':
        faults()
    elif args.mode == 'analyse':
        analyse()
    elif args.mode == 'check-faults':
        check_faults()
    else:
        DRIVER.unlink(missing_ok=True)
