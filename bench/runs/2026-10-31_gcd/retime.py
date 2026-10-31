#!/usr/bin/env python3
"""Re-time the specs whose runs bh's hygiene rejected (a sibling above 10 %, a server CPU above 25 %, a nonzero exit):
each spec after quiet.py on the CPUs its runs use, up to `--tries` times; a rejected run (every run of the spec: one per
thread width) is tagged invalid before the next try. Between specs it waits for the server's CPUs to be idle (2 s), not
a fixed 60 s (2026-11-01: the server took 21 s of CPU in 7 hours; quiet.py took 2-4 minutes per team spec). usage:
retime.py SPEC... (names under specs/, without .json); bare (perfrun takes the locks and pins itself)."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BH = '/home/dev/bigint/bh/bin/bh'
LOCKED = ['flock', '-w', '60', '/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock', 'taskset', '-c', '2-5', BH]


def rejected(hygiene: str) -> list:
    bad = [f'sibling {c} {p}%' for c, p in re.findall(r'sibling (\d+) busy (\d+)%', hygiene) if int(p) > 10]
    bad += [f'server {c} {p}%' for c, p in re.findall(r'server cpu (\d+) busy (\d+)%', hygiene) if int(p) > 25]
    if 'exit' in hygiene and 'exit 0' not in hygiene:
        bad.append('exit')
    return bad


HOST = os.path.expanduser('~/.config/bh/host.json')


def quiet_set(spec):
    """The CPUs a spec's runs use and their SMT siblings (a W1 run also its CCD's other cores), without housekeeping and
    the server, and the quiet windows (10 for W16 and wider, else 5)."""
    host = json.load(open(HOST))
    sets, hk, srv = host['cpu_sets'], set(host['housekeeping_cpus']), set(host['server_cpus'])
    cpus, width = set(), 1
    for m in json.load(open(HERE / 'specs' / f'{spec}.json'))['modes']:
        name, w = m.get('cpuset', 'w1'), int(m.get('workers', 1))
        width = max(width, w)
        for part in sets[name].split(','):
            lo, _, hi = part.partition('-')
            cpus.update(range(int(lo), int(hi or lo) + 1))
        if w == 1:
            cpus.update(c for c in list(range(0, 8)) if c not in hk | srv)
    cpus |= {c ^ 16 for c in cpus}
    # housekeeping and the server (and their siblings) carry the desktop's and bh's own work: bh's hygiene judges them
    cpus -= {c ^ s for c in hk | srv for s in (0, 16)}
    return ','.join(map(str, sorted(cpus))), 10 if width >= 16 else 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('specs', nargs='+')
    ap.add_argument('--tries', type=int, default=4)
    ap.add_argument('--quiet', default='', help='quiet.py CPU list (default: all but housekeeping and the server)')
    a = ap.parse_args()
    for spec in a.specs:
        for t in range(1, a.tries + 1):
            cpus, windows = quiet_set(spec)
            env = dict(os.environ, QUIET_N=os.environ.get('QUIET_N', str(windows)))
            subprocess.run([sys.executable, '-B', str(HERE / 'quiet.py'), a.quiet or cpus], check=True, env=env)
            out = subprocess.run([BH, 'perfrun', f'specs/{spec}.json', '--ledger', 'budget_ledger.json'], cwd=HERE,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
            uuids = re.findall(r'^run ([0-9a-f-]{36}) done', out, re.M)
            if not uuids:
                print(f'{spec} try {t}: no run ({out.strip().splitlines()[-1:]})', flush=True)
                server_idle()
                continue
            bad_any = []
            for uuid in uuids:
                hyg = next((l for l in subprocess.run(LOCKED + ['ls', uuid], capture_output=True, text=True).stdout.splitlines()
                            if l.startswith('hygiene')), 'hygiene: ?')
                bad = rejected(hyg)
                bad_any += bad
                print(f'{spec} try {t}: {uuid} {"invalid (" + ", ".join(bad) + ")" if bad else "ok"} ({hyg[:160]})', flush=True)
            if bad_any:
                for uuid in uuids:
                    subprocess.run(LOCKED + ['tag', uuid, '+invalid'], capture_output=True)
            server_idle()
            if not bad_any:
                break


def server_idle():
    """The server's CPUs below 15 % for 2 s (its ingest of the last upload; the hygiene limit is 25 %), at most 60 s."""
    srv = ','.join(map(str, json.load(open(HOST))['server_cpus']))
    subprocess.run([sys.executable, '-B', str(HERE / 'quiet.py'), srv], check=True,
                   env=dict(os.environ, QUIET_N='2', QUIET_CAP='60', QUIET_PCT='15'), stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    main()
