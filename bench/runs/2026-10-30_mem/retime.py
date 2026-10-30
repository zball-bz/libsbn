#!/usr/bin/env python3
"""Re-time the specs whose runs bh's hygiene rejected (a sibling above 10 %, a server CPU above 25 %, a nonzero exit):
each spec after quiet.py, up to `--tries` times; a rejected run is tagged invalid before the next try. usage:
retime.py SPEC... (names under specs/, without .json); bare (perfrun takes the locks and pins itself)."""
import argparse, re, subprocess, sys, time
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('specs', nargs='+')
    ap.add_argument('--tries', type=int, default=4)
    ap.add_argument('--quiet', default='', help='quiet.py CPU list (default: all but housekeeping and the server)')
    a = ap.parse_args()
    for spec in a.specs:
        for t in range(1, a.tries + 1):
            subprocess.run([sys.executable, '-B', str(HERE / 'quiet.py')] + ([a.quiet] if a.quiet else []), check=True)
            out = subprocess.run([BH, 'perfrun', f'specs/{spec}.json', '--ledger', 'budget_ledger.json'], cwd=HERE,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
            m = re.search(r'^run ([0-9a-f-]{36}) done', out, re.M)
            if not m:
                print(f'{spec} try {t}: no run ({out.strip().splitlines()[-1:]})', flush=True)
                time.sleep(60)
                continue
            uuid = m.group(1)
            hyg = next((l for l in subprocess.run(LOCKED + ['ls', uuid], capture_output=True, text=True).stdout.splitlines()
                        if l.startswith('hygiene')), 'hygiene: ?')
            bad = rejected(hyg)
            if not bad:
                print(f'{spec} try {t}: {uuid} ok ({hyg})', flush=True)
                time.sleep(60)
                break
            subprocess.run(LOCKED + ['tag', uuid, '+invalid'], capture_output=True)
            print(f'{spec} try {t}: {uuid} invalid ({", ".join(bad)})', flush=True)
            time.sleep(60)


if __name__ == '__main__':
    main()
