#!/usr/bin/env python3
"""fp inv / fdiv / fsqrt (fpbench, hot) of the base (v4-1030i) and the new code (v4-1030j), interleaved, on one width;
each run after quiet.py, re-run (up to --tries) when bh's hygiene rejects it (a sibling above 10 %, a server CPU above
25 %), the rejected run tagged invalid. usage: fp_run.py BASE_TIMERS NEW_TIMERS --width W [--quiet CPUS]; bare."""
import argparse, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from retime import BH, LOCKED, rejected  # noqa: E402

SIDES = {'v4-1030i': '105f1074a967c135', 'v4-1030j': '696ff9570d1a1e1f', 'v4-1031a': 'c1b7a2f92366e718',
         'v4-1031b': '4962304d635513eb'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('new')
    ap.add_argument('--versions', default='v4-1030i,v4-1030j', help='the base and the new label')
    ap.add_argument('--width', type=int, required=True)
    ap.add_argument('--quiet', default='')
    ap.add_argument('--tries', type=int, default=4)
    a = ap.parse_args()
    for side, timers in zip(a.versions.split(','), (a.base, a.new)):
        if timers == '-':   # this side's runs exist already
            continue
        for t in range(1, a.tries + 1):
            subprocess.run([sys.executable, '-B', str(HERE / 'quiet.py')] + ([a.quiet] if a.quiet else []), check=True)
            env = dict(os.environ, V4_VER=side, V4_CODE=SIDES[side], ROWS='v4', OPS='inv,div,sqrt',
                       KMIN='1024', KMAX='4194304', MODES='hot')
            out = subprocess.run([BH, 'run', '--no-cool', '--cpuset', f'w{a.width}', '--name', f'fp-mem-{side}-w{a.width}',
                                  '--tag', 'mem-1030', '--', f'{timers}/fpbench.L1', f'{timers}/fpbench.L2', 'time'],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
            m = re.search(r'\b([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b', out)
            if not m:
                print(f'fp {side} w{a.width} try {t}: no run ({out.strip().splitlines()[-2:]})', flush=True)
                time.sleep(60)
                continue
            uuid = m.group(1)
            hyg = next((l for l in subprocess.run(LOCKED + ['ls', uuid], capture_output=True, text=True).stdout.splitlines()
                        if l.startswith('hygiene')), 'hygiene: ?')
            bad = rejected(hyg)
            print(f'fp {side} w{a.width} try {t}: {uuid} {"invalid (" + ", ".join(bad) + ")" if bad else "ok"} ({hyg[:200]})',
                  flush=True)
            if bad:
                subprocess.run(LOCKED + ['tag', uuid, '+invalid'], capture_output=True)
            time.sleep(60)
            if not bad:
                break


if __name__ == '__main__':
    main()
