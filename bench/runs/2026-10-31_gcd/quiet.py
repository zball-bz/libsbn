#!/usr/bin/env python3
"""Wait until the CPUs a timing run uses are quiet (the desktop shares the CPUs): the CPUs given (quiet.py 3,19) or by
default every CPU outside housekeeping and the server (2, 4, 5, 6, 7), below QUIET_PCT (5) % busy in QUIET_N (default 5)
consecutive 1-second windows; at most QUIET_CAP seconds (600), then go on (bh's hygiene still judges the run).
2026-11-01: 1-second windows on the run's own CPUs (were 5-second windows on all of them, 24 for W16: 2-4 minutes of
waiting per team spec on a quiet host)."""
import os, sys, time
SKIP = {2, 4, 5, 6, 7}
WINDOWS = int(os.environ.get('QUIET_N', '5'))
CAP = float(os.environ.get('QUIET_CAP', '600'))
PCT = float(os.environ.get('QUIET_PCT', '5'))   # busy limit per window (the server's idle check: 15)
def snap():
    d = {}
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3].isdigit():
            p = l.split(); v = list(map(int, p[1:])); d[int(p[0][3:])] = (sum(v) - v[3] - v[4], sum(v))
    return d
def cpus_of(arg):
    out = set()
    for part in arg.split(','):
        lo, _, hi = part.partition('-')
        out.update(range(int(lo), int(hi or lo) + 1))
    return out
ONLY = cpus_of(sys.argv[1]) if len(sys.argv) > 1 else None
quiet, t0 = 0, time.time()
while quiet < WINDOWS and time.time() - t0 < CAP:
    a = snap(); time.sleep(1); b = snap()
    busy = max(100 * (b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1]) for c in a if (c in ONLY if ONLY else c not in SKIP))
    quiet = quiet + 1 if busy < PCT else 0
print(f'quiet after {time.time() - t0:.0f} s' if quiet >= WINDOWS else f'not quiet after {CAP:.0f} s, going on', flush=True)
