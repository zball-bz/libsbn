#!/usr/bin/env python3
"""Wait until the host is quiet before a timing run (the desktop shares the CPUs): every CPU outside housekeeping and
the server (2, 4, 5, 6, 7), or the CPUs given (quiet.py 3,19), below 5 % busy in QUIET_N (3) consecutive 5-second windows; at
most 30 minutes (QUIET_N >= 24: no limit), then go on (bh's hygiene still judges the run)."""
import os, sys, time
SKIP = {2, 4, 5, 6, 7}
WINDOWS = int(os.environ.get('QUIET_N', '3'))   # consecutive quiet windows (W16 runs need a longer quiet stretch)
def snap():
    d = {}
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3].isdigit():
            p = l.split(); v = list(map(int, p[1:])); d[int(p[0][3:])] = (sum(v) - v[3] - v[4], sum(v))
    return d
ONLY = {int(c) for c in sys.argv[1].split(',')} if len(sys.argv) > 1 else None
quiet, t0 = 0, time.time()
CAP = None if WINDOWS >= 24 else 1800   # a W16 run waits as long as it takes (it fills every physical core)
while quiet < WINDOWS and (CAP is None or time.time() - t0 < CAP):
    a = snap(); time.sleep(5); b = snap()
    busy = max(100 * (b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1]) for c in a if (c in ONLY if ONLY else c not in SKIP))
    quiet = quiet + 1 if busy < 5 else 0
print(f'quiet after {time.time() - t0:.0f} s' if quiet >= WINDOWS else 'not quiet after 30 min, going on', flush=True)
