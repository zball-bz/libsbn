#!/usr/bin/env python3
# Long measurements (beyond ab.py pinned's 5 s cap; the owner asked for 1B digits): both benchmark locks in ab.py's
# order, the clock pinned on the CPU set and its siblings (bh freqpin, mt_khz), Tctl cooled before each command,
# the commands run with SBN_PERF_CPUS, the busy share of CPUs outside the set (siblings, others) reported per command.
# usage: longpin.py CPUS -- CMD [ARGS...] [--- CMD ...]
import os, sys, time, importlib.util, subprocess
sys.path.insert(0, '/home/dev/bigint/bh')
from bh import freqpin, runner as bhrunner, hostinfo
spec = importlib.util.spec_from_file_location('ab', '/home/dev/bigint/libsbn_v4/bench/ab/ab.py')
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
cpus_s = sys.argv[1]
cpus = hostinfo.cpulist(cpus_s)
rest = sys.argv[3:]
cmds, cur = [], []
for a in rest:
    if a == '---':
        cmds.append(cur); cur = []
    else:
        cur.append(a)
if cur: cmds.append(cur)
def stat():
    v = {}
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3].isdigit():
            f = l.split(); c = int(f[0][3:]); n = list(map(int, f[1:]))
            v[c] = (n[0] + n[1] + n[2] + n[5] + n[6] + n[7], sum(n))
    return v
pc = bhrunner.load_config().get('freq_pin')
held = ab.locks()
pin = freqpin.Pin(pc, cpus)
try:
    pin.apply()
    print('clock', pin.label(), 'on cpus', pin.info()['cpus'], flush=True)
    for c in cmds:
        w = ab.cool(60, 90)
        s0 = stat(); t0 = time.monotonic()
        p = subprocess.run(['taskset', '-c', cpus_s] + c, env=dict(os.environ, SBN_PERF_CPUS=cpus_s), capture_output=True, text=True)
        t1 = time.monotonic(); s1 = stat()
        sys.stdout.write(p.stdout); sys.stderr.write(p.stderr[-2000:])
        out = [c2 for c2 in s1 if c2 not in cpus]
        busy = {c2: 100.0 * (s1[c2][0] - s0[c2][0]) / max(1, s1[c2][1] - s0[c2][1]) for c2 in out}
        top = sorted(busy.items(), key=lambda kv: -kv[1])[:4]
        print('# exit %d, %.1f s wall, cooled %.1f s, busiest outside the set: %s' % (p.returncode, t1 - t0, w,
              ', '.join('cpu%d %.0f%%' % kv for kv in top)), flush=True)
finally:
    pin.restore()
    for f in held: f.close()
