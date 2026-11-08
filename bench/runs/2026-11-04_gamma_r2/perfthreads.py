#!/usr/bin/env python3
# run CMD, attach perf stat --per-thread once its team threads exist; print the per-thread counters with each
# thread's CPU (its affinity)
import os, sys, subprocess, time
out = sys.argv[1]; n = int(sys.argv[2]); cmd = sys.argv[3:]
p = subprocess.Popen(cmd)
while len(os.listdir(f'/proc/{p.pid}/task')) < n:
    time.sleep(0.001)
tids = sorted(int(t) for t in os.listdir(f'/proc/{p.pid}/task'))
aff = {}
for t in tids:
    for l in open(f'/proc/{p.pid}/task/{t}/status'):
        if l.startswith('Cpus_allowed_list'): aff[t] = l.split()[1]
q = subprocess.Popen(['perf', 'stat', '--per-thread', '-p', str(p.pid), '-x,', '-o', out, '-e',
                      'task-clock,cycles,instructions,msr/aperf/,msr/mperf/,msr/tsc/'])
p.wait(); q.wait()
rows = {}
for l in open(out):
    f = l.strip().split(',')
    if len(f) < 4 or not f[0].count('-'): continue
    name, val, ev = f[0], f[1], f[3]
    tid = int(name.rsplit('-', 1)[1])
    rows.setdefault(tid, {})[ev] = float(val) if val.replace('.', '').isdigit() else float('nan')
print('tid cpu task-s cyc/task-GHz IPC aperf/mperf*base unhalted-frac(mperf/tsc) Ginstr')
for t in sorted(rows):
    r = rows[t]; tc = r.get('task-clock', 0) / 1e3; cy = r.get('cycles', 0); ins = r.get('instructions', 0)
    ap = r.get('msr/aperf/', 0); mp = r.get('msr/mperf/', 0); ts = r.get('msr/tsc/', 0)
    if tc < 0.5: continue
    print(f"{t} {aff.get(t,'?'):>5} {tc:7.2f} {cy/tc/1e9 if tc else 0:5.2f} {ins/cy if cy else 0:5.3f} {ap/mp if mp else 0:6.3f} {mp/ts if ts else 0:6.3f} {ins/1e9:8.2f}")
