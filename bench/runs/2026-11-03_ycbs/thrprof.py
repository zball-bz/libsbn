#!/usr/bin/env python3
"""Per-thread on-CPU time and code profile of one process from `perf record --switch-events` (perf script text).
usage: thrprof.py PERF.data COMM START END [MAP.json] [--bins S] [--top N] [--spin ADDR,ADDR...]
  COMM: the exec'd command name; START/END: seconds after its exec (the program's own log clock) or 'all'.
  MAP.json (ycmap.py) maps addresses of a stripped binary to its FDE functions; without it perf's symbols are used.
  --spin: functions whose samples count as waiting (spin loops), reported apart from work."""
import json, re, subprocess, sys, bisect, collections
args = sys.argv[1:]
opt = {}
for k in ('--bins', '--top', '--spin', '--json', '--pause'):
    if k in args:
        i = args.index(k); opt[k] = args[i + 1]; del args[i:i + 2]
data, comm, start, end = args[:4]
mp = json.load(open(args[4])) if len(args) > 4 and args[4] != '-' else None
fields = 'tid,time,ip,event' + ('' if mp else ',sym')
p = subprocess.run(['perf', 'script', '-i', data, '-F', fields, '--show-switch-events', '--show-task-events'],
                   capture_output=True, text=True)
t_exec, pid = None, None
lines = p.stdout.splitlines()
for l in lines:
    m = re.search(r'^\s*(\d+)\s+([\d.]+): PERF_RECORD_COMM exec: (.*):(\d+)/(\d+)', l)
    if m and m.group(3) == comm and t_exec is None:
        t_exec = float(m.group(2)); pid = int(m.group(4))
assert t_exec is not None, 'no exec of ' + comm
tids = {pid}
for l in lines:
    m = re.search(r'PERF_RECORD_FORK\((\d+):(\d+)\):\((\d+):(\d+)\)', l)
    if m and int(m.group(1)) == pid: tids.add(int(m.group(2)))
lo = float(start[1:]) if start.startswith('@') else t_exec + (0 if start == 'all' else float(start))
hi = float(end[1:]) if end.startswith('@') else t_exec + (1e9 if end == 'all' else float(end))
if mp:
    fns = mp['functions']; starts = [a for a, b in fns]
    def fname(ip):
        if ip >= 0xffff000000000000: return 'kernel'
        i = bisect.bisect_right(starts, ip) - 1
        if i >= 0 and ip < fns[i][1]: return hex(fns[i][0])
        return 'lib'
spin = set(opt.get('--spin', '').split(',')) - {''}
spin_ips = []
if '--pause' in opt:
    for l in open(opt['--pause']):
        m = re.match(r'^\s*([0-9a-f]+):\s+(pause|mwaitx|monitorx)\b', l)
        if m: spin_ips.append(int(m.group(1), 16))
spin_ips.sort()
def spinning(ip):
    i = bisect.bisect_right(spin_ips, ip + 64) - 1
    return i >= 0 and spin_ips[i] >= ip - 64
on = {}; busy = collections.Counter(); samples = collections.Counter(); per_tid = collections.defaultdict(collections.Counter)
nb = float(opt.get('--bins', 0)); bins = collections.defaultdict(lambda: [0.0, 0, 0])
def add_on(tid, a, b):
    a = max(a, lo); b = min(b, hi)
    if b <= a: return
    busy[tid] += b - a
    if nb:
        k = int((a - lo) / nb)
        while a < b:
            e = min(b, lo + (k + 1) * nb); bins[k][0] += e - a; a = e; k += 1
first_seen = {}
for l in lines:
    m = re.match(r'^\s*(\d+)\s+([\d.]+):\s+(.*)$', l)
    if not m: continue
    tid = int(m.group(1)); t = float(m.group(2)); rest = m.group(3)
    if tid not in tids: continue
    if rest.startswith('PERF_RECORD_SWITCH'):
        if 'OUT' in rest:
            if tid in on: add_on(tid, on.pop(tid), t)
            elif tid not in first_seen: add_on(tid, lo, t)
        else: on[tid] = t
        first_seen.setdefault(tid, t)
        continue
    if rest.startswith('PERF_RECORD'): continue
    first_seen.setdefault(tid, t)
    if not (lo <= t < hi): continue
    f = rest.split()
    ip = int(f[1], 16) if len(f) > 1 else 0
    name = fname(ip) if mp else (' '.join(f[2:]) if len(f) > 2 else '?')
    if name.startswith('[unknown]') or name == '': name = 'unknown'
    if spin_ips and spinning(ip): name = 'SPIN'; spin.add('SPIN')
    samples[name] += 1; per_tid[tid][name] += 1
    if nb:
        k = int((t - lo) / nb); bins[k][1 if name not in spin else 2] += 1
for tid, a in on.items(): add_on(tid, a, hi)
win = min(hi, max(float(l.split()[1].rstrip(':')) for l in lines if re.match(r'^\s*\d+\s+[\d.]+:', l))) - lo
tot = sum(busy.values()); ns = sum(samples.values()); nspin = sum(samples[s] for s in spin)
print('window %.3f s, threads seen %d, on-CPU %.2f thread-s = %.2f threads avg; samples %d, spin %.1f %%' % (
      win, len([t for t in busy if busy[t] > 0]), tot, tot / win, ns, 100.0 * nspin / max(1, ns)))
top = int(opt.get('--top', 30))
names = {}
if mp:
    for f, v in mp['refs'].items():
        n = [s for s in v if '::' in s] or v
        names[f] = n[0].replace('\n', ' ')[:70]
for name, c in samples.most_common(top):
    print('%7.2f %%  %6d  %-12s %s' % (100.0 * c / ns, c, name, names.get(name, '')))
print('per thread on-CPU s:', ' '.join('%.2f' % busy[t] for t in sorted(busy, key=lambda t: -busy[t]) if busy[t] > 0.01))
if nb:
    print('bins (%.3f s): avg threads on-CPU / work-sample share' % nb)
    for k in sorted(bins):
        b = bins[k]; print('%7.3f %5.2f %5.1f%%' % (k * nb, b[0] / nb, 100.0 * b[1] / max(1, b[1] + b[2])))
if '--json' in opt:
    json.dump({'samples': samples, 'busy': {str(k): v for k, v in busy.items()}, 'window': win}, open(opt['--json'], 'w'))
