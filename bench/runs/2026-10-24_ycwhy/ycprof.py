#!/usr/bin/env python3
"""Sampled profile of y-cruncher's product (2026-10-24): one case through the bh helper (launcher.py, -TD:W) under
perf record (user-space cycles or instructions, every PERIOD events; the gdb-launched y-cruncher inherits it), then
the samples' instruction addresses bucketed into functions: y-cruncher is stripped, so function starts are the
direct call targets of its disassembly (objdump), an address belongs to the last start at or below it. Run under
pinrun_mt.py.

    ycprof.py OUTDIR W op x ms reps event period
"""
import bisect
import collections
import json
import os
import re
import subprocess
import sys

ART = '/home/dev/bigint/libsbn_v4-port/build/yc_mul_mt/artifact.json'
LAUNCHER = '/home/dev/bigint/libsbn_v4-port/build/yc_mul_mt/launcher.py'
YC = '/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/Binaries/24-ZN5 ~ Komari'

out, w, op, x, ms, reps, event, period = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), \
    float(sys.argv[5]), int(sys.argv[6]), sys.argv[7], int(sys.argv[8])
os.makedirs(out, exist_ok=True)
tsv = os.path.join(out, 'requests.tsv')
with open(tsv, 'w') as f:
    f.write(f'{"%024x" % (x * 11 + reps)} {op} {x} {x} 10 0 0 {w} 1 20261017 normalized_random warm_engine_fresh_call 1 '
            f'34359738368 {int(ms * 2e7)} 1 yc.product:{",".join(map(str, range(reps)))} residue\n')
data = os.path.join(out, 'perf.data')
if not os.path.exists(data):
  subprocess.run(['perf', 'record', '-q', '-e', f'{event}:u', '-c', str(period), '-o', data, '--', sys.executable, '-B',
                LAUNCHER, ART, '--run', tsv, '600'], capture_output=True, check=True)
calls = sum((r.get('calls') or 0) + (r.get('warm_calls') or 0)
            for r in map(json.loads, open(os.path.join(out, 'yc-runtime', 'samples.jsonl'))) if r.get('kind') == 'sample')
script = subprocess.run(['perf', 'script', '-i', data, '-F', 'ip,dso'], capture_output=True, text=True).stdout
starts = set()
dis = subprocess.run(['objdump', '-d', '--no-show-raw-insn', YC], capture_output=True, text=True).stdout
for m in re.finditer(r'\bcall\s+([0-9a-f]+)\b', dis):
    starts.add(int(m.group(1), 16))
starts = sorted(starts)
hits = collections.Counter()
other = collections.Counter()
for line in script.splitlines():
    m = re.match(r'\s*([0-9a-f]+)\s+\((.*)\)\s*$', line)
    if not m:
        continue
    ip, dso = int(m.group(1), 16), m.group(2)
    if 'Komari' in dso:
        i = bisect.bisect_right(starts, ip) - 1
        hits[starts[i] if i >= 0 else 0] += 1
    else:
        other[dso] += 1
total = sum(hits.values()) + sum(other.values())
json.dump({'calls': calls, 'period': period, 'event': event, 'total_samples': total,
           'functions': {hex(k): v for k, v in hits.most_common()}, 'other_dso': dict(other.most_common(10))},
          open(os.path.join(out, 'profile.json'), 'w'), indent=1)
ips = collections.Counter()
for line in script.splitlines():
    m = re.match(r'\s*([0-9a-f]+)\s+\((.*)\)\s*$', line)
    if m and 'Komari' in m.group(2):
        ips[int(m.group(1), 16) & ~63] += 1
json.dump({hex(k): v for k, v in ips.most_common(4000)}, open(os.path.join(out, 'lines.json'), 'w'))
os.remove(data)
print(out, 'calls', calls, 'samples', total, 'per call (M events)', round(total * period / max(calls, 1) / 1e6, 2))
for k, v in hits.most_common(25):
    print(f'  {k:#x} {100 * v / total:5.1f} % {v * period / max(calls, 1) / 1e6:7.2f} M/call')
for k, v in other.most_common(5):
    print(f'  [{k}] {100 * v / total:5.1f} %')
