#!/usr/bin/env python3
# usage: retry.py SEGS [TIMERS]. The bh segments of run.sh: before each, wait until CPUs 3 and 19 are idle (< 1 % busy over 3 s, at most 15 min); after
# each, read the run's hygiene; a flagged run is tagged +invalid and retried (at most 4 times)
import re, subprocess, sys, time
root = '/home/dev/bigint/libsbn_v4'
T = sys.argv[2] if len(sys.argv) > 2 else f'{root}/build/scratch/logbig/timers'   # (the timers: tools/build.py ndjson --out T)
env = dict(__import__('os').environ)
env.setdefault('V4_VER', 'v4-1105g'), env.setdefault('V4_CODE', '3990bec74e423897')
R = ['flock', '-w', '120', '/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock', 'taskset', '-c', '2-5', '/home/dev/bigint/bh/bin/bh']
segs = [l.split() for l in open(sys.argv[1]) if l.strip()]
def busy(cpus, dt=3.0):
    def st():
        v = {}
        for l in open('/proc/stat'):
            if l.startswith('cpu') and l[3].isdigit():
                f = l.split(); c = int(f[0][3:]); n = list(map(int, f[1:]))
                v[c] = (n[0] + n[1] + n[2] + n[5] + n[6] + n[7], sum(n))
        return v
    a = st(); time.sleep(dt); b = st()
    return max((b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1]) for c in cpus)
def quiet(limit=900):
    t0 = time.time()
    while time.time() - t0 < limit:
        if busy([3, 19]) < 0.01: return True
    return False
for s in segs:
    for attempt in range(4):
        if not quiet():
            print(' '.join(s), 'attempt', attempt, ': CPUs 3/19 never quiet for 15 min', flush=True)
        run_sh = env.get('RUN_SH', f'{root}/bench/runs/2026-11-05_log_large/run.sh')   # (another campaign's: RUN_SH)
        p = subprocess.run(['sh', run_sh, T, *s], cwd=root, env=env,
                           capture_output=True, text=True)
        m = re.search(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', p.stdout + p.stderr)
        if not m:
            print(' '.join(s), 'no run id:', (p.stdout + p.stderr)[-300:], flush=True); break
        u = m.group(0)
        ls = subprocess.run(R + ['ls', u], capture_output=True, text=True).stdout
        hy = [l for l in ls.split('\n') if l.startswith('hygiene')]
        hy = hy[0] if hy else 'hygiene: ?'
        print(' '.join(s), attempt, u, hy, flush=True)
        if hy.strip() == 'hygiene: ok' and p.returncode == 0: break
        subprocess.run(R + ['tag', u, '+invalid'], capture_output=True)
print('RETRY DONE', flush=True)
