# runb.py ROUNDS REPS "k:W,..." "name=ENV=V;ENV2=V2|name2=..." : interleaved processes of pt.bin (pinned caller), per config the
# median burst ms and median exp ms over the warm reps of all processes
import subprocess, sys, statistics, os, re
rounds, reps = int(sys.argv[1]), int(sys.argv[2])
cfgs = [tuple(map(int, c.split(':'))) for c in sys.argv[3].split(',')]
arms = []
for a in sys.argv[4].split('|'):
    name, _, env = a.partition('=')
    arms.append((name, dict(e.split('=', 1) for e in env.split(';') if e)))
L = ['flock', '/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock', 'flock', '/home/dev/bigint/libsbn_v3/build/benchmark.lock']
for k, W in cfgs:
    res = {}
    for r in range(rounds):
        for name, env in (arms if r % 2 == 0 else arms[::-1]):
            e = dict(os.environ, HUGE='1', **env)
            out = subprocess.run(L + ['taskset', '-c', '12', './' + os.environ.get('BIN', 'pt.bin'), str(k), str(W), str(reps)], capture_output=True, text=True, env=e).stderr
            b = [float(m) for m in re.findall(r'^forks: burst ([0-9.]+) ms', out, re.M)][1:]
            t = [float(m) * 1e3 for m in re.findall(r'^== k \d+ W\d+: ([0-9.]+) s', out, re.M)][1:]
            idle = [float(m) for m in re.findall(r'parts \d+ forks: in [0-9.]+%, idle ([0-9.]+)%', out)][1:]
            res.setdefault(name, []).append((b, t, idle))
    base = None
    for name, _ in arms:
        b = statistics.median([x for v in res[name] for x in v[0]]) if res[name][0][0] else float('nan')
        t = statistics.median([x for v in res[name] for x in v[1]])
        i = statistics.median([x for v in res[name] for x in v[2]]) if res[name][0][2] else float('nan')
        if base is None: base = (b, t)
        print(f"k {k} W{W} {name:8s}: burst {b:9.3f} ms ({b/base[0]:.3f})  exp {t:9.3f} ms ({t/base[1]:.3f})  part idle {i:4.1f}%", flush=True)
