# interleaved per-process timing: run.py ROUNDS "k:W,k:W" bin1 bin2 ... (each process: HUGE=1, the caller pinned to CPU 12, 2 reps; the warm rep and the cold one)
import subprocess, sys, statistics, os, re
rounds = int(sys.argv[1]); cfgs = [tuple(map(int, c.split(':'))) for c in sys.argv[2].split(',')]; bins = sys.argv[3:]
env = dict(os.environ, HUGE='1')
res = {}
for k, W in cfgs:
    for r in range(rounds):
        order = bins if r % 2 == 0 else bins[::-1]
        for b in order:
            out = subprocess.run(['taskset', '-c', '12', './' + b, str(k), str(W), '2'], capture_output=True, text=True, env=env).stderr
            ts = [float(m) for m in re.findall(r'== k \d+ W\d+: ([0-9.]+) s', out)]
            q = re.findall(r'quote ([0-9.]+) V', out)
            res.setdefault((k, W, b), []).append((ts[0], ts[1], float(q[0]) if q else 0))
    for b in bins:
        v = res[(k, W, b)]
        warm = sorted(x[1] for x in v); cold = sorted(x[0] for x in v)
        print(f'k {k} W{W} {b:4s}: warm med {statistics.median(warm):.3f} min {warm[0]:.3f} | cold med {statistics.median(cold):.3f} | quote {v[0][2]:.1f}V | warm all {" ".join(f"{x:.3f}" for x in warm)}', flush=True)
