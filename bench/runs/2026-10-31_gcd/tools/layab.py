# scratch: W1 gcd probe A/B over paired random layouts: per seed both arms linked with one symbol order (tools/layout.py),
# run A B or B A (alternating by seed) through ab.py pinned --cpu 3; prints per-size B/A per seed and the geomean.
import hashlib, math, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, 'tools')
import layout
ROOT = os.getcwd()
A, B = sys.argv[1], sys.argv[2]          # archives
seeds = int(sys.argv[3]); sizes = sys.argv[4:]
obj = 'build/scratch/mtprobe.o'
names = sorted(set(layout.function_symbols([A, obj])) | set(layout.function_symbols([B, obj])))
res = {n: [] for n in sizes}
for s in range(seeds):
    seed = 0x5eed0 + s
    order = Path(f'build/scratch/order{s}.txt')
    layout.write_order(seed, names, order)
    exe = {}
    for arm, lib in (('A', A), ('B', B)):
        exe[arm] = f'build/scratch/lay{arm}'
        subprocess.run(['flock', '/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock', 'flock',
                        '/home/dev/bigint/libsbn_v3/build/benchmark.lock', 'taskset', '-c', '2-5', 'clang++',
                        '-fuse-ld=lld', obj, lib, '-pthread', '-lm', f'-Wl,--symbol-ordering-file={order}',
                        *layout.LINK_FLAGS, '-o', exe[arm]], check=True)
    t = {}
    for arm in (('A', 'B') if s % 2 == 0 else ('B', 'A')):
        out = subprocess.run(['python3', '-B', 'bench/ab/ab.py', 'pinned', '--cpu', '3', '--', exe[arm], 'gcd', *sizes],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            f = line.split()
            if f and f[0] == 'gcd': t[(arm, f[1])] = float(f[3])
    for n in sizes:
        if ('A', n) in t and ('B', n) in t:
            res[n].append(t[('B', n)] / t[('A', n)])
    print(f'seed {s}: ' + ' '.join(f'{n} {t.get(("B", n), 0) / t.get(("A", n), 1):.4f}' for n in sizes), flush=True)
    for arm in exe: os.remove(exe[arm])
    os.remove(order)
for n in sizes:
    r = res[n]
    g = math.exp(sum(map(math.log, r)) / len(r))
    print(f'{n}: B/A {g:.4f} over {len(r)} layouts (min {min(r):.4f} max {max(r):.4f})')
