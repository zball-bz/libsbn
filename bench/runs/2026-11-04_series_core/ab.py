# ABBA over the probe pair: args A B digits... ; prints per row base/new q and v, and new/base ratios
import subprocess, sys, collections
A, B = sys.argv[1], sys.argv[2]
digits = sys.argv[3:]
res = {A: collections.defaultdict(list), B: collections.defaultdict(list)}
for exe in (A, B, B, A):
    out = subprocess.run([exe] + digits, capture_output=True, text=True, check=True).stdout
    for l in out.split('\n'):
        f = l.split()
        if len(f) < 8: continue
        key = (f[0], int(f[1]))
        res[exe][key].append((float(f[3]), float(f[5]), float(f[7])))
print(f"{'const':8} {'digits':>7} {'q base':>8} {'q new':>8} {'v base':>9} {'v new':>9} {'d new':>9} {'q n/b':>6} {'v n/b':>6}")
for key in res[A]:
    a = [min(x[i] for x in res[A][key]) for i in range(3)]
    b = [min(x[i] for x in res[B][key]) for i in range(3)]
    print(f"{key[0]:8} {key[1]:7} {a[0]:8.2f} {b[0]:8.2f} {a[1]:9.2f} {b[1]:9.2f} {b[2]:9.2f} {b[0]/a[0]:6.3f} {b[1]/a[1]:6.3f}")
