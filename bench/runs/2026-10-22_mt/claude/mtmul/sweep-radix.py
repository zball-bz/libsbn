# Table of a sweep-radix run: W1 = the serial product (mtprof's "serial" line), W2/W4/W8 = the team product.
import re
import sys
from collections import defaultdict

d = defaultdict(dict)
for line in open(sys.argv[1]):
    m = re.match(r'M(\d) N (\d+) (\w+) n (\d+) serial: ([\d.]+) us', line)
    if m:
        d[(int(m[1]), int(m[2]), m[3], int(m[4]))][0] = float(m[5])
    m = re.match(r'M(\d) N (\d+) (\w+) n (\d+) W(\d+): whole ([\d.]+)', line)
    if m and int(m[5]) > 1:
        d[(int(m[1]), int(m[2]), m[3], int(m[4]))][int(m[5])] = float(m[6])
print("M  N       op  limbs   serial  W2      W4      W8     | W2x  W4x  W8x")
for k in sorted(d):
    v = d[k]
    s = v.get(0)
    if not s:
        continue
    print(f"{k[0]}  {k[1]:6d}  {k[2]} {k[3]:6d} " + " ".join(f"{v.get(w, 0):7.1f}" for w in (0, 2, 4, 8)) + " | " +
          " ".join(f"{s / v[w]:.2f}" if w in v else "  - " for w in (2, 4, 8)))
