import sys, re, collections
d = collections.defaultdict(list)
for line in open(sys.argv[1]):
    m = re.match(r's(\d) p\d N (\d+) (\w+) n \d+ W(\d+): whole ([\d.]+)', line)
    if m: d[(int(m[2]), m[3], int(m[4]), int(m[1]))].append(float(m[5]))
print("N       op   T  L    in place (2 passes)   staged (2 passes)    staged/in place")
for N in sorted({k[0] for k in d}):
    for op in ('mul', 'sqr'):
        for T in (2, 4, 8):
            a, b = d.get((N, op, T, 1)), d.get((N, op, T, 2))
            if not a or not b: continue
            print(f"{N:6d} {op} {T:2d} {N // 256 // T:4d}   {a[0]:7.1f} {a[1]:7.1f}        {b[0]:7.1f} {b[1]:7.1f}         {min(b) / min(a):.3f}")
