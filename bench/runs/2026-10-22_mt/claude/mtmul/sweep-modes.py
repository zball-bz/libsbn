import sys, re, collections
d = collections.defaultdict(dict)
for line in open(sys.argv[1]):
    m = re.match(r'm(\d) N (\d+) (\w+) n \d+ W(\d+): whole ([\d.]+)', line)
    if m: d[(int(m[2]), m[3])][(int(m[1]), int(m[4]))] = float(m[5])
print("N       op   W1    | W2 q/s/r               | W4 s/r         | W8 s/r")
for k in sorted(d):
    v = d[k]; w1 = v.get((3,1)) or v.get((2,1))
    def f(m, w):
        x = v.get((m, w)); return f"{x:7.1f}" if x else "     - "
    print(f"{k[0]:6d} {k[1]:4s} {w1:6.1f} | {f(1,2)}{f(2,2)}{f(3,2)} | {f(2,4)}{f(3,4)} | {f(2,8)}{f(3,8)}  rows W2 {w1/v[(3,2)]:.2f}x W4 {w1/v[(3,4)]:.2f}x W8 {w1/v[(3,8)]:.2f}x")
