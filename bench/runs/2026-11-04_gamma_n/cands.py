#!/usr/bin/env python3
# The candidates c 2^j (c odd to 15, the least at or above the error bound's n) for each digit count: the probe's
# command lines for longpin.py, two rounds, the second in reverse order. usage: cands.py PGAM digits...
import math, sys
pgam, digits = sys.argv[1], [int(x) for x in sys.argv[2:]]
cmds = []
for D in digits:
    P = math.ceil(D * math.log2(10)) + 64
    nmin = (P + 3 + math.log2(24)) / (8 / math.log(2))
    for c in range(1, 16, 2):
        n = c
        while n < nmin: n *= 2
        cmds.append(['env', f'GAMMA_N={n}', pgam, '1', str(D)])
rounds = cmds + cmds[::-1]
print(' --- '.join(' '.join(c) for c in rounds))
