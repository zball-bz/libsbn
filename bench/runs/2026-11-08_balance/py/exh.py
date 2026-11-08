# exhaustive halves (power-of-two ranks): every 2-partition at every node, memoized; the bound of the plan structure
import sys, functools
from groups import load
from plan import make_plan
for fn in sys.argv[1:]:
    W, fork, fold, t, est = load(fn)
    n = len(t)
    @functools.lru_cache(maxsize=None)
    def best(mask, w):
        S = [j for j in range(n) if mask >> j & 1]
        if w <= 1: return sum(t[j][1] + fold[1] for j in S)
        v = sum(t[j][w] + (0 if len(S) == 1 else fold[w]) for j in S)
        if len(S) >= 2:
            lo = S[0]; rest = [j for j in S if j != lo]
            w0 = w // 2
            for sub in range(1 << len(rest)):   # lo always in part a
                a = 1 << lo
                for i, j in enumerate(rest):
                    if sub >> i & 1: a |= 1 << j
                b = mask & ~a
                if not b: continue
                x = max(best(a, w0), best(b, w - w0)) + fold[w] + fork
                if x < v: v = x
        return v
    cur = make_plan(t, fold, fork, (0, 1))(tuple(range(n)), W, True)[0]
    flat = make_plan(t, fold, fork, (0, 1, 2))(tuple(range(n)), W, True)[0]
    e = best((1 << n) - 1, W)
    print(f"{fn.split('/')[-1]:16s} n {n} cur {cur:9.3f} cur+flat {flat/cur:.3f} exhaustive {e/cur:.3f}", flush=True)
