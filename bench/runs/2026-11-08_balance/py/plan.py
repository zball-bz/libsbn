# the planner's part recursion (fexp_parts.hpp part_plan_, rooms ignored) on the dumped predicted times, and other groupings
import sys, re, functools, random
from groups import load
PAR_EFF = 0.85
def par_time(wt, r): return wt if r <= 1 else wt / (PAR_EFF * r)
def part_groups(wt, w):
    n = len(wt); total = sum(wt)
    def fit(T):
        out = []; used = 0
        for i in range(n):
            if wt[i] > T:
                r = 2
                while r <= w and par_time(wt[i], r) > T: r += 1
                if r > w: return None
                out.append([wt[i], r, [i]]); used += r; continue
            b = next((g for g in out if g[1] == 1 and g[0] + wt[i] <= T), None)
            if b is None: b = [0, 1, []]; out.append(b); used += 1
            b[0] += wt[i]; b[2].append(i)
        return out if used <= w else None
    lo, hi = total / w, total
    for _ in range(40):
        if hi - lo <= 1e-6 * hi: break
        mid = (lo + hi) / 2
        if fit(mid): hi = mid
        else: lo = mid
    g = fit(hi); used = sum(x[1] for x in g)
    while used < w:
        s = max(range(len(g)), key=lambda j: par_time(g[j][0], g[j][1]))
        if len(g[s][2]) == 1: g[s][1] += 1; used += 1; continue
        a = g[s]; g[s] = [0, a[1], []]; b = [0, 1, []]; g.append(b); used += 1
        for i in a[2]:
            d = g[s] if g[s][0] <= b[0] else b
            d[0] += wt[i]; d[2].append(i)
    return g
def chunk_split(S, w, t):
    ords = sorted(S, key=lambda j: -t[j][1])
    wt = [t[j][1] for j in ords]
    g = part_groups(wt, w)
    gi = sorted(range(len(g)), key=lambda j: -g[j][1])
    r = [0, 0]; sets = [[], []]
    for j in gi:
        s = 0 if r[0] <= r[1] else 1
        r[s] += g[j][1]; sets[s] += [ords[i] for i in g[j][2]]
    return sets[0], r[0], sets[1], r[1]
def halves_lpt(S, w, t):
    w0 = w // 2; ords = sorted(S, key=lambda j: -t[j][w0]); load = [0, 0]; sets = [[], []]
    for j in ords:
        s = 0 if load[0] <= load[1] else 1
        load[s] += t[j][w0]; sets[s].append(j)
    if not sets[0] or not sets[1]:
        sets = [[ords[0]], ords[1:]]
    return sets[0], w0, sets[1], w - w0
def flat_groups(S, w, t, fold):
    # leaves' groups of power-of-two ranks within T (largest first; one-rank groups by best fit), the halves by
    # the groups (largest rank count first, into the half with room and the lesser load)
    S = list(S); p2 = [r for r in (1, 2, 4, 8, 16) if r <= w]
    def pack(T):
        gs = []
        for j in sorted(S, key=lambda j: -t[j][1]):
            if t[j][1] <= T:
                cand = [g for g in gs if g[1] + t[j][g[0]] + fold[g[0]] <= T]
                if cand:
                    g = max(cand, key=lambda g: g[1]); g[1] += t[j][g[0]] + fold[g[0]]; g[2].append(j)
                else: gs.append([1, t[j][1] + fold[1], [j]])
            else:
                rs = [r for r in p2 if t[j][r] + fold[r] <= T]
                if not rs: return None
                gs.append([rs[0], t[j][rs[0]] + fold[rs[0]], [j]])
        return gs if sum(g[0] for g in gs) <= w else None
    lo, hi = 0, sum(t[j][1] + fold[1] for j in S)
    for _ in range(50):
        mid = (lo + hi) / 2
        if pack(mid): hi = mid
        else: lo = mid
    gs = pack(hi)
    spare = w - sum(g[0] for g in gs)
    while spare:
        g = max(gs, key=lambda g: g[1])
        if 2 * g[0] > w or g[0] > spare: break
        r = 2 * g[0]; ld = sum(t[j][r] + fold[r] for j in g[2])
        if ld >= g[1]: break
        spare -= g[0]; g[0] = r; g[1] = ld
    w0 = w // 2; half = [[0, 0, []], [0, 0, []]]   # ranks, load, chunks
    for g in sorted(gs, key=lambda g: (-g[0], -g[1])):
        ok = [h for h in half if h[0] + g[0] <= w0]
        if not ok: ok = half
        h = min(ok, key=lambda h: h[1] / max(1, w0 - h[0]) if h[0] < w0 else 1e9)
        h[0] += g[0]; h[1] += g[1]; h[2] += g[2]
    if not half[0][2] or not half[1][2]: return None
    return half[0][2], w0, half[1][2], w - w0
def make_plan(t, fold, fork, hows):
    @functools.lru_cache(maxsize=None)
    def plan(S, w, top):
        S = list(S)
        if w <= 1: return sum(t[j][1] + fold[1] for j in S), ('leaf', w, S)
        best = (sum(t[j][w] + (0 if len(S) == 1 else fold[w]) for j in S), ('serial', w, S))
        if len(S) >= 2:
            for how in hows:
                if how == 0 and w & (w - 1): continue
                g = halves_lpt(S, w, t) if how == 0 else chunk_split(S, w, t) if how == 1 else flat_groups(S, w, t, fold)
                if g is None: continue
                a, w0, b, w1 = g
                if not a or not b or w0 < 1 or w1 < 1: continue
                ta, pa = plan(tuple(sorted(a)), w0, False); tb, pb = plan(tuple(sorted(b)), w1, False)
                v = max(ta, tb) + fold[w] + fork
                if v < best[0]: best = (v, ('split', w, how, pa, pb))
        return best
    return plan
def show(p, d=0):
    if p[0] == 'split': return f"[{p[1]}:{'HCG'[p[2]]} " + show(p[3], d + 1) + ' ' + show(p[4], d + 1) + ']'
    return f"{p[1]}{p[0][0]}:" + ''.join(chr(97 + j) for j in sorted(p[2]))
if __name__ == '__main__':
    for fn in sys.argv[1:]:
        W, fork, fold, t, est = load(fn)
        S = tuple(range(len(t)))
        r = {}
        for name, hows in (('cur', (0, 1)), ('halves', (0,)), ('split25', (1,)), ('flat', (2,)), ('cur+flat', (0, 1, 2))):
            v, p = make_plan(t, fold, fork, hows)(S, W, True); r[name] = (v, p)
        print(f"{fn.split('/')[-1]:16s} planner {est:9.3f} | py cur {r['cur'][0]:9.3f} | halves {r['halves'][0]/r['cur'][0]:.3f} split25 {r['split25'][0]/r['cur'][0]:.3f} flat {r['flat'][0]/r['cur'][0]:.3f} cur+flat {r['cur+flat'][0]/r['cur'][0]:.3f}")
        if '-v' in sys.argv[0:1] or len(sys.argv) < 4: print('   cur:', show(r['cur'][1]), '\n   c+f:', show(r['cur+flat'][1]))
