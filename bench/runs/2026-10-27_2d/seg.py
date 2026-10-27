# usage: seg.py TUNE.ndjson (a tune unbal run: xz -dc ~/.local/share/bh/archive/<run>.ndjson.xz)
"""Band rules on the tuner's dense points (tune_j.ndjson): fit on some short sides, evaluate on the neighbouring one."""
import json, collections, math, sys
R = ('whole', 'pq16-m2', 'pq16-m4', 'pq16-m8')
d = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r.get('t') != 'm': continue
    an, bn = r['x']; v = r['a']['ver']
    if v in R: d[(bn, an)][v] = r['ns']
# dense points: a = llround(b 2^(j/16)); sub-rows: b with >= 20 such points
pts = collections.defaultdict(dict)
for (bn, an), v in d.items():
    j = round(16 * math.log2(an / bn))
    if abs(an - round(bn * 2 ** (j / 16))) > 0 or 'whole' not in v: continue
    t = [v.get(k, math.inf) for k in R]
    for i in (2, 3):   # a missing m: the smaller m's plan (dedupe) when that one blocked
        if t[i] == math.inf: t[i] = t[i - 1]
    for i in (1, 2, 3):   # none blocks: the kernel falls back to the route by the total
        if t[i] == math.inf: t[i] = t[0]
    pts[bn][j] = t
subs = sorted(b for b in pts if len(pts[b]) >= 20)
tol = 0.015
def loss(t, r): return math.log(t[r] / min(t))
def greedy(js, T, K=8):
    tl = tol
    while True:
        out, i, nb = {}, 0, 0
        while i < len(js):
            best, run = 0, 0
            for r in range(4):
                k = i
                while k < len(js) and T[js[k]][r] <= min(T[js[k]]) * (1 + tl): k += 1
                if k - i > run or (k - i == run and T[js[i]][r] < T[js[i]][best]): best, run = r, k - i
            for k in range(i, i + run): out[js[k]] = best
            nb += 1 if (nb or best) else 0
            i += run
        if nb + 1 <= K: return out
        tl *= 1.5
def dp(js, Ts, K=8, pen=0.0, cap=None, lam=10.0, noW=False):
    """min sum over the sets in Ts of the loss, at most K table bands (a leading by-the-total band free)"""
    INF = math.inf
    n = len(js)
    L = (lambda x: x + lam * max(0.0, x - math.log(cap))) if cap else (lambda x: x)
    c = [[sum(L(loss(T[j], r)) for T in Ts if j in T) for r in range(4)] for j in js]
    # state: (k bands used, r, lead: still in the leading by-the-total band)
    f = {(0, 0, True): c[0][0]}
    for r in (1, 2, 3): f[(1, r, False)] = c[0][r] + pen
    back = [dict((s, None) for s in f)]
    for i in range(1, n):
        g, bk = {}, {}
        for (k, r, lead), v in f.items():
            for r2 in range(4):
                if r2 == r: s2 = (k, r, lead)
                else:
                    if lead and r2 == 0: continue
                    if noW and r2 == 0: continue
                    s2 = (k + 1, r2, False)
                    if s2[0] > K - 1: continue   # one band kept for the tail
                w = v + c[i][r2] + (pen if r2 != r else 0)
                if w < g.get(s2, INF): g[s2], bk[s2] = w, (k, r, lead)
        f = g; back.append(bk)
    s = min(f, key=f.get)
    out = {}
    for i in range(n - 1, -1, -1):
        out[js[i]] = s[1]; s = back[i][s]
    return out
def ev(route, T):
    return [T[j][route[j]] / min(T[j]) for j in route if j in T]   # against the fastest at that point
def evw(route, T):
    return [T[j][route[j]] / T[j][0] for j in route if j in T]     # against the route by the total
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
# 27i-like: per quarter-octave row (4 short sides from the row's first), one m (the least loss over the top 8 points of
# the row's sides) and one threshold (the largest over the sides of the lowest ratio from which that m stays within the
# tolerance of the route by the total at every larger point and wins there)
quarter = {}
for i in range(0, len(subs), 4):
    g = subs[i:i + 4]
    lossm = {r: sum(loss(pts[b][j], r) for b in g for j in sorted(pts[b])[-8:]) for r in (1, 2, 3)}
    m = min(lossm, key=lossm.get)
    thr = -1
    for b in g:
        t = None
        for j in sorted(pts[b], reverse=True):
            T = pts[b][j]
            if T[m] > T[0] * (1 + tol): break
            if T[m] < T[0]: t = j
        thr = max(thr, t if t is not None else 10 ** 9)
    for b in g: quarter[b] = (m, thr)
def thr_of(T, js, routes=(1, 2, 3)):
    # the lowest point from which the best blocked route stays within tol of W at every larger point and wins there
    t = None
    for j in sorted(js, reverse=True):
        bb = min(T[j][r] for r in routes)
        if bb > T[j][0] * (1 + tol): break
        if bb < T[j][0]: t = j
    return t if t is not None else 10 ** 9
def thr6(T, js, far=1.05, span=16):
    # the lowest point t where the best chunks win and stay within tol up to t + span, within `far` above
    best = None
    for t in sorted(js, reverse=True):
        bt = min(T[t][1:])
        if not bt < T[t][0]: continue
        if all(min(T[j][1:]) <= T[j][0] * ((1 + tol) if j < t + span else far) for j in js if j > t): best = t
    return best if best is not None else 10 ** 9
def thr7(T, js, cap=1.05):
    # as thr_of, but a point over the tolerance (at most cap) whose two neighbours the chunks win does not stop the scan
    t = None
    sj = sorted(js)
    win = {j: min(T[j][1:]) < T[j][0] for j in sj}
    for i in range(len(sj) - 1, -1, -1):
        j = sj[i]
        bb = min(T[j][1:])
        if bb > T[j][0] * (1 + tol):
            iso = 0 < i < len(sj) - 1 and win[sj[i - 1]] and win[sj[i + 1]] and bb <= T[j][0] * cap
            if not iso: break
        if bb < T[j][0]: t = j
    return t if t is not None else 10 ** 9
qthr = {}
for i in range(0, len(subs), 4):
    g = subs[i:i + 4]
    t = max(thr_of(pts[b], pts[b]) for b in g)
    for b in g: qthr[b] = t
def above(js, T, t, K=4):
    # W below t; above, at most K-1 bands among the m (least loss)
    hi = [j for j in js if j >= t]
    out = {j: 0 for j in js if j < t}
    if not hi: return out
    sub = {j: [math.inf] + T[j][1:] for j in hi}
    for j in hi:
        m = min(sub[j][1:])
        sub[j] = [m * 100] + T[j][1:]   # W not allowed above the threshold
    out.update(dp(hi, [sub], K=K))
    return out
res = collections.defaultdict(lambda: collections.defaultdict(list))
for i, b in enumerate(subs):
    prev = [x for x in subs[max(0, i - 1):i] if abs(math.log2(x / b)) < 0.1]
    js = sorted(pts[b])
    nxt = [x for x in subs[i + 1:i + 2] if abs(math.log2(x / b)) < 0.1]
    rules = {'S1 greedy': greedy(js, pts[b]), 'S2 dp own': dp(js, [pts[b]]),
             'S3 dp own+prev': dp(js, [pts[b]] + [pts[x] for x in prev]),
             'S3p dp own+prev pen.02': dp(js, [pts[b]] + [pts[x] for x in prev], pen=0.02),
             'S3k4 dp own+prev K4': dp(js, [pts[b]] + [pts[x] for x in prev], K=4),
             'S3k2 dp own+prev K2': dp(js, [pts[b]] + [pts[x] for x in prev], K=2),
             'W only': {j: 0 for j in js},
             'S2k4 dp own K4': dp(js, [pts[b]], K=4),
             'H1 own thr + m bands': above(js, pts[b], thr_of(pts[b], js)),
             'H1k2 own thr + one m': above(js, pts[b], thr_of(pts[b], js), K=2),
             'H7 thr isolated <=5% ok': above(js, pts[b], thr7(pts[b], js)),
             'H7b thr isolated <=3% ok': above(js, pts[b], thr7(pts[b], js, cap=1.03)),
             'H6b thr 1.5% octave, 3% above': above(js, pts[b], thr6(pts[b], js, far=1.03)),
             'H5 dp lead W, m bands': dp(js, [pts[b]], K=4, noW=True),
             'H5c dp lead W, m bands, cap1.05': dp(js, [pts[b]], K=4, noW=True, cap=1.05),
             'H5c3 dp lead W, m bands, cap1.03': dp(js, [pts[b]], K=4, noW=True, cap=1.03),
             'H1k3 own thr + 2 m bands': above(js, pts[b], thr_of(pts[b], js), K=3),
             'H2 quarter thr + m bands': above(js, pts[b], qthr[b]),
             'H3 27i thr + m bands': above(js, pts[b], quarter[b][1]),
             'C3 K4 cap1.03 lam10': dp(js, [pts[b]], K=4, cap=1.03),
             'C3 K4 cap1.03 lam100': dp(js, [pts[b]], K=4, cap=1.03, lam=100),
             'C5 K4 cap1.05 lam10': dp(js, [pts[b]], K=4, cap=1.05),
             'C3p K4 cap1.03 own+prev': dp(js, [pts[b]] + [pts[x] for x in prev], K=4, cap=1.03),
             'S2k2 dp own K2': dp(js, [pts[b]], K=2),
             '27i-like': {j: (quarter[b][0] if j >= quarter[b][1] else 0) for j in js},
             'best': {j: min(range(4), key=lambda r: pts[b][j][r]) for j in js}}
    for name, route in rules.items():
        res[name]['own'] += ev(route, pts[b])
        res[name]['own/W'] += evw(route, pts[b])
        res[name]['nbands'].append(sum(1 for k in range(1, len(js)) if route[js[k]] != route[js[k - 1]]) + 1)
        for x in nxt:
            res[name]['nextB'] += [pts[x][j][route[j]] / min(pts[x][j][1:]) for j in route if j in pts[x] and route[j]]
            res[name]['next'] += ev(route, pts[x])
            res[name]['next/W'] += evw(route, pts[x])
for name, r in res.items():
    pw = lambda key, t: 100 * sum(v > t for v in r[key]) / len(r[key])
    print('%-24s own/W %.4f next/W %.4f interval %.4f | own/W>1.05 %.1f%% >1.10 %.1f%% | next/W>1.05 %.1f%% >1.10 %.1f%% | bands %.1f' % (
        name, gm(r['own/W']), gm(r['next/W']), math.sqrt(gm(r['own/W']) * gm(r['next/W'])), pw('own/W', 1.05), pw('own/W', 1.10),
        pw('next/W', 1.05), pw('next/W', 1.10), sum(r['nbands']) / len(r['nbands'])) +
          ('  | next vs best m: geo %.4f >1.10 %.1f%%' % (gm(r['nextB']), pw('nextB', 1.10)) if r['nextB'] else ''))
