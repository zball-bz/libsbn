# offline groupings of the burst's chunks from the planner's predicted times (dump/d_k_W.txt)
import sys, re, math, itertools, functools
def load(fn):
    t, fold, est = [], None, None
    for line in open(fn):
        if line.startswith('dump'): W = int(line.split()[2]); fork = float(line.split()[-1])
        elif line.startswith('fold'): fold = [None] + [float(x) for x in line.split()[1:]]
        elif line.startswith('chunk'): t.append([None] + [float(x) for x in line.split(':')[1].split()])
        elif line.startswith('plan:'): est = float(re.search(r'est ([0-9.]+) ms', line).group(1))
    return W, fork, fold, t, est
def pack(t, fold, W, T, allowed):
    # groups within T (chunks largest first: a big one its own group of the fewest allowed ranks; the rest best fit into
    # one-rank groups, else a new one); returns (ranks used, groups) or None
    n = len(t); order = sorted(range(n), key=lambda j: -t[j][1])
    groups = []   # [r, load, [chunks]]
    for j in order:
        if t[j][1] <= T:
            best = None
            for g in groups:
                r = g[0]
                add = t[j][r] + fold[r]
                if g[1] + add <= T and (best is None or g[1] + add > best[1] + t[j][best[0]] + fold[best[0]]): best = g
            if best: best[1] += t[j][best[0]] + fold[best[0]]; best[2].append(j)
            else: groups.append([1, t[j][1], [j]])
        else:
            rs = [r for r in allowed if r <= W and t[j][r] <= T]
            if not rs: return None
            r = min(rs); groups.append([r, t[j][r], [j]])
    used = sum(g[0] for g in groups)
    return (used, groups) if used <= W else None
def tree_time(groups, fold, fork):
    # a binary tree over the groups (merge the two smallest-width parts... realized as halves by ranks): the makespan
    parts = [(g[1], g[0]) for g in groups]
    while len(parts) > 1:
        parts.sort(key=lambda p: p[1]); a = parts.pop(0); b = parts.pop(0)
        w = a[1] + b[1]; parts.append((max(a[0], b[0]) + fold[w] + fork, w))
    return parts[0][0], parts[0][1]
def best(t, fold, fork, W, allowed):
    lo, hi = 0.0, sum(t[j][1] for j in range(len(t))) * 2
    bestv = None
    for _ in range(60):
        mid = (lo + hi) / 2
        p = pack(t, fold, W, mid, allowed)
        if p: hi = mid; bestv = p
        else: lo = mid
    used, groups = bestv
    # spare ranks: the slowest group gains ranks while it helps
    spare = W - used
    while spare > 0:
        groups.sort(key=lambda g: -g[1]); g = groups[0]
        nxt = [r for r in allowed if r > g[0] and r - g[0] <= spare]
        if not nxt: break
        r = min(nxt); load = sum(t[j][r] for j in g[2]) + (len(g[2]) - 1) * fold[r]
        if load >= g[1]: break
        spare -= r - g[0]; g[0] = r; g[1] = load
    T, w = tree_time(groups, fold, fork)
    return T, groups, hi
if __name__ == "__main__":
    for fn in sys.argv[1:]:
      W, fork, fold, t, est = load(fn)
      # the envelope: a group of r ranks no slower than one of fewer (it may leave ranks idle)
      te = [[None] + [min(row[1:r + 1]) for r in range(1, W + 1)] for row in t]
      lb = sum(row[1] for row in t) / W
      p2 = [r for r in range(1, W + 1) if r & (r - 1) == 0]
      a2 = list(range(1, W + 1))
      Tp, gp, _ = best(te, fold, fork, W, p2)
      Ta, ga, _ = best(te, fold, fork, W, a2)
      fmt = lambda gs: ' '.join(f"{g[0]}:{''.join(chr(97 + j) for j in sorted(g[2]))}" for g in sorted(gs, key=lambda g: -g[0]))
      print(f"{fn.split('/')[-1]:16s} n {len(t):2d} planner {est:8.3f} | work/W {lb:8.3f} | pow2 groups {Tp:8.3f} ({Tp/est:.3f}) | any groups {Ta:8.3f} ({Ta/est:.3f})")
      print(f"      pow2: {fmt(gp)}\n      any:  {fmt(ga)}")
