#!/usr/bin/env python3
# Split balancing of Brent-McMillan's A and B (docs/design/gamma.md 4-5): closed-form node sizes, the precision a node
# needs, a transform-count merge cost, and the cost of tree strategies.
#   n = c 2^m. Per node [a, b) (terms t_k = (n^k / k!)^2, the merge of gamma.md 2):
#     |D| = sum log2 j - (b - a)                       (j's twos free: exponents)
#     |T| = max_k [2 log2 n (k - a + 1) + 2 sum_{j > k} log2 j] - 2m - 2 (b - a)   (the growth region: n^(2 len)'s span)
#     |C| = |D|, |E| = |T| + |D|, |U| = 2 (b - a) log2 c   (c = 1: an exponent)
#   need(a, b) = P - log2 B + max_{k in [a, b)} log2 t_k + 64   (positive terms: an error relative to the node's share)
#   merge cost = sum over transforms of w log2 w (w words of the transform's length):
#     D, C: forward D_L D_R C_L C_R, inverse D C at |D_L| + |D_R|              (B alone: forward D_L D_R, inverse D)
#     T:    forward T_L D_R (U_L), inverse T at max(|T_L| + 2|D_R|, |U_L| + |T_R|)
#     E:    one dot E_L D_R^3 + U_L (C_L D_R T_R + D_L E_R): forward E_L D_R C_L T_R D_L E_R (U_L), inverse E at the
#           largest operand sum
#   Nodes below CUT terms are the same in every strategy and left out.
import math, sys
from functools import lru_cache
LN2 = math.log(2)
CUT = 1 << 12
def lf(k):   # log2 k!
    return math.lgamma(k + 1) / LN2
class Series:
    def __init__(self, digits, n):
        self.P = digits * math.log2(10)
        self.n = n
        self.m = (n & -n).bit_length() - 1
        self.c = n >> self.m
        self.ln, self.lc = math.log2(n), math.log2(self.c)
        self.lB = 2 * n / LN2 - 0.5 * math.log2(4 * math.pi * n)
        lo, hi = n, 12 * n
        while hi - lo > 1:   # K: the first k with t_k / B < 2^-P (and K >= 4n)
            mid = (lo + hi) // 2
            if self.lt(mid) - self.lB < -self.P: hi = mid
            else: lo = mid
        self.K = max(hi, 4 * n)
    def lt(self, k):
        return 2 * (k * self.ln - lf(k))
    def sizes(self, a, b):
        L = b - a
        D = max(0.0, lf(b - 1) - lf(a - 1) - L)
        k = min(max(self.n - 1, a), b - 1)
        T = max(0.0, 2 * self.ln * (k - a + 1) + 2 * (lf(b - 1) - lf(k)) - 2 * self.m - 2 * L)
        return (2 * L * self.lc, D, T, D, T + D)   # U D T C E
    def need(self, a, b):
        k = min(max(self.n, a), b - 1)
        return max(64.0, self.P - self.lB + self.lt(k) + 64)
    def cap(self, s, a, b):
        nd = self.need(a, b)
        return tuple(min(x, nd) for x in s)
def tc(w):
    w = max(w / 64, 2.0)
    return w * math.log2(w)
def merge_cost(L, R, ab, c1, uprod=False):
    UL, DL, TL, CL, EL = L
    UR, DR, TR, CR, ER = R
    x = (4 if ab else 2) * tc(DL + DR) + (2 if ab else 1) * tc(DL + DR)
    if uprod and c1:   # the engine's common recipe today: U = U_L U_R a product every merge (the design caches c^(2 len))
        x += 3 * tc(UL + UR)
    lt = max(TL + 2 * DR, UL + TR if c1 else 0)
    x += (2 + c1) * tc(lt) + tc(lt)
    if ab:
        le = max(EL + 3 * DR, CL + DR + TR + (UL if c1 else 0), DL + ER + (UL if c1 else 0))
        x += (6 + c1) * tc(le) + tc(le)
    return x
class Model:
    def __init__(self, S, ab=True, uprod=False):
        self.S, self.ab, self.c1, self.uprod = S, ab, 1 if S.c > 1 else 0, uprod
        self.ex = lru_cache(maxsize=None)(self._ex)
        self.lim = lru_cache(maxsize=None)(self._lim)
    def merge(self, L, R):
        return merge_cost(L, R, self.ab, self.c1, self.uprod)
    def _ex(self, a, b):   # exact subtree (midpoint): cost, sizes
        s = self.S.sizes(a, b)
        if b - a <= CUT: return 0.0, s
        m = (a + b) // 2
        cl, L = self.ex(a, m); cr, R = self.ex(m, b)
        return cl + cr + self.merge(L, R), s
    def _lim(self, a, b):  # every node truncated to its need (midpoint)
        s = self.S.cap(self.S.sizes(a, b), a, b)
        if b - a <= CUT: return 0.0, s
        m = (a + b) // 2
        cl, L = self.lim(a, m); cr, R = self.lim(m, b)
        return cl + cr + self.merge(L, R), s
    def blocks(self, lo, hi, direction):
        # exact blocks covering [lo, hi): each block's exact T about the need where the chain keeps it (the far end
        # from the side it joins), at least CUT terms
        S, out = self.S, []
        if direction == 'tail':   # from hi down: the kept part is the suffix [a, K): need(a, K)
            b = hi
            while b > lo:
                l, h = lo, b - CUT
                if h <= l: out.append((lo, b)); break
                while h - l > 1:
                    mid = (l + h) // 2
                    if S.sizes(mid, b)[2] > S.need(mid, S.K): l = mid
                    else: h = mid
                out.append((h, b)); b = h
        else:                     # from lo up: the kept part is the prefix [1, b): need(1, b)
            a = lo
            while a < hi:
                l, h = a + CUT, hi
                if l >= h: out.append((a, hi)); break
                while h - l > 1:
                    mid = (l + h) // 2
                    if S.sizes(a, mid)[2] <= S.need(1, mid): l = mid
                    else: h = mid
                out.append((a, l)); a = l
        return out
    def chain(self, lo, hi, direction):
        S, total, acc, n = self.S, 0.0, None, 0
        for a, b in self.blocks(lo, hi, direction):
            c, s = self.ex(a, b)
            total += c; n += 1
            if acc is None: acc, span = s, (a, b)
            else:
                L, R = (s, acc) if direction == 'tail' else (acc, s)
                total += self.merge(L, R)
                span = (a, span[1]) if direction == 'tail' else (span[0], b)
                full = tuple(x + y for x, y in zip(L, R))
                acc = S.cap(full, *span) if direction == 'head' else S.cap(full, span[0], S.K)
        return total, acc, n
def strategies(digits, n, ab=True):
    S = Series(digits, n)
    M = Model(S, ab)
    out = {}
    out['exact tree'] = M.ex(1, S.K)[0]
    out['precision-limited tree'] = M.lim(1, S.K)[0]
    c, _, nb = M.chain(1, S.K, 'tail'); out['tail-first chain (%d blocks)' % nb] = c
    # two chains meeting at the peak: [1, n) head-first, [n, K) tail-first, one merge at P
    ch, Lh, nh = M.chain(1, S.n, 'head'); ct, Lt, nt = M.chain(S.n, S.K, 'tail')
    out['two chains at the peak (%d + %d blocks)' % (nh, nt)] = ch + ct + M.merge(Lh, Lt)
    return S, out
sys.setrecursionlimit(20000)
if __name__ == '__main__':
    # 1. the model against the exact-B probe (bench/runs/2026-11-04_gamma_probe): B alone, exact tree, by n
    for digits, ns, meas in ((10 ** 6, (524288, 393216, 327680, 294912, 287825), (1, 0.953, 0.889, 0.847, 1.161)),
                             (10 ** 7, (4194304, 3670016, 3145728, 2883584, 2878233), (1, 1.103, 0.966, 0.966, 1.371))):
        base = None
        print('B alone, exact tree, 10^%d: n, model / 2^m, measured / 2^m' % round(math.log10(digits)))
        for n, mv in zip(ns, meas):
            S = Series(digits, n)
            c = Model(S, ab=False, uprod=True).ex(1, S.K)[0]
            base = base or c
            print('  %9d  %.3f  %.3f' % (n, c / base, mv))
    # 2. the strategies, A and B together
    for digits, n in ((10 ** 7, 1 << 22), (10 ** 7, 11 << 18), (10 ** 8, 1 << 25), (10 ** 8, 15 << 21)):
        S, out = strategies(digits, n)
        e = out['exact tree']
        s = S.sizes(1, S.K)
        print('\nA and B, 10^%d digits, n = %d = %d 2^%d (%.3f of the least), K = %d (%.3f n); root exact |T| %.1f P, |E| %.1f P'
              % (round(math.log10(digits)), n, S.c, S.m, n / (S.P * LN2 / 8), S.K, S.K / n, s[2] / S.P, s[4] / S.P))
        for k, v in out.items():
            print('  %-40s %.3f' % (k, v / e))
        M = Model(S)
        # A and B against B alone (the harmonic part's price), exact tree
        print('  (A and B) / B alone, exact tree: %.2f' % (e / Model(S, ab=False).ex(1, S.K)[0]))
        # the regions' shares of the precision-limited tree: head [1, n), peak-side [n, 2n), tail [2n, K)
        tot = M.lim(1, S.K)[0]
        for name, a, b in (('head [1, n)', 1, S.n), ('[n, 2n)', S.n, 2 * S.n), ('tail [2n, K)', 2 * S.n, S.K)):
            print('  share of the precision-limited tree, %-13s %.3f (terms %.3f)' % (name, M.lim(a, b)[0] / tot, (b - a) / S.K))
        # a team of 16: parts by equal terms, by equal exact mass, by equal modelled cost (precision-limited)
        def parts_cost(cuts):
            return [M.lim(cuts[i], cuts[i + 1])[0] for i in range(16)]
        eq = [1 + (S.K - 1) * i // 16 for i in range(17)]
        def by_cum(f):
            tot = f(1, S.K); out = [1]
            for i in range(1, 16):
                lo, hi = out[-1], S.K
                while hi - lo > CUT:
                    mid = (lo + hi) // 2
                    if f(1, mid) < tot * i / 16: lo = mid
                    else: hi = mid
                out.append(hi)
            return out + [S.K]
        mass = by_cum(lambda a, b: sum(S.sizes(a, b)[1:3]))
        cost = eq
        for it in range(4):   # equalize: move each cut by the cost density of its neighbours
            pc = parts_cost(cost)
            cum = [0.0]
            for c in pc: cum.append(cum[-1] + c)
            new = [1]
            for i in range(1, 16):
                target = cum[-1] * i / 16
                j = max(k for k in range(16) if cum[k] <= target)
                frac = (target - cum[j]) / max(pc[j], 1e-9)
                new.append(int(cost[j] + frac * (cost[j + 1] - cost[j])))
            cost = new + [S.K]
        for name, cuts in (('equal terms', eq), ('equal exact mass', mass), ('equal cost', cost)):
            pc = parts_cost(cuts)
            print('  16 parts by %-17s max / mean %.3f, min / mean %.3f' % (name, max(pc) / (sum(pc) / 16), min(pc) / (sum(pc) / 16)))
