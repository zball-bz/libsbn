#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate src/series/gen/log_relations.hpp: the small primes' relations of log(n)'s formula generator
(series/logn.cpp; docs/design/logn.md 4, 6, 11).

A relation is a pair u > v >= 1, coprime: log(u / v), the exponents of u / v over the primes. Its series is Zuniga's
log(u / v) (2025; series/catalog.hpp zuniga_log) or, where u - v is 1 or 2, 2 acoth(x) with x = (u + v) / (u - v),
whichever the cost model prices lower. The cost model (bench/runs/2026-11-04_logn2, zgrid_1e6/1e7.jsonl: 113 points,
one rank) is a component's time over c1 D, D the bits:
    kappa + (q + rho r) / b
with b the bits a term (log2 |Q / R| in the limit), q the odd bits of Q's constant plus its factors' at k = N / 2, r
the same of R (N = D / b terms), kappa 1.095 and rho 1.906 (the fit at 10^7 digits, within 4.2 %; at 10^6 within
12 %): P's bits do not count, powers of two are free (the values keep them as exponents).
Written:
  - the base pairs: 11-smooth pairs (relations among 2, 3, 5, 7, 11) of at most 8 units (14 for u below 2^12),
    cheapest first, with their exponents, and the base sets: sets of 1 to 5 linearly independent base pairs, the
    cheapest of each size among the BASE_CANDIDATES cheapest pairs (BASE_SETS); for every support S of the five
    primes the SUPPORT_SETS cheapest complete bases of span(S) among the pairs inside S (log 2 alone: 2 / 1), each of
    the first SUPPORT_DISJOINT with a disjoint one; and for each of the DISJOINT_FOR cheapest sets a complete basis
    disjoint from it (a secondary formula's), merged cheapest first;
  - for each prime p from 13 to 97, the relations whose largest prime is p (they take p out with smaller primes
    only) that bring at most 3 other primes above 11 and that fewer than 3 kept relations beat (a subset of those
    primes at no greater cost: Pareto to depth 3), cheapest first, with the mask of the other primes (bit i: the i-th
    prime from 13); from tools/series/log_smooth97.txt (every x below 2^32 with x^2 - 1 97-smooth: u / v = (x + 1) /
    (x - 1) reduced, each x checked by division) and near-smooth pairs p^e m against the nearest T-smooth s for
    every T (e 1, 2; m T-smooth with 2, below 2^20; the cheapest of each small support), Pareto in cost, the primes
    above 11 and the support on 2 .. 11; and each prime's estimated cost to take out, ec(p), from 13 up;
  - for the nested T = {}, {3}, {3, 5}, {3, 5, 7}, {3, 5, 7, 11}, the odd T-smooth numbers below 2^40 by the
    fractional part of their log2 (series/logn.cpp: a prime above 97 near s = 2^j o for q m, m T-smooth with 2 below
    2^10), as exponent words.
--check: fail if the header is stale (or the list holds an x that is not 97-smooth).
"""
import argparse
import bisect
import heapq
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIST = ROOT / 'tools/series/log_smooth97.txt'
OUT = ROOT / 'src/series/gen/log_relations.hpp'
B = 97
PRIMES = [p for p in range(2, B + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
BASE = [2, 3, 5, 7, 11]
BIG = [p for p in PRIMES if p > 11]
MASK_MAX = 3
PER_PRIME = 48
PARETO_DEPTH = 3
BASE_SETS = (32, 64, 64, 128, 1024)   # the cheapest sets of 1 .. 5 pairs kept
BASE_CANDIDATES = 40                  # the cheapest base pairs the sets draw from
DISJOINT_FOR = 64
SUPPORT_CANDIDATES = 24   # a support's cheapest pairs its bases draw from
SUPPORT_SETS = 16         # and the bases kept
SUPPORT_DISJOINT = 4
NEAR_PER_PRIME = 8
ODD_BITS = 40

# the cost model (series/logn.cpp log_series_cost: the same arithmetic)
KAPPA, RHO, NOMINAL_BITS = 1.095, 1.906, 33219280.95


def v2(m):
    return (m & -m).bit_length() - 1


def zuniga_cost(u, v, bits=NOMINAL_BITS):
    """(the C++ arithmetic: logs of the words, the twos counted)"""
    d, t = u - v, u + v
    lu, lv, lt, ld = math.log2(float(u)), math.log2(float(v)), math.log2(float(t)), math.log2(float(d))
    lc = math.log2(6.0) + 2 * (lu + lv + lt)
    b = lc + math.log2(18.0) - 6 * ld
    k = bits / b / 2
    q = lc - (1 + 2 * (v2(u) + v2(v) + v2(t))) + math.log2((6 * k - 1) * (6 * k - 5))
    r = 6 * (ld - v2(d)) + math.log2(k * (2 * k - 1))
    return KAPPA + (q + RHO * r) / b


def acoth_cost(x, bits=NOMINAL_BITS):
    lx = math.log2(float(x))
    b = 2 * lx
    k = bits / b / 2
    q = 2 * (lx - v2(x)) + math.log2(2 * k + 1)
    r = math.log2(2 * k + 1)
    return KAPPA + (q + RHO * r) / b


def pair_cost(u, v):
    """(cost, kind): kind 0 Zuniga, 1 acoth"""
    z = zuniga_cost(u, v)
    d = u - v
    if d <= 2 and (u + v) % d == 0:
        a = acoth_cost((u + v) // d)
        if a < z:
            return a, 1
    return z, 0


def factor(m):
    f = {}
    for p in PRIMES:
        while m % p == 0:
            m //= p
            f[p] = f.get(p, 0) + 1
    return f, m


def vector(u, v):
    a, ra = factor(u)
    b, rb = factor(v)
    if ra != 1 or rb != 1:
        return None
    w = dict(a)
    for p, e in b.items():
        w[p] = w.get(p, 0) - e
    return {p: e for p, e in w.items() if e}


def smooth(lim, primes):
    s = [1]
    for p in primes:
        n = []
        for x in s:
            y = x
            while y < lim:
                n.append(y)
                y *= p
        s = n
    return sorted(s)


def rank(vectors):
    rows = [[Fraction(v.get(p, 0)) for p in BASE] for v in vectors]
    r = 0
    for c in range(len(BASE)):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c] / rows[r][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        r += 1
    return r


def subsets_by_cost(costs, k, want, ok):
    """the `want` cheapest k-subsets of range(len(costs)) (costs ascending) with ok(subset), cheapest first"""
    n = len(costs)
    if k > n:
        return []
    start = tuple(range(k))
    heap = [(sum(costs[i] for i in start), start)]
    seen = {start}
    out = []
    while heap and len(out) < want:
        c, s = heapq.heappop(heap)
        if ok(s):
            out.append((c, s))
        for j in range(k):
            nxt = s[j] + 1
            if nxt >= n or (j + 1 < k and nxt == s[j + 1]):
                continue
            t = s[:j] + (nxt,) + s[j + 1:]
            if t not in seen:
                seen.add(t)
                heapq.heappush(heap, (c - costs[s[j]] + costs[nxt], t))
    return out


def base_pairs():
    sm = smooth(1 << 44, BASE)
    pairs = []
    for i, u in enumerate(sm):
        if u < 2:
            continue
        # (the cost bound leaves u - v below about u^0.67 past 2^12: the window u^0.75)
        small = u < 1 << 12
        lo = bisect.bisect_left(sm, (u + 1) // 2 if small else u - int(u ** 0.75))
        for j in range(lo, i):
            v = sm[j]
            if math.gcd(u, v) != 1:
                continue
            c, kind = pair_cost(u, v)
            if c <= (14 if small else 8):
                pairs.append((c, u, v, kind))
    pairs.sort()
    return pairs


ODD = [3, 5, 7, 11]
NESTED = (0, 1, 3, 7, 15)   # the supports the runtime search takes (the table primes' pairs: every T)


def odd_lists():
    """for every T within 3, 5, 7, 11 (bit i: ODD[i]) the odd T-smooth numbers below 2^ODD_BITS by the fractional
    part of log2 (the search of a prime's near-smooth pairs: s = 2^j o nearest q m)"""
    out = []
    for t in range(16):
        ps = [ODD[i] for i in range(4) if t >> i & 1]
        o = smooth(1 << ODD_BITS, ps)
        o.sort(key=lambda x: (math.log2(x) % 1.0, x))
        out.append(o)
    return out


def near_pairs(p, odds):
    """p^e m against the T-smooth s nearest it (m T-smooth with 2, below 2^18: u, v below 2^32), every T: the
    cheapest of each support"""
    best = {}
    for t in range(16):
        ps = [2] + [ODD[i] for i in range(4) if t >> i & 1]
        mults = smooth(1 << 18, ps)
        o = odds[t]
        fr = [math.log2(x) % 1.0 for x in o]
        for e in (1, 2):
            for m in mults:
                T = p ** e * m
                lt = math.log2(T)
                i = bisect.bisect_left(fr, lt % 1.0)
                for j in range(i - 2, i + 2):
                    w = o[j % len(o)]
                    e2 = round(lt - math.log2(w))
                    if e2 < 0:
                        continue
                    s = w << e2
                    g = math.gcd(m, s)
                    a, b = T // g, s // g
                    u, v = max(a, b), min(a, b)
                    if u == v or u >= 1 << 32 or u > 2 * v or math.gcd(u, v) != 1:
                        continue
                    c, kind = pair_cost(u, v)
                    sup = frozenset(q for q in vector(u, v) if q <= 11)
                    if sup not in best or best[sup][0] > c:
                        best[sup] = (c, u, v, kind)
    return sorted(best.values())


def generate():
    xs = [int(l) for l in LIST.read_text().split()]
    if xs != sorted(set(xs)) or not xs or xs[0] < 2 or xs[-1] >= 1 << 32:
        raise SystemExit(f'{LIST.relative_to(ROOT)}: expected distinct ascending x in [2, 2^32)')
    # the base: sets as tuples of indices into bp (cheapest first)
    bp = base_pairs()
    bvec = [vector(u, v) for _, u, v, _ in bp]
    def sets_from(cand, k, want):
        costs = [bp[i][0] for i in cand]
        got = subsets_by_cost(costs, k, want, lambda s: rank([bvec[cand[i]] for i in s]) == k)
        return [(c, tuple(cand[i] for i in s)) for c, s in got]
    top = list(range(min(BASE_CANDIDATES, len(bp))))
    by_size = [sets_from(top, k, BASE_SETS[k - 1]) for k in range(1, 6)]
    sets = set()
    for k in range(5):
        sets.update(by_size[k])
    # for every support S of the base primes, the cheapest complete bases of span(S) among the pairs inside S (log 2
    # alone: Zuniga's 2 / 1; a residual on few primes needs no basis of all five), and one disjoint from each
    for mask in range(1, 32):
        S = {BASE[i] for i in range(5) if mask >> i & 1}
        inside = [i for i in range(len(bp)) if set(bvec[i]) <= S][:SUPPORT_CANDIDATES]
        bs = sets_from(inside, len(S), SUPPORT_SETS)
        sets.update(bs)
        for _, s0 in bs[:SUPPORT_DISJOINT]:
            alt = next((t for t in bs if not set(t[1]) & set(s0)), None)
            if alt is None:   # a wider support's basis
                alt = next((t for t in by_size[4] if not set(t[1]) & set(s0)), None)
            if alt is not None:
                sets.add(alt)
    head = sorted(sets, key=lambda t: (t[0], len(t[1]), t[1]))[:DISJOINT_FOR]
    for k in range(5):   # (and the cheapest of each size: a complete basis is no cheapest set overall)
        head += by_size[k][:DISJOINT_FOR]
    for _, s0 in head:
        alt = next((t for t in by_size[4] if not set(t[1]) & set(s0)), None)
        if alt is None:   # the cheapest basis among the other pairs
            got = sets_from([i for i in top if i not in s0], 5, 1)
            if not got:
                raise SystemExit(f'no basis disjoint from {s0}')
            alt = got[0]
        sets.add(alt)
    sets = sorted(sets, key=lambda t: (t[0], len(t[1]), t[1]))
    # for every support S, the cheapest set whose span holds span(S) (the search's estimate of a residual's basis)
    support_cost = [0.0] * 32
    for mask in range(1, 32):
        units = [{BASE[i]: 1} for i in range(5) if mask >> i & 1]
        for c, st in sets:
            vs = [bvec[i] for i in st]
            if rank(vs + units) == rank(vs):
                support_cost[mask] = c
                break
        else:
            raise SystemExit(f'no base set spans support {mask:#x}')
    used = sorted({i for _, s in sets for i in s})
    # every base pair the sets use, cheapest first (indices renumbered)
    index = {b: i for i, b in enumerate(used)}
    # the table primes' relations
    bit = {p: i for i, p in enumerate(BIG)}
    groups = {p: {} for p in BIG}
    def offer(c, u, v, kind):
        w = vector(u, v)
        if w is None:
            return
        mp = max(w)
        if mp <= 11:
            return
        others = frozenset(q for q in w if q > 11 and q != mp)
        sup = frozenset(q for q in w if q <= 11)
        key = (u, v)
        if key not in groups[mp] or groups[mp][key][0] > c:
            groups[mp][key] = (c, kind, others, sup)
    for x in xs:
        g = 2 if x % 2 else 1
        u, v = (x + 1) // g, (x - 1) // g
        if vector(u, v) is None:
            raise SystemExit(f'{LIST.relative_to(ROOT)}: x = {x}: x^2 - 1 is not {B}-smooth')
        c, kind = pair_cost(u, v)
        offer(c, u, v, kind)
    odds = odd_lists()
    for p in BIG:
        for c, u, v, kind in near_pairs(p, odds):
            offer(c, u, v, kind)
    ec, rel = {}, {}
    for p in BIG:
        # (a relation beats another with no greater cost, a subset of its primes above 11 and of its small support:
        # a residual on fewer of 2 .. 11 takes a cheaper basis)
        es = sorted((c, u, v, kind, m, sup) for (u, v), (c, kind, m, sup) in groups[p].items() if len(m) <= MASK_MAX)
        keep = []
        for e in es:
            if sum(k[0] <= e[0] and k[4] <= e[4] and k[5] <= e[5] for k in keep) < PARETO_DEPTH:
                keep.append(e)
        # at most PER_PRIME, by cost plus the ec of the primes they bring and what the support adds to the cheapest
        # basis (the table stays small)
        sup_mask = lambda sup: sum(1 << BASE.index(q) for q in sup)
        keep.sort(key=lambda k: (k[0] + sum(ec[q] for q in k[4]) + support_cost[sup_mask(k[5])] - support_cost[1],
                                 k[1], k[2]))
        keep = sorted(keep[:PER_PRIME])
        rel[p] = keep
        ec[p] = min(c + sum(ec[q] for q in m) for (u, v), (c, kind, m, sup) in groups[p].items())
    def packed(o):
        e = []
        for p in ODD:
            k = 0
            while o % p == 0:
                o //= p
                k += 1
            e.append(k)
        return e[0] | e[1] << 8 | e[2] << 16 | e[3] << 24
    odd_first = [0]
    for t in NESTED:
        odd_first.append(odd_first[-1] + len(odds[t]))
    nrel = sum(len(rel[p]) for p in BIG)
    out = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Generated by tools/series/gen_log_relations.py (do not edit): the small primes\' relations of log(n)\'s',
        '// formula generator (series/logn.cpp). A relation: a pair u > v >= 1 coprime, log(u / v), by Zuniga\'s series',
        '// (kind 0) or 2 acoth((u + v) / (u - v)) (kind 1, u - v <= 2), the cheaper by the cost model (units at 10^7',
        f'// digits; bench/runs/2026-11-04_logn2). From tools/series/log_smooth97.txt ({len(xs)} x below 2^32 with',
        '// x^2 - 1 97-smooth, each checked by division) and near-smooth pairs.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace sbn4::series::gen {',
        '',
        'struct log_pair {',
        '    uint64_t u, v;',
        '    float cost;',
        '    uint32_t kind;   // 0: Zuniga, 1: acoth',
        '};',
        f'inline constexpr unsigned log_big_count = {len(BIG)};',
        '// the primes 13 .. 97 (bit i of a mask: the i-th of them) and the estimated cost to take each out',
        'inline constexpr uint32_t log_big_prime[] = {' + ', '.join(str(p) for p in BIG) + '};',
        'inline constexpr double log_big_ec[] = {' + ', '.join('%.4f' % ec[p] for p in BIG) + '};',
        '// the relations taking prime i out: log_rel[log_rel_first[i] .. log_rel_first[i + 1]), cheapest first: u, v',
        '// (below 2^32), the cost, the mask of the other primes above 11 they bring (at most 3; Pareto to depth 3 in',
        '// cost, those primes and the support on 2 .. 11; at most %d a prime) and the kind (bit 31)' % PER_PRIME,
        'struct log_relation {',
        '    uint32_t u, v;',
        '    float cost;',
        '    uint32_t mask_kind;',
        '};',
    ]
    first = [0]
    for p in BIG:
        first.append(first[-1] + len(rel[p]))
    out.append('inline constexpr uint32_t log_rel_first[] = {' + ', '.join(str(f) for f in first) + '};')
    out.append(f'inline constexpr log_relation log_rel[{nrel}] = {{')
    for p in BIG:
        row = ['{%du, %du, %.6ff, 0x%x}' % (u, v, c, sum(1 << bit[q] for q in m) | kind << 31)
               for c, u, v, kind, m, sup in rel[p]]
        for i in range(0, len(row), 3):
            out.append('    ' + ', '.join(row[i:i + 3]) + ',' + ('   // ' + str(p) if i == 0 else ''))
    out += ['};', '',
            f'inline constexpr unsigned log_base_pair_count = {len(used)};',
            '// the base pairs (relations among 2, 3, 5, 7, 11), cheapest first, and their exponents of 2, 3, 5, 7, 11',
            'struct log_base_pair {',
            '    log_pair r;',
            '    int8_t e[5];',
            '};',
            'inline constexpr log_base_pair log_base_pairs[] = {']
    for b in used:
        c, u, v, kind = bp[b]
        w = bvec[b]
        out.append('    {{%du, %du, %.6ff, %d}, {%s}},' % (u, v, c, kind, ', '.join(str(w.get(p, 0)) for p in BASE)))
    out += ['};',
            f'inline constexpr unsigned log_base_count = {len(sets)};',
            '// sets of at most 5 independent base pairs (indices; unused slots 0), the cheapest first, and their cost',
            'struct log_base_set {',
            '    uint8_t n;',
            '    uint8_t i[5];',
            '    float cost;',
            '};',
            'inline constexpr log_base_set log_base_sets[] = {']
    for c, s in sets:
        row = [index[i] for i in s] + [0] * (5 - len(s))
        out.append('    {%d, {%s}, %.4ff},' % (len(s), ', '.join(str(i) for i in row), c))
    out += ['};',
            '// for every support (bit i: the i-th of 2, 3, 5, 7, 11) the cheapest set whose span holds all of it',
            'inline constexpr float log_support_cost[32] = {' + ', '.join('%.4ff' % c for c in support_cost) + '};',
            '',
            '// for the nested T = {}, {3}, {3, 5}, {3, 5, 7}, {3, 5, 7, 11} the odd T-smooth numbers below 2^%d by the' % ODD_BITS,
            '// fractional part of their log2, ascending: log_odd[log_odd_first[i] .. log_odd_first[i + 1]), exponents of',
            '// 3, 5, 7, 11 in bytes 0 .. 3',
            'inline constexpr uint32_t log_odd_first[] = {' + ', '.join(str(f) for f in odd_first) + '};',
            'inline constexpr uint32_t log_odd[] = {']
    words = ['0x%x' % packed(o) for t in NESTED for o in odds[t]]
    for i in range(0, len(words), 12):
        out.append('    ' + ', '.join(words[i:i + 12]) + ',')
    out += ['};', '', '}  // namespace sbn4::series::gen', '']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    text = generate()
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f'{OUT.relative_to(ROOT)} is stale: run {Path(__file__).relative_to(ROOT)}', file=sys.stderr)
            return 1
        print(f'OK: {OUT.relative_to(ROOT)}')
        return 0
    OUT.write_text(text)
    print(f'wrote {OUT.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
