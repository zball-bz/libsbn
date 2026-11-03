#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate src/series/gen/log_relations.hpp: the small primes' relations of log(n)'s formula generator
(series/logn.cpp; docs/design/logn.md 4, 6).

A relation is x >= 2 with 2 acoth(x) = log((x + 1) / (x - 1)): the exponents of (x + 1) / (x - 1) over the primes.
tools/series/log_smooth97.txt lists every x below 2^32 with x^2 - 1 97-smooth (bench/runs/2026-11-03_logn_gen:
smooth_search.cpp, a logarithm sieve with every candidate checked by division, 14118 x). This generator checks each
listed x by division again (both x - 1 and x + 1 97-smooth) and writes:
  - for each prime p from 11 to 97, the relations whose largest prime is p (they take p out with smaller primes
    only) that bring at most 3 other primes above 7 and that fewer than 3 kept relations beat (a subset of those
    primes at no greater cost: Pareto to depth 3, so a secondary formula without the primary's has alternatives),
    cheapest first: x and the bit mask of the primes above 7 besides p (bit i: the
    i-th prime from 11); and each prime's estimated cost to take out, ec(p): the cheapest of its relations' cost plus
    the ec of the primes it brings (from 11 up). The generator picks among them by cost plus the ec of the primes not
    pending yet (series/logn.cpp);
  - the 7-smooth x (relations among 2, 3, 5, 7), and the base sets: sets of 1 to 4 linearly independent relations
    among them and log 2 by Zuniga's series (2024-ii, written x = 0: the vector e_2), the 64 cheapest of each size
    below 4 and the 512 cheapest of 4 (bases of all four primes: one of them always serves), and for each of the 64
    cheapest sets the cheapest basis disjoint from it (a secondary formula's), merged cheapest first.
The cost model (bench/runs/2026-11-03_logn_gen, cost_*.jsonl, one rank, 10^6 and 10^7 digits): a component 2 acoth(x)
with its division costs 1 + 18 / log2(x) units (within 5 % from x = 3 to 2^32 at both sizes; the unit about 7.5 ms at
10^6 digits, 0.117 s at 10^7), log 2 by Zuniga's series 5.6 units.
--check: fail if the header is stale (or the list holds an x that is not 97-smooth).
"""
import argparse
import itertools
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIST = ROOT / 'tools/series/log_smooth97.txt'
OUT = ROOT / 'src/series/gen/log_relations.hpp'
B = 97
PRIMES = [p for p in range(2, B + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
MASK_MAX = 3   # primes above 7 a kept relation may bring besides its own
PARETO_DEPTH = 3   # a relation is kept unless 3 kept ones beat it (alternatives for the secondary formula)
BASE_SETS = (64, 64, 64, 512)   # the cheapest sets of 1, 2, 3, 4 relations kept
DISJOINT_FOR = 64
K = 18.0
ZUNIGA_COST = 5.6


def cost(x):
    return ZUNIGA_COST if x == 0 else 1 + K / math.log2(x)


def factor(m):
    f = {}
    for p in PRIMES:
        while m % p == 0:
            m //= p
            f[p] = f.get(p, 0) + 1
    return f, m


def vector(x):
    """the exponents of (x + 1) / (x - 1), or of 2 for x = 0"""
    if x == 0:
        return {2: 1}
    a, ra = factor(x + 1)
    b, rb = factor(x - 1)
    if ra != 1 or rb != 1:
        raise SystemExit(f'{LIST.relative_to(ROOT)}: x = {x}: x^2 - 1 is not {B}-smooth')
    v = dict(a)
    for p, e in b.items():
        v[p] = v.get(p, 0) - e
    return {p: e for p, e in v.items() if e}


def rank(vectors, primes):
    rows = [[Fraction(v.get(p, 0)) for p in primes] for v in vectors]
    r = 0
    cols = len(primes)
    for c in range(cols):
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


def generate():
    xs = [int(l) for l in LIST.read_text().split()]
    if xs != sorted(set(xs)) or not xs or xs[0] < 2 or xs[-1] >= 1 << 32:
        raise SystemExit(f'{LIST.relative_to(ROOT)}: expected distinct ascending x in [2, 2^32)')
    vec = {x: vector(x) for x in xs}
    vec[0] = vector(0)
    big = [p for p in PRIMES if p > 7]
    bit = {p: i for i, p in enumerate(big)}
    groups = {p: [] for p in big}
    for x in xs:
        mp = max(vec[x])
        if mp > 7:
            others = frozenset(q for q in vec[x] if q > 7 and q != mp)
            groups[mp].append((cost(x), -x, others))
    ec = {}
    rel = {}
    for p in big:
        es = sorted(e for e in groups[p] if len(e[2]) <= MASK_MAX)
        keep = []
        for c, nx, m in es:
            if sum(c2 <= c and m2 <= m for c2, _, m2 in keep) < PARETO_DEPTH:
                keep.append((c, nx, m))
        rel[p] = keep
        ec[p] = min(c + sum(ec[q] for q in m) for c, _, m in groups[p])
    small = [x for x in xs if max(vec[x]) <= 7]
    cand = [0] + small
    by_size = []
    for k in range(1, 5):
        sk = [(sum(cost(x) for x in s), s) for s in itertools.combinations(cand, k)
              if rank([vec[x] for x in s], [2, 3, 5, 7]) == k]
        sk.sort(key=lambda t: (t[0], t[1]))
        by_size.append(sk)
    sets = set()
    for k in range(4):
        sets.update(by_size[k][:BASE_SETS[k]])
    head = sorted(sets, key=lambda t: (t[0], len(t[1]), t[1]))[:DISJOINT_FOR]
    for _, s0 in head:
        alt = next((t for t in by_size[3] if not set(t[1]) & set(s0)), None)
        if alt is None:
            raise SystemExit(f'no basis disjoint from {s0}')
        sets.add(alt)
    sets = sorted(sets, key=lambda t: (t[0], len(t[1]), t[1]))
    nrel = sum(len(rel[p]) for p in big)
    out = [
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '// Generated by tools/series/gen_log_relations.py (do not edit): the small primes\' relations of log(n)\'s',
        '// formula generator (series/logn.cpp). A relation x: 2 acoth(x) = log((x + 1) / (x - 1)) (x = 0: log 2 by',
        f'// Zuniga\'s series). From tools/series/log_smooth97.txt ({len(xs)} x below 2^32 with x^2 - 1 97-smooth), each',
        '// checked by division. Cost model: 1 + 18 / log2(x) units a component, Zuniga\'s log 2 5.6 units.',
        '#pragma once',
        '#include <cstdint>',
        '',
        'namespace sbn4::series::gen {',
        '',
        f'inline constexpr unsigned log_big_count = {len(big)};',
        '// the primes 11 .. 97 (bit i of a mask: the i-th of them) and the estimated cost to take each out',
        'inline constexpr uint32_t log_big_prime[] = {' + ', '.join(str(p) for p in big) + '};',
        'inline constexpr double log_big_ec[] = {' + ', '.join('%.4f' % ec[p] for p in big) + '};',
        '// the relations taking prime i out: log_rel[log_rel_first[i] .. log_rel_first[i + 1]), cheapest first: x and the',
        '// mask of the other primes above 7 they bring (at most 3; Pareto to depth 3: fewer than 3 kept ones beat it)',
        'struct log_relation {',
        '    uint32_t x;',
        '    uint32_t mask;',
        '    float cost;   // the cost model\'s',
        '};',
    ]
    first = [0]
    for p in big:
        first.append(first[-1] + len(rel[p]))
    out.append('inline constexpr uint32_t log_rel_first[] = {' + ', '.join(str(f) for f in first) + '};')
    out.append(f'inline constexpr log_relation log_rel[{nrel}] = {{')
    for p in big:
        row = ['{%d, 0x%x, %.6ff}' % (-nx, sum(1 << bit[q] for q in m), c) for c, nx, m in rel[p]]
        for i in range(0, len(row), 4):
            out.append('    ' + ', '.join(row[i:i + 4]) + ',' + ('   // ' + str(p) if i == 0 else ''))
    out += ['};', '',
            f'inline constexpr unsigned log_small_count = {len(small)};',
            '// the x with x^2 - 1 7-smooth (relations among 2, 3, 5, 7), ascending',
            'inline constexpr uint32_t log_small_x[] = {' + ', '.join(str(x) for x in small) + '};',
            '',
            f'inline constexpr unsigned log_base_count = {len(sets)};',
            '// sets of at most 4 independent relations among 2, 3, 5, 7 (x, 0: Zuniga\'s log 2; 1: unused slot), the',
            '// cheapest first, and their cost (units)',
            'struct log_base_set {',
            '    uint32_t n;',
            '    uint32_t x[4];',
            '    double cost;',
            '};',
            'inline constexpr log_base_set log_base_sets[] = {']
    for c, s0 in sets:
        row = list(s0) + [1] * (4 - len(s0))
        out.append('    {%d, {%s}, %.4f},' % (len(s0), ', '.join(str(x) for x in row), c))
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
