#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""halfbit.tsv and halfbit.html from time.jsonl, time_again.jsonl and profile.jsonl (halfbit.cpp).

The parts of libsbn's time per n (profile build, ns per n): trial division; the primality tests (the first test of the
cofactor and the tests of the parts); perfect powers; rho; ECM's replayed time split by its stamped phases (setup and
curves; stage 1; stage 2 with its babies and giants; the gcd checks after both stages); the rest of the total.
"""
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
ECM_KINDS = ('ecm_d1_lazy', 'ecm_d1_strict', 'ecm_d2_lazy', 'ecm_d2_strict')
# the plans of nt/factor_word.cpp (defaults_plans), for the B1 a semiprime's rounds take
CLASS_BITS = (32, 36, 44, 52, 56, 64, 72, 76, 80, 88, 96, 100, 104)
CLASS_B1 = (25, 35, 33, 60, 90, 128, 250, 347, 495, 820, 1000, 2000, 2200)


def b1_of(bits, rounds=1):
    """the B1 of rounds 0 .. rounds - 1 for a part of this many bits (ecm_class and the ramps)"""
    out = []
    for r in range(rounds):
        step = 12 if bits >= 76 else 64 if bits <= 52 else 0
        rb = min(40 + step * r, bits) if step else bits
        c = 0
        while c + 1 < len(CLASS_BITS) and rb > CLASS_BITS[c]:
            c += 1
        out.append(CLASS_B1[c])
    return out


def load(name):
    p = D / name
    return {(d['s'], d['input']): d for d in map(json.loads, p.open())} if p.exists() else {}


def parts(p):
    ecm = {'curves': 0.0, 'stage1': 0.0, 'stage2': 0.0, 'checks': 0.0}
    rounds = calls = found1 = found2 = 0
    for k in ECM_KINDS:
        t, c = p[k], p['ecm'].get(k)
        if not c:
            continue
        cy, n = c['cycles'], c['count']
        tot = sum(cy.values()) or 1
        g = {'curves': cy['setup'] + cy['curves'], 'stage1': cy['stage1'], 'stage2': cy['prep2'] + cy['stage2'],
             'checks': cy['found1'] + cy['check1'] + cy['found2'] + cy['check2']}
        for a, v in g.items():
            ecm[a] += t * v / tot
        rounds += n['curves'];  calls += n['begin'];  found1 += n['found1'];  found2 += n['found2']
    tests = sum(p[x] for x in ('test1_composite', 'test1_prime', 'test2_composite', 'test2_prime'))
    known = p['td'] + tests + p['pp'] + p['rho'] + sum(ecm.values())
    ecm_ns = sum(p[k] for k in ECM_KINDS)
    return {'td': p['td'], 'tests': tests, 'pp': p['pp'], 'rho': p['rho'], **{'ecm_' + a: v for a, v in ecm.items()},
            'other': p['total'] - known}, {
        'calls': calls / p['n'], 'rounds_per_call': rounds / calls if calls else 0,
        'ns_per_round': ecm_ns * p['n'] / rounds if rounds else 0,
        'stage1_share': found1 / (found1 + found2) if found1 + found2 else 0}


# the six shares the page stacks (the theme's six chart colours); the tooltips give perfect powers and the gcd checks
PART_NAMES = [('td', '试除'), ('tests', '素性测试'), ('ecm_stage1', 'ECM 第 1 阶段'), ('ecm_stage2', 'ECM 第 2 阶段'),
              ('ecm_fixed', 'ECM 曲线与 gcd 检查'), ('rest', '其他（完全幂、ρ、因子表）')]


def main():
    T, P = load('time.jsonl'), load('profile.jsonl')
    for k, d in load('time_again.jsonl').items():   # points timed again (a disturbed first run): the faster of the two
        for a in ('v4', 'epr', 'flint'):
            if a in d:
                T[k][a] = min(T[k][a], d[a])
    keys = sorted(T, key=lambda k: (k[1], k[0]))
    rows, data = [], {'random': [], 'semiprime': []}
    for k in keys:
        t, p = T[k], P.get(k)
        row = {'s': k[0], 'input': k[1], 'n': t['n'], 'v4': t['v4'], 'epr': t['epr'], 'flint': t.get('flint')}
        row['v4_epr'] = t['v4'] / t['epr']
        row['v4_flint'] = t['v4'] / t['flint'] if t.get('flint') else None
        if p:
            pt, ecm = parts(p)
            row['profile_total'] = p['total']
            row.update(pt)
            row['ecm_fixed'] = pt['ecm_curves'] + pt['ecm_checks']
            row['rest'] = pt['pp'] + pt['rho'] + pt['other']
            row.update(ecm)
            row['count'] = p['count']
            bits = int(k[0]) + 1   # n in [2^s, 2^(s + 1/2)): bit length floor(s) + 1
            row['b1'] = b1_of(bits, 2) if k[1] == 'semiprime' else None
        rows.append(row)
        data[k[1]].append(row)
    cols = ['s', 'input', 'n', 'v4', 'epr', 'flint', 'v4_epr', 'v4_flint', 'profile_total', 'td', 'tests', 'pp', 'rho',
            'ecm_curves', 'ecm_stage1', 'ecm_stage2', 'ecm_checks', 'other'] + \
           ['calls', 'rounds_per_call', 'ns_per_round', 'stage1_share']
    with (D / 'halfbit.tsv').open('w') as f:
        f.write('\t'.join(cols) + '\n')
        for r in rows:
            f.write('\t'.join('' if r.get(c) is None else ('%.4g' % r[c] if isinstance(r[c], float) else str(r[c]))
                              for c in cols) + '\n')
    html = (D / 'template.html').read_text()
    # the page's data by columns, 3 significant digits (s exact)
    full = ('s', 'v4', 'epr', 'flint', 'profile_total', 'td', 'tests', 'pp', 'rho', 'ecm_stage1', 'ecm_stage2',
            'ecm_curves', 'ecm_checks', 'other', 'ecm_fixed', 'rest', 'rounds_per_call', 'ns_per_round', 'stage1_share',
            'b1', 'n')
    def g(a, v):
        if a == 's' or not isinstance(v, float):
            return v
        v = float('%.3g' % v)
        return int(v) if v == int(v) else v

    def page(keep):
        cols = {k: {a: [g(a, r.get(a)) for r in rs] for a in keep} for k, rs in data.items()}
        return html.replace('/*DATA*/null', json.dumps({'rows': cols, 'parts': PART_NAMES}, separators=(',', ':'),
                                                       ensure_ascii=False))
    (D / 'halfbit.html').write_text(page(full).replace('/*INLINE*/', ''))
    print('wrote halfbit.tsv, halfbit.html: %d points' % len(rows))
    if len(sys.argv) > 2 and sys.argv[1] == '--inline':   # inline.html: a host's theme variables, no page frame
        # the two charts that say where (ratios) and why (shares), compact: ratios to 3 digits, shares in 1/1000
        def r3(v):
            return None if v is None else float('%.3g' % v)
        comp = {'s': [r['s'] for r in data['random']], 'parts': [n for _, n in PART_NAMES]}
        for k, rs in data.items():
            sh = []
            for a, _ in PART_NAMES:
                sh.append([])
            tot = []
            for r in rs:
                v = [max(0.0, r.get(a) or 0.0) for a, _ in PART_NAMES]
                t = sum(v) or 1
                for j, x in enumerate(v):
                    sh[j].append(round(1000 * x / t))
                tot.append(r3(r['profile_total']))
            comp[k] = {'e': [r3(r['v4_epr']) for r in rs], 'f': [r3(r['v4_flint']) for r in rs], 'p': sh, 't': tot}
        Path(sys.argv[2]).write_text((D / 'inline.html').read_text().replace(
            '/*DATA*/null', json.dumps(comp, separators=(',', ':'), ensure_ascii=False)))


if __name__ == '__main__':
    main()
