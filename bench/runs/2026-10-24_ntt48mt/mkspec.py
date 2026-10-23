#!/usr/bin/env python3
"""Specs of the team-width rule candidates (2026-10-24): forced Bailey np5..10 on W ranks (balanced geometry,
lagged tile; branch ntt48-port), fresh call = query + prepare + execute with the process team, 1/16 octave from
32768 to 8388608 limbs per operand. mkspec.py VER CODE COMMIT [widths...]"""
import json
import sys

ver, code, commit = sys.argv[1:4]
widths = [int(w) for w in sys.argv[4:]] or [2, 4, 8, 16, 32]
here = '/home/dev/bigint/libsbn_v4-port/bench/runs/2026-10-24_ntt48mt'
w16 = [[32768, 1.6e-4], [131072, 5.3e-4], [524288, 1.5e-3], [2097152, 6.2e-3], [8388608, 2.6e-2]]
for w in widths:
    f = {2: 7.5, 4: 3.8, 8: 1.9, 16: 1.0, 32: 1.0}[w]
    impls = {}
    for np in range(5, 11):
        name = f'v4.ntt48.np{np}.bailey.w{w}'
        impls[name] = {
            'lib': 'libsbn/diag', 'ver': f'{ver}.np{np}.bailey', 'code': code, 'arena': False,
            'min': 32768, 'max': 8388608,
            'desc': f'diagnostic team-rule candidate: NTT48 Bailey forced to {np} primes on the process team '
                    f'(balanced split log C = floor(log M / 2), tile two primes behind, fused row ranges); fresh call '
                    f'= query + team_wake + prepare + execute (branch ntt48-port {commit})',
            'model': [[x, t * f] for x, t in w16]}
    modes = [{'mode': f'fresh-w{w}', 'protocol': 'fresh_operation', 'workers': w, 'cpuset': f'w{w}',
              'impls': list(impls)}]
    if w == 2:   # the serial L tier (the W1 rule: Flat below 2^23 total) on the set's first CPU, the alternative
        impls['v4.ntt48'] = {'lib': 'libsbn/diag', 'ver': f'{ver}.w1rule', 'code': code, 'arena': False,
                             'min': 32768, 'max': 8388608,
                             'desc': f'diagnostic: the serial NTT48 L tier (W1 rule) on the team set\'s first CPU '
                                     f'(branch ntt48-port {commit})',
                             'model': [[x, t * 14] for x, t in w16]}
        modes[0]['impls'].append('v4.ntt48')
    spec = {'name': f'mul-v4-ntt48-mtcand-{ver}-w{w}', 'operations': ['mul'],
            'driver': '/home/dev/bigint/libsbn_v4-port/build/native/bench/perf_mul_v4',
            'impls': impls, 'modes': modes, 'driver_cpus_env': True,
            'grid': {'min': 32768, 'max': 8388608, 'octave_steps': 16},
            'repeats': 3, 'harness': 'perfrun-v2', 'seed': 20261017,
            'budget_s': 3600, 'method_key': f'mul-v4-ntt48-mtcand-w{w}', 'method_budget_s': 3600,
            'tags': ['ntt48-mt', 'rule-candidates'], 'oracle': 'residue', 'point_procs': 3,
            'note': f'NTT48 team-width rule candidates at W{w} (forced Bailey np5..10), library {code}'}
    with open(f'{here}/mtcand-w{w}.json', 'w') as fp:
        json.dump(spec, fp, indent=1)
    print(f'{here}/mtcand-w{w}.json')
