#!/usr/bin/env python3
"""Specs of the fold-back ring candidates on a team (2026-10-24, D): per width W (2, 4, 8, 16) the NTT48 Flat ring of
np5..10 primes just below the total on W ranks with the mullo of the excess and the fold on the team too
(v4.ntt48.fold.np<k>.w<W>: the full product, as plan::mul runs it), mul, 16384..1048576 limbs.
mkring.py VER CODE COMMIT"""
import json
import sys

ver, code, commit = sys.argv[1:4]
here = '/home/dev/bigint/libsbn_v4-port/bench/runs/2026-10-24_w8band'
w16 = [[16384, 7e-5], [32768, 1.6e-4], [131072, 5.3e-4], [524288, 1.5e-3], [1048576, 3.1e-3]]
for w in (2, 4, 8, 16):
    f = {2: 7.5, 4: 3.8, 8: 1.9, 16: 1.0}[w]
    impls = {f'v4.ntt48.fold.np{np}.w{w}': {
        'lib': 'libsbn/diag', 'ver': f'{ver}.np{np}.ring', 'code': code, 'arena': False, 'min': 16384, 'max': 1048576,
        'desc': f'diagnostic team-rule candidate: NTT48 fold-back on the process team: the Flat ring of {np} primes just '
                f'below the total on W ranks, the mullo of the excess and the fold on the team; fresh call (plan '
                f'mul_ntt48_fold, branch ntt48-port {commit})',
        'model': [[x, t * f * 1.2] for x, t in w16]} for np in range(5, 11)}
    spec = {'name': f'mul-v4-w8band-{ver}-ring-w{w}', 'operations': ['mul'],
            'driver': '/home/dev/bigint/libsbn_v4-port/build/native/bench/perf_mul_v4', 'impls': impls,
            'modes': [{'mode': f'fresh-w{w}', 'protocol': 'fresh_operation', 'workers': w, 'cpuset': f'w{w}',
                       'impls': list(impls)}],
            'driver_cpus_env': True, 'grid': {'min': 16384, 'max': 1048576, 'octave_steps': 16}, 'repeats': 3,
            'harness': 'perfrun-v2', 'seed': 20261017, 'budget_s': 3600, 'method_key': f'mul-v4-w8band-ring-w{w}-{ver}',
            'method_budget_s': 3600, 'tags': ['ntt48-mt', 'rule-candidates', 'w8band'], 'oracle': 'residue',
            'point_procs': 3}
    with open(f'{here}/ring-w{w}.json', 'w') as fp:
        json.dump(spec, fp, indent=1)
    print(f'{here}/ring-w{w}.json')
