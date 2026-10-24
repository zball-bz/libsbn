#!/usr/bin/env python3
"""Flat team-rule candidates after the emit gather/store change (2026-10-24, consolidation): per team width W (2, 4, 8,
16) Flat np5..10 on W ranks, mul, 16384..2097152 limbs (the team rule's Flat entries; Bailey and the serial tier are
unchanged code). mkspec.py VER CODE COMMIT"""
import json
import sys

ver, code, commit = sys.argv[1:4]
here = '/home/dev/bigint/libsbn_v4-port/bench/runs/2026-10-24_rule2'
w16 = [[16384, 7e-5], [32768, 1.6e-4], [131072, 5.3e-4], [524288, 1.5e-3], [2097152, 6.2e-3]]
for w in (2, 4, 8, 16):
    f = {2: 7.5, 4: 3.8, 8: 1.9, 16: 1.0}[w]
    impls = {f'v4.ntt48.np{np}.flat.w{w}': {
        'lib': 'libsbn/diag', 'ver': f'{ver}.np{np}.flat', 'code': code, 'arena': False, 'min': 16384, 'max': 2097152,
        'desc': f'diagnostic team-rule candidate: NTT48 Flat forced to {np} primes on the process team (whole primes '
                f'per rank, then the emit chunks); fresh call = query + team_wake + prepare + execute (branch '
                f'ntt48-port {commit})',
        'model': [[x, t * f] for x, t in w16]} for np in range(5, 11)}
    spec = {'name': f'mul-v4-rule2-{ver}-flat-w{w}', 'operations': ['mul'],
            'driver': '/home/dev/bigint/libsbn_v4-port/build/native/bench/perf_mul_v4', 'impls': impls,
            'modes': [{'mode': f'fresh-w{w}', 'protocol': 'fresh_operation', 'workers': w, 'cpuset': f'w{w}',
                       'impls': list(impls)}],
            'driver_cpus_env': True, 'grid': {'min': 16384, 'max': 2097152, 'octave_steps': 16}, 'repeats': 3,
            'harness': 'perfrun-v2', 'seed': 20261017, 'budget_s': 3600, 'method_key': f'mul-v4-rule2-flat-w{w}-{ver}',
            'method_budget_s': 3600, 'tags': ['ntt48-mt', 'rule-candidates'], 'oracle': 'residue', 'point_procs': 3}
    with open(f'{here}/flat-w{w}.json', 'w') as fp:
        json.dump(spec, fp, indent=1)
    print(f'{here}/flat-w{w}.json')
