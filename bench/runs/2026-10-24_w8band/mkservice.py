#!/usr/bin/env python3
"""Spec of the service on a team (2026-10-24): plan::mul with the process team in its exec (v4.service.plan_team.wN),
mul and sqr, W2..W32, 1/16 octave over the NTT48 team range. mkservice.py VER CODE COMMIT MIN MAX [widths...]"""
import json
import sys

ver, code, commit, lo, hi = sys.argv[1:6]
widths = [int(w) for w in sys.argv[6:]] or [2, 4, 8, 16, 32]
here = '/home/dev/bigint/libsbn_v4-port/bench/runs/2026-10-24_w8band'
w16 = [[1024, 2e-5], [32768, 1.6e-4], [131072, 5.3e-4], [524288, 1.5e-3], [2097152, 6.2e-3], [8388608, 2.6e-2]]
desc = (f'libsbn v4 (branch ntt48-port {commit}): v4-1024k + Flat team towers built on the ranks, emit chunks by '
        f'imbalance, re-measured team rule, PQ16->NTT48 handover per thread class (A/B). NTT48 on a team: Bailey (row strips, tile two primes '
        f'behind, fused row ranges, balanced geometry, rows store policy by width) and Flat by whole primes per rank; '
        f'team rule per thread class over both and the serial tier. plan::mul with the team in its exec '
        f'(v4.service.plan_team.wN); one persistent team per process')
for w in widths:
    f = {2: 7.5, 4: 3.8, 8: 1.9, 16: 1.0, 32: 1.0}[w]
    name = f'v4.service.plan_team.w{w}'
    spec = {'name': f'mul-v4-service-{ver}-w{w}', 'operations': ['mul', 'sqr'],
            'driver': '/home/dev/bigint/libsbn_v4-port/build/native/bench/perf_mul_v4',
            'impls': {name: {'lib': 'libsbn', 'ver': ver, 'code': code, 'desc': desc, 'arena': False,
                             'min': int(lo), 'max': int(hi), 'model': [[x, t * f] for x, t in w16]}},
            'modes': [{'mode': f'fresh-w{w}', 'protocol': 'fresh_operation', 'workers': w, 'cpuset': f'w{w}',
                       'impls': [name]}],
            'driver_cpus_env': True, 'grid': {'min': int(lo), 'max': int(hi), 'octave_steps': 16},
            'repeats': 3, 'harness': 'perfrun-v2', 'seed': 20261017, 'budget_s': 1800,
            'method_key': f'mul-v4-service-mt-w{w}-{ver}', 'method_budget_s': 1800, 'tags': ['ntt48-mt'],
            'oracle': 'residue', 'point_procs': 3, 'layouts': 8}
    with open(f'{here}/service-w{w}.json', 'w') as fp:
        json.dump(spec, fp, indent=1)
    print(f'{here}/service-w{w}.json')
