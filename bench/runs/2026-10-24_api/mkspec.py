#!/usr/bin/env python3
"""Reference specs of the product API (2026-10-24): v4.mul (sbn4::mul / sbn4::sqr, one library call per timed
operation) for mul and sqr at W1 (1 .. 2^23 limbs) and W2/W4/W8/W16 (from 724 = 2^9.5, two grid points below the
team threshold an+bn = 1536, to 2^23), the 1/16-octave grid, per-point algorithm facts from facts.sh
(bench/perf/mul_facts.py on this driver). mkspec.py VER CODE COMMIT"""
import json
import os
import sys

ver, code, commit = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
driver = '/home/dev/bigint/libsbn_v4-api/build/native/bench/perf_mul_v4'
# s per mul call (bh v4-1022e W1, v4-1023ae W1 above 2^17, v4-1024t W2/W8/W16; W4 between W2 and W8)
models = {
    1: [[1, 3e-9], [16, 4.2e-8], [64, 2.4e-7], [256, 2.2e-6], [1024, 9e-6], [4096, 4e-5], [16384, 1.9e-4],
        [65536, 1.07e-3], [131072, 2.7e-3], [262144, 5.9e-3], [1048576, 2.75e-2], [4194304, 0.125], [8388608, 0.26]],
    2: [[724, 6.3e-6], [1024, 7e-6], [4096, 2.5e-5], [16384, 1.16e-4], [65536, 6.6e-4], [131072, 1.37e-3],
        [262144, 3.0e-3], [1048576, 1.55e-2], [2097152, 3.2e-2], [8388608, 0.14]],
    4: [[724, 6.3e-6], [1024, 7e-6], [4096, 1.8e-5], [16384, 7e-5], [65536, 3.6e-4], [131072, 7.5e-4],
        [262144, 1.7e-3], [1048576, 9e-3], [2097152, 1.9e-2], [8388608, 0.085]],
    8: [[724, 6.3e-6], [1024, 6.8e-6], [4096, 1.34e-5], [16384, 4.5e-5], [65536, 1.9e-4], [131072, 3.6e-4],
        [262144, 1.0e-3], [1048576, 5.4e-3], [2097152, 1.14e-2], [8388608, 0.05]],
    16: [[724, 6.3e-6], [1024, 6.8e-6], [4096, 1.34e-5], [16384, 4.5e-5], [65536, 1.9e-4], [131072, 3.6e-4],
         [262144, 7.2e-4], [1048576, 3.3e-3], [2097152, 6.4e-3], [8388608, 2.8e-2]],
}
desc = (f'libsbn v4 reference (branch mul-api {commit}): the final product API sbn4::mul / sbn4::sqr (api/mul.hpp: S '
        f'tier inline or tail call, fresh first-step path without a plan value, exact NTT48 quotes); routes tuning '
        f'2026-10-22y (PQ16 widths 2/4/8), NTT48 rule + team rule 2026-10-24i, PQ16->NTT48 handover; one '
        f'persistent team per process; algorithm per point in facts')
assert len(desc) <= 500, len(desc)
with open(os.path.join(here, 'facts.sh'), 'w') as f:
    f.write('#!/bin/sh\n# perfrun facts_tool: the plan facts of v4.mul from this campaign\'s driver\n'
            f'exec python3 -B /home/dev/bigint/libsbn_v4-api/bench/perf/mul_facts.py {driver} "$1"\n')
os.chmod(os.path.join(here, 'facts.sh'), 0o755)
for w in (1, 2, 4, 8, 16):
    lo = 1 if w == 1 else 724
    mode = 'fresh' if w == 1 else f'fresh-w{w}'
    spec = {'name': f'mul-v4-ref-{ver}-w{w}', 'operations': ['mul', 'sqr'], 'driver': driver,
            'impls': {'v4.mul': {'lib': 'libsbn', 'ver': ver, 'code': code, 'desc': desc, 'arena': False,
                                 'min': lo, 'max': 8388608, 'model': models[w]}},
            'modes': [{'mode': mode, 'protocol': 'fresh_operation', 'workers': w, 'cpuset': f'w{w}', 'impls': ['v4.mul']}],
            'driver_cpus_env': True, 'grid': {'min': lo, 'max': 8388608, 'octave_steps': 16},
            'facts_tool': os.path.join(here, 'facts.sh'),
            'repeats': 3, 'harness': 'perfrun-v2', 'seed': 20261017, 'budget_s': 3600,
            'method_key': f'mul-v4-ref-{ver}-w{w}', 'method_budget_s': 3600, 'tags': ['v4-reference', 'mul-api'],
            'oracle': 'residue', 'point_procs': 3, 'layouts': 8}
    path = os.path.join(here, f'ref-w{w}.json')
    with open(path, 'w') as f:
        json.dump(spec, f, indent=1)
    print(path)
