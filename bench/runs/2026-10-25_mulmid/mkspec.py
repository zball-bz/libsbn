#!/usr/bin/env python3
"""Reference specs of the middle product (2026-10-25; docs/design/mulmid.md): bh method mulmid at n is the Newton shape
(2n - 1) x n (GMP's mpn_mulmid_n shape). v4.mulmid (sbn4::mulmid, one library call per timed operation) and
v4.mulmid.full (sbn4::mul of the same operands: what the middle product saves against, libsbn/diag) at W1 (n 1 .. 2^22,
an up to 2^23 - 1 as mul's reference) and W2/W4/W8/W16 (n from 512, the team from key an + 1 = 1536 on), the
1/16-octave grid, per-point algorithm facts from facts.sh (bench/perf/mulmid_facts.py on this driver).
mkspec.py VER CODE COMMIT"""
import json
import os
import sys

ver, code, commit = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
driver = '/home/dev/bigint/libsbn_v4-mulmid/build/native/bench/perf_mulmid_v4'
# s per call of the middle product at n, about mul's n x n (bh v4-1024u); the full product about 1.6x that
models = {
    1: [[1, 3e-9], [16, 6e-8], [64, 3e-7], [256, 2.5e-6], [1024, 9e-6], [4096, 4e-5], [16384, 1.9e-4],
        [65536, 1.07e-3], [262144, 5.9e-3], [1048576, 2.75e-2], [4194304, 0.13]],
    2: [[512, 6e-6], [1024, 7e-6], [4096, 2.5e-5], [16384, 1.16e-4], [65536, 6.6e-4], [262144, 3.0e-3],
        [1048576, 1.55e-2], [4194304, 0.07]],
    4: [[512, 6e-6], [1024, 7e-6], [4096, 1.8e-5], [16384, 7e-5], [65536, 3.6e-4], [262144, 1.7e-3],
        [1048576, 9e-3], [4194304, 0.045]],
    8: [[512, 6e-6], [1024, 6.8e-6], [4096, 1.34e-5], [16384, 4.5e-5], [65536, 1.9e-4], [262144, 1.0e-3],
        [1048576, 5.4e-3], [4194304, 0.025]],
    16: [[512, 6e-6], [1024, 6.8e-6], [4096, 1.34e-5], [16384, 4.5e-5], [65536, 1.9e-4], [262144, 7.2e-4],
         [1048576, 3.3e-3], [4194304, 0.014]],
}
full = lambda m: [[n, 1.6 * s] for n, s in m]   # noqa: E731
desc = (f'libsbn v4 middle product (branch mulmid {commit}): sbn4::mulmid (api/mulmid.hpp), the window of a (2n-1) x n '
        f'product within +-1 at its bottom: basecase band, u52 (v3 guarded middle, Karatsuba), PQ16 minus rings, '
        f'NTT48 Flat rings (on teams too), the full product; routes measured by tune_mulmid (tables 2026-10-25o, '
        f'widths 2/4/8/16); one persistent team per process; algorithm per point in facts')
desc_full = (f'libsbn v4 (branch mulmid {commit}): sbn4::mul of the middle product\'s operands, (2n-1) x n, the whole '
             f'product (the yardstick the middle product saves against; diagnostic)')
assert len(desc) <= 500 and len(desc_full) <= 500, (len(desc), len(desc_full))
with open(os.path.join(here, 'facts.sh'), 'w') as f:
    f.write('#!/bin/sh\n# perfrun facts_tool: the plan facts of v4.mulmid from this campaign\'s driver\n'
            f'exec python3 -B /home/dev/bigint/libsbn_v4-mulmid/bench/perf/mulmid_facts.py {driver} "$1"\n')
os.chmod(os.path.join(here, 'facts.sh'), 0o755)
for w in (1, 2, 4, 8, 16):
    lo = 1 if w == 1 else 512
    hi = 4194304
    mode = 'fresh' if w == 1 else f'fresh-w{w}'
    spec = {'name': f'mulmid-v4-ref-{ver}-w{w}', 'operations': ['mulmid'], 'driver': driver,
            'impls': {'v4.mulmid': {'lib': 'libsbn', 'ver': ver, 'code': code, 'desc': desc, 'arena': False,
                                    'min': lo, 'max': hi, 'model': models[w]},
                      'v4.mulmid.full': {'lib': 'libsbn/diag', 'ver': ver + '.full', 'code': code, 'desc': desc_full,
                                         'arena': False, 'min': lo, 'max': hi, 'model': full(models[w])}},
            'modes': [{'mode': mode, 'protocol': 'fresh_operation', 'workers': w, 'cpuset': f'w{w}',
                       'impls': ['v4.mulmid', 'v4.mulmid.full']}],
            'driver_cpus_env': True, 'grid': {'min': lo, 'max': hi, 'octave_steps': 16},
            'facts_tool': os.path.join(here, 'facts.sh'),
            'repeats': 3, 'harness': 'perfrun-v2', 'seed': 20261025, 'budget_s': 3600,
            'method_key': f'mulmid-v4-ref-{ver}-w{w}', 'method_budget_s': 3600, 'tags': ['v4-reference', 'mulmid'],
            'oracle': 'window', 'point_procs': 3, 'layouts': 8}
    path = os.path.join(here, f'ref-w{w}.json')
    with open(path, 'w') as f:
        json.dump(spec, f, indent=1)
    print(path)
