#!/usr/bin/env python3
"""Reference specs of the middle product after the u52 window path in registers and tables 25v (2026-10-25,
bench/runs/2026-10-25_mulmid-z, docs/design/mulmid.md): as 2026-10-25_mulmid/mkspec.py (bh method mulmid at n is the
Newton shape (2n - 1) x n; v4.mulmid, libsbn; W1 the whole range (the serial route re-tuned), W2..W16 512..1024 (the
serial route below the width classes' first key); 1/16 octave; facts from facts.sh).
mkspec_nn.py VER CODE COMMIT: the paired pass, W2..W16 from n 32768, v4.mulmid with v4.mulmid.nn (sbn4::mul n x n in
the same processes, libsbn/diag VER.nn): the middle product against the product it approaches, same run."""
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
desc = (f'libsbn v4 middle product (branch mulmid {commit}): sbn4::mulmid, the window of a (2n-1) x n product within '
        f'+-1 at its bottom: scalar register windows, u52 (window path in registers to band digit 40), PQ16 minus rings (folded below an + 1 too), NTT48 '
        f'transposed TFT (v3 TMP with the v4 kernels: Flat, teams by primes, packed, W16 on 8 ranks; Bailey, teams by items) or Flat rings, the '
        f'full product; routes by tune_mulmid (tables 2026-10-25v, widths 2/4/8/16); one team per process; algorithm in facts')
desc_full = (f'libsbn v4 (branch mulmid {commit}): sbn4::mul of the middle product\'s long side\'s top n limbs by the short side, '
             f'n x n (the product the middle product approaches, timed in the same processes; diagnostic)')
assert len(desc) <= 500 and len(desc_full) <= 500, (len(desc), len(desc_full))
with open(os.path.join(here, 'facts.sh'), 'w') as f:
    f.write('#!/bin/sh\n# perfrun facts_tool: the plan facts of v4.mulmid from this campaign\'s driver\n'
            f'exec python3 -B /home/dev/bigint/libsbn_v4-mulmid/bench/perf/mulmid_facts.py {driver} "$1"\n')
os.chmod(os.path.join(here, 'facts.sh'), 0o755)
for w in (2, 4, 8, 16):
    lo = 32768
    hi = 4194304
    mode = 'fresh' if w == 1 else f'fresh-w{w}'
    spec = {'name': f'mulmid-v4-nn-{ver}-w{w}', 'operations': ['mulmid'], 'driver': driver,
            'impls': {'v4.mulmid': {'lib': 'libsbn', 'ver': ver, 'code': code, 'desc': desc, 'arena': False,
                                    'min': lo, 'max': hi, 'model': models[w]},
                      'v4.mulmid.nn': {'lib': 'libsbn/diag', 'ver': ver + '.nn', 'code': code, 'desc': desc_full,
                                       'arena': False, 'min': lo, 'max': hi, 'model': models[w]}},
            'modes': [{'mode': mode, 'protocol': 'fresh_operation', 'workers': w, 'cpuset': f'w{w}',
                       'impls': ['v4.mulmid', 'v4.mulmid.nn']}],
            'driver_cpus_env': True, 'grid': {'min': lo, 'max': hi, 'octave_steps': 16},
            'facts_tool': os.path.join(here, 'facts.sh'),
            'repeats': 3, 'harness': 'perfrun-v2', 'seed': 20261025, 'budget_s': 3600,
            'method_key': f'mulmid-v4-nn-{ver}-w{w}', 'method_budget_s': 3600, 'tags': ['v4-reference', 'mulmid'],
            'oracle': 'window', 'point_procs': 3, 'layouts': 8}
    path = os.path.join(here, f'nn-w{w}.json')
    with open(path, 'w') as f:
        json.dump(spec, f, indent=1)
    print(path)
