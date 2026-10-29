#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The 2-D spec of the unbalanced products' routes (docs/design/unbalanced.md step 5): bh method mul_2d, an on the
octave grid 64 .. 2^22, bn on the octave grid from 8 to an (perfrun x2 kind bn), W1 fresh; two impls of one driver in
the same processes: v4.mul (the default tuning, with the unbalanced routes) and v4.service.alt (the same code on the
tuning in $SBN4_ALT_TUNING, the routes before: every product by its total), so new / old is a paired ratio.
usage: mkspec_2d.py DRIVER VER CODE OLD_VER > spec.json"""
import json
import sys

driver, ver, code, old_ver = sys.argv[1:5]
model = [[1, 3e-9], [16, 4.2e-8], [64, 2.4e-7], [256, 2.2e-6], [1024, 9e-6], [4096, 4e-5], [16384, 1.9e-4],
         [65536, 1.07e-3], [131072, 2.7e-3], [262144, 5.9e-3], [1048576, 2.75e-2], [4194304, 0.125]]
desc = ('libsbn v4, branch unbalanced: sbn4::mul with the unbalanced products\' routes (docs/design/unbalanced.md: '
        'an x bn in chunks of a on b\'s stored spectrum, u52 / PQ16 / NTT48 kernels by bn and ratio, tuning 26n)')
old_desc = ('the same driver and code on tuning 26m (no unbalanced routes: every product by its total, as main): the '
            'paired baseline of ' + ver)
spec = {
    'name': f'mul2d-{ver}', 'operations': ['mul'], 'bh_op': 'mul_2d', 'dims': ['n', 'bn'], 'driver': driver,
    'impls': {
        'v4.mul': {'lib': 'libsbn', 'ver': ver, 'code': code, 'desc': desc, 'arena': False, 'min': 64,
                   'max': 4194304, 'model': model},
        'v4.service.alt': {'lib': 'libsbn', 'ver': old_ver, 'code': code, 'desc': old_desc, 'arena': False, 'min': 64,
                           'max': 4194304, 'model': model},
    },
    'modes': [{'mode': 'fresh', 'protocol': 'fresh_operation', 'workers': 1, 'cpuset': 'w1',
               'impls': ['v4.mul', 'v4.service.alt']}],
    'grid': {'min': 64, 'max': 4194304, 'octave_steps': 1},
    'x2': {'kind': 'bn', 'min': 8, 'octave_steps': 1},
    'repeats': 3, 'harness': 'perfrun-v2', 'seed': 20261026, 'budget_s': 1800, 'method_key': f'mul2d-{ver}',
    'method_budget_s': 1800, 'tags': ['unbalanced'], 'oracle': 'residue', 'point_procs': 3, 'layouts': 8,
}
assert len(desc) <= 500 and len(old_desc) <= 500
json.dump(spec, sys.stdout, indent=1)
print()
