# the campaign's specs (run once; the specs are the record)
import json, copy
NEW = dict(ver='v4-1104g', code='f53c1e3d43eab856', driver='/home/dev/bigint/libsbn_v4/build/native/bench/perf_constants_v4',
           desc='libsbn v4, branch series-core 5e39e638 (code f53c1e3d43eab856): sbn4::series::constant_digits, x fraction '
                'digits each proven; bsplit.md 9: tables to 8192 fraction bits (2445 digits) for pi, e, log 2, zeta(3), '
                'Catalan, gamma; above them the series with cheaper rigorous bounds, a per-call bounds memo, recorded '
                'one-block run decisions and the leaf by the precision')
BASE = dict(ver='v4-1104f', code='b1f521c65525be26', driver='/home/dev/bigint/libsbn_v4/build/scratch/bh_base/perf_constants_v4',
            desc='libsbn v4, branch gamma a21f2aeb (code b1f521c65525be26, gamma\'s v4-1104f): sbn4::series::constant_digits, '
                 'x fraction digits each proven; before the series-core round (no tables)')
MAX = {'pi': 262144, 'e': 262144, 'log2': 262144, 'zeta3': 131072, 'catalan': 131072, 'gamma': 65536}
for v in (BASE, NEW):
    for c, mx in MAX.items():
        name = f'series-core-{v["ver"]}-w1-{c}'
        s = {'operations': [f'const_{c}'], 'driver': v['driver'], 'repeats': 3, 'harness': 'perfrun-v2', 'seed': 20261104,
             'budget_s': 1200, 'method_budget_s': 120, 'tags': ['v4-series-core'], 'oracle': 'residue', 'point_procs': 3,
             'layouts': 8, 'name': name, 'method_key': name,
             'impls': {'v4.digits': {'lib': 'libsbn', 'ver': v['ver'], 'code': v['code'], 'desc': v['desc'], 'arena': False,
                                     'min': 10, 'max': mx, 'model': [[10, 1e-6], [1000, 2e-5], [100000, 0.02]]}},
             'modes': [{'mode': 'fresh', 'protocol': 'fresh_operation', 'workers': 1, 'cpuset': 'w1', 'impls': ['v4.digits']}],
             'grid': {'min': 10, 'max': mx, 'octave_steps': 16}}
        json.dump(s, open(f'specs/{name}.json', 'w'), indent=1)
g = json.load(open('../2026-11-04_gamma_bh/specs/gamma-v4-1104f-w16.json'))
g['name'] = g['method_key'] = 'series-core-v4-1104g-w16-gamma'
g['driver'] = NEW['driver']
g['tags'] = ['v4-series-core']
i = g['impls']['v4.digits']
i['ver'], i['code'], i['desc'] = NEW['ver'], NEW['code'], NEW['desc']
json.dump(g, open('specs/series-core-v4-1104g-w16-gamma.json', 'w'), indent=1)
