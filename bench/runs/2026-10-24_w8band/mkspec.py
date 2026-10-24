#!/usr/bin/env python3
"""Specs of the W8-band campaign (2026-10-24): after the Flat team's towers on the ranks and emit chunks by imbalance,
per team width W (2, 4, 8, 16):
  hand-W.json  16384..81386 limbs, mul and sqr: the service as it routes now (plan::mul with the process team: PQ16
               on the team below the tables' NTT48 total) and Flat np5..10 forced on W ranks; the PQ16 -> NTT48
               handover per thread class comes from these runs;
  flat-W.json  84990..2097152 limbs, mul: Flat np5..10 on W ranks (the team rule's Flat candidates).
mkspec.py VER CODE COMMIT"""
import json
import sys

ver, code, commit = sys.argv[1:4]
here = '/home/dev/bigint/libsbn_v4-port/bench/runs/2026-10-24_w8band'
w16 = [[16384, 7e-5], [32768, 1.6e-4], [131072, 5.3e-4], [524288, 1.5e-3], [2097152, 6.2e-3]]
service_desc = (f'libsbn v4 (branch ntt48-port {commit}): v4-1024k + Flat team towers built on the ranks and emit '
                f'chunks by imbalance; plan::mul with the team in its exec (v4.service.plan_team.wN); one persistent '
                f'team per process')


def flat(w, lo, hi):
    f = {2: 7.5, 4: 3.8, 8: 1.9, 16: 1.0}[w]
    return {f'v4.ntt48.np{np}.flat.w{w}': {
        'lib': 'libsbn/diag', 'ver': f'{ver}.np{np}.flat', 'code': code, 'arena': False, 'min': lo, 'max': hi,
        'desc': f'diagnostic team-rule candidate: NTT48 Flat forced to {np} primes on the process team (whole primes '
                f'per rank, then the emit chunks); fresh call = query + team_wake + prepare + execute (branch '
                f'ntt48-port {commit})',
        'model': [[x, t * f] for x, t in w16]} for np in range(5, 11)}


def spec(name, ops, impls, w, lo, hi, key):
    return {'name': name, 'operations': ops, 'driver': '/home/dev/bigint/libsbn_v4-port/build/native/bench/perf_mul_v4',
            'impls': impls, 'modes': [{'mode': f'fresh-w{w}', 'protocol': 'fresh_operation', 'workers': w,
                                       'cpuset': f'w{w}', 'impls': list(impls)}],
            'driver_cpus_env': True, 'grid': {'min': lo, 'max': hi, 'octave_steps': 16}, 'repeats': 3,
            'harness': 'perfrun-v2', 'seed': 20261017, 'budget_s': 3600, 'method_key': key, 'method_budget_s': 3600,
            'tags': ['ntt48-mt', 'rule-candidates', 'w8band'], 'oracle': 'residue', 'point_procs': 3}


for w in (2, 4, 8, 16):
    f = {2: 7.5, 4: 3.8, 8: 1.9, 16: 1.0}[w]
    impls = flat(w, 16384, 81386)
    impls[f'v4.service.plan_team.w{w}'] = {'lib': 'libsbn', 'ver': ver, 'code': code, 'arena': False,
                                           'min': 16384, 'max': 81386, 'desc': service_desc,
                                           'model': [[x, t * f] for x, t in w16]}
    for name, s in ((f'hand-w{w}', spec(f'mul-v4-w8band-{ver}-hand-w{w}', ['mul', 'sqr'], impls, w, 16384, 81386,
                                        f'mul-v4-w8band-hand-w{w}-{ver}')),
                    (f'flat-w{w}', spec(f'mul-v4-w8band-{ver}-flat-w{w}', ['mul'], flat(w, 84990, 2097152), w, 84990,
                                        2097152, f'mul-v4-w8band-flat-w{w}-{ver}'))):
        with open(f'{here}/{name}.json', 'w') as fp:
            json.dump(s, fp, indent=1)
        print(f'{here}/{name}.json')
