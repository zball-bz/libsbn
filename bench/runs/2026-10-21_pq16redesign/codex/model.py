"""Static integer/traffic model only. No library execution, compilation or timing.
Run: taskset -c 0,1 python3 -B <absolute path to this file>
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import math
import re

ROOT = Path('/home/dev/bigint/libsbn_v4')
OUT = ROOT / 'bench/runs/2026-10-21_pq16redesign/codex'


def classic(n):
    lg = n.bit_length() - 1
    if lg == 6:
        return [], 64
    leaf_lg = 5 + (lg - 7) % 3
    count = (lg - 2 - leaf_lg) // 3
    return [(8, (n // 4) // (8 ** i)) for i in range(count)], 1 << leaf_lg


def odd(n):
    lg = n.bit_length() - 1
    if lg == 6:
        return [], 64
    special = {11: [8, 8], 12: [8, 4, 4], 13: [8, 8, 4]}
    if lg not in special:
        stages, leaf = classic(n)
        return [(4, n)] + stages, leaf
    size = n
    result = []
    for radix in special[lg]:
        result.append((radix, size))
        size //= radix
    assert size == 32
    return result, 32


def leaf_passes(leaf):
    return 2 if leaf == 128 else 1


def schedule(total, m, recipe):
    n = total // m
    assert total == n * m and n & (n - 1) == 0
    if m == 1:
        fs, fl = classic(n)
        ins, il = fs, fl
    elif recipe == 'ct':
        fs, fl = odd(n)
        ins, il = fs, fl
    else:
        fs, fl = classic(n)
        fs = [(4, n)] + fs
        ins, il = odd(n)
    f = len(fs) + leaf_passes(fl)
    inv = len(ins) + leaf_passes(il)
    k_mul, k_square = 2 * f + inv + 3, f + inv + 2
    return {'N_complex': total, 'M': m, 'branch': n, 'recipe': recipe,
            'forward_middle': fs, 'forward_leaf': fl,
            'inverse_middle_execution': list(reversed(ins)), 'inverse_leaf': il,
            'V_bytes': 16 * total, 'K_mul': k_mul, 'K_square': k_square,
            'main_array_read_bytes_excluding_input': k_mul * 16 * total,
            'main_array_write_bytes_excluding_output': k_mul * 16 * total}


representatives = [schedule(n, 1, 'pow2') for n in
                   (1024, 4096, 8192, 16384, 32768, 65536, 131072)]
representatives += [schedule(768, 3, 'ct'), schedule(12288, 3, 'ct'),
                    schedule(12288, 3, 'pfa'), schedule(229376, 7, 'ct')]

# Exact arithmetic checks for the proposed CT factorization and negation map.
# These enumerate index identities only: not an FFT, nor an accuracy test.
pair_checks = []
for n, r in [(16384, 32), (32768, 32), (65536, 32), (131072, 32), (229376, 224)]:
    c = n // r
    assert r * c == n
    for k in range(n):
        a, q = k % r, k // r
        ap, qp = (-a) % r, (-q - (a != 0)) % c
        assert ap + r * qp == (-k) % n
        app, qpp = (-ap) % r, (-qp - (ap != 0)) % c
        assert app + r * qpp == k
    pair_checks.append({'N': n, 'R': r, 'C': c, 'checked': n,
                        'mul_pair_data_bytes': 64 * c, 'square_pair_data_bytes': 32 * c})

# Simplified set-index model: diagnostic of address congruences, not Zen5 PMU.
set_checks = []
for n in (16384, 32768, 65536, 131072):
    row_bytes = 16 * n // 32
    for pad in (0, 64, 128):
        histogram = {}
        for row in range(32):
            index = ((row * (row_bytes + pad)) // 64) % 64
            histogram[index] = histogram.get(index, 0) + 1
        set_checks.append({'N': n, 'pad': pad, 'row_bytes': row_bytes,
                           'L1_distinct_sets_at_same_column': len(histogram),
                           'max_row_heads_per_set': max(histogram.values())})

route_file = ROOT / 'build/ab/s225/routes.txt'
routes = []
weights = {}
for line in route_file.read_text().splitlines():
    if line.startswith('sqr:'):
        break
    hit = re.match(r'\s*(\d+)\s*\.\.\s*(\d+)\s+(fold\s+)?(ct|pfa)-(\d+)([ub])-M([1357])-(\d+)', line)
    if not hit:
        continue
    lo, hi = int(hit[1]), int(hit[2])
    key = f'{hit[4]}-{hit[5]}{hit[6]}-M{hit[7]}'
    weight = math.log((hi + 1) / lo)
    weights[key] = weights.get(key, 0) + weight
    routes.append({'lo': lo, 'hi': hi, 'fold': bool(hit[3]), 'tuple': key,
                   **schedule(int(hit[8]), int(hit[7]), hit[4])})
total_weight = sum(weights.values())
coverage = [{'tuple': key, 'log_weight_fraction': value / total_weight}
            for key, value in sorted(weights.items(), key=lambda x: -x[1])]

bindings = [(16, 'b'), (17, 'u'), (17, 'b'), (18, 'u'),
            (18, 'b'), (19, 'u'), (19, 'b'), (20, 'b')]
phases = [{'bits': b, 'sign': s, 'raw_alignment_phases': 4 // math.gcd(b, 4)}
          for b, s in bindings]
byte_origin_checks = 0
for b in range(16, 21):
    for u in range(4):
        for odd_digit in range(2):
            for lane in range(8):
                old_byte = ((16*u*b)//64)*8 + ((16*u*b)%64+(2*lane+odd_digit)*b)//8
                new_byte = 2*u*b + ((2*lane+odd_digit)*b)//8
                assert old_byte == new_byte
                assert ((16*u*b)+(2*lane+odd_digit)*b)%8 == ((2*lane+odd_digit)*b)%8
                byte_origin_checks += 1
stripe_origin_checks = 0
for n, m in [(1024, 1), (4096, 1), (256, 3), (1024, 5), (32768, 7)]:
    stripe_len, fronts = (n//4, 4) if m == 1 else (n, m)
    for b in range(16, 21):
        for stripe in range(fronts):
            for j in (0, 32, 64):
                first_limb = ((stripe*stripe_len+j)*b)//32
                for u in range(4):
                    for digit in range(16):
                        old_byte = 8*first_limb + ((16*u*b)//64)*8 + ((16*u*b)%64+digit*b)//8
                        new_byte = ((stripe*stripe_len+j+8*u)*b)//4 + (digit*b)//8
                        assert old_byte == new_byte
                        stripe_origin_checks += 1

sources = ['src/core/pq16.cpp', 'src/core/pq16/engine.hpp',
           'src/core/pq16/variable.hpp', 'src/core/pq16/ct.hpp',
           'src/core/pq16/root_bank.hpp', 'src/core/pq16/root_bank.cpp',
           'src/plan/mul.cpp', 'src/plan/fold.cpp', 'src/plan/tune.cpp',
           'src/gen/tuning_default.hpp', 'build/ab/s225/routes.txt',
           'bench/runs/2026-10-21_pq16redesign/BRIEF.md']
hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sources}

memory_only = (2 * (Fraction(495, 10) - Fraction(313, 10)) +
               (Fraction(495, 10) - Fraction(374, 10))) * 256
result = {
    'scope': 'Static source-derived request model; no CPU/cache timings measured.',
    'exclusions': ['root operands', 'codec staging', 'boundary/head repeats',
                   'compiler spills', 'cache RFO/writeback', 'fold correction'],
    'representatives': representatives, 'route_schedules': routes,
    'route_log_weights_not_runtime_frequency': coverage,
    'proposed_CT_pair_index_checks': pair_checks,
    'simple_cache_congruences_not_hardware_simulation': set_checks,
    'codec_phase_counts': phases,
    'byte_origin_gather_index_equalities_checked': byte_origin_checks,
    'byte_origin_stripe_base_equalities_checked': stripe_origin_checks,
    'N16384_outer_r8_excess_cycles_from_saved_microbench': float(memory_only),
    'N16384_conditional_whole_mul_ceiling_percent': float(memory_only / 175700 * 100),
    'N16384_pad_forward_only_conditional_percent': 2 * (50.3 - 47.9) / 175.7 * 100,
    'source_sha256': hashes,
}
(OUT / 'MODEL.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('Static model written:', OUT / 'MODEL.json')
print('Route rows:', len(routes), 'CT pair checks:', sum(x['checked'] for x in pair_checks))
print('Outer-r8 conditional bound:', round(float(memory_only / 175700 * 100), 3), '%')
print('Top route tuples:', [(x['tuple'], round(100*x['log_weight_fraction'], 2)) for x in coverage[:8]])
