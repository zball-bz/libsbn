#!/usr/bin/env python3
"""CPU seconds by code category from thrprof.py --json (cpu-clock at 1 ms: one sample = 1 ms on CPU).
usage: cats.py yc|v4 PROFILE.json [--other N]"""
import json, re, sys, collections
kind, path = sys.argv[1:3]
d = json.load(open(path)); s = d['samples']
def yc_cat(name):
    if name in ('SPIN',): return 'spin'
    if name in ('kernel', 'lib', 'unknown'): return name
    a = int(name, 16)
    if 0x55d600 <= a < 0x61b580: return 'product: FFTv4'
    if 0x7c0000 <= a < 0xa40000 or 0xb40000 <= a < 0x1040000: return 'product: integer (NTT, basecase)'
    if 0x1040000 <= a < 0x1064000: return 'high region (basecase 0x10453b0, ...)'
    if 0x490000 <= a < 0x4c6000: return 'series code'
    return 'other y-cruncher'
def v4_cat(name):
    if name == 'SPIN': return 'spin'
    if name in ('unknown',) or name.startswith('[k'): return 'kernel/unknown'
    if 'ntt48' in name: return 'product: NTT48'
    if 'pq16' in name: return 'product: PQ16'
    if 'u52' in name: return 'product: u52'
    if re.search(r'memmove|memcpy|memset', name): return 'memcpy/memset'
    if re.match(r'sbn4_(add|sub|mul_1|addmul|submul|lshift|rshift|copy|com|neg|zero)', name) or 'linear' in name or 'exec_' in name: return 'linear passes'
    if 'mul_basecase' in name or 'sbn4_mul' in name or 'sqr_basecase' in name or 'karatsuba' in name.lower() or 'toom' in name: return 'product: basecase/karatsuba'
    if 'series' in name: return 'series code'
    if 'team' in name: return 'team runtime'
    return 'other'
cat = collections.Counter(); ex = collections.defaultdict(collections.Counter)
for n, c in s.items():
    k = (yc_cat if kind == 'yc' else v4_cat)(n); cat[k] += c; ex[k][n] += c
tot = sum(cat.values())
print('%s: %.1f CPU-s on CPU over a %.3f s window' % (kind, tot / 1000, d['window']))
for k, c in cat.most_common():
    top = ', '.join('%s %.1f' % (n[:50], v / 1000) for n, v in ex[k].most_common(3))
    print('  %-40s %7.2f s  %5.1f %%   %s' % (k, c / 1000, 100.0 * c / tot, top))
