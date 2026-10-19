#!/usr/bin/env python3
"""y-cruncher FFTv4 precision study (2026-10-20). Reads, never runs, the hash-pinned binary.

  analyze.py tables   decode FFTv4's four tuning tables (shape per convolution length) -> yc_tables.txt
  analyze.py compare  YC's longest length per digit width against our admitted envelope, and the most
                      bits per point at each length (docs/proofs/pq16-envelope/summary.md) -> edges.txt
  analyze.py same     same-input errors: YC (2026-09-08 sweep, v3 research results) against v4's kernels
                      (ours_v4.jsonl from ycsame.cpp) -> same_shape.txt

Table entry (4 bytes, rodata): low u16 = convolution bit length, (v & 0x3ff) << (v >> 10); high u16 =
radix (bits 0-2), digit bits (3-7), log2 (8-14), balanced (15). Real points = radix << log2; capacity =
real points x bits. Our envelope counts complex points, so YC's complex length is real points / 2.
"""
import collections, hashlib, json, math, re, struct, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BINARY = Path('/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/Binaries/24-ZN5 ~ Komari')
SHA256 = '828c5e5ac08b610eeb5f2aeaa9b939b96d2e44f2681a79f5bec7495cf28fbb23'
RODATA = 0x1064000 - 0xc64000            # vaddr - file offset of .rodata
TABLES = [('generic (no processor tuning)', 0x1088460, 0x63), ('Splinter-9900X ES 20240911', 0x10885f0, 0x7e),
          ('Splinter-9900X ES 20250427', 0x10887f0, 0x82), ('Komari-QS 20240715', 0x1088a00, 0x7b)]
SUMMARY = HERE.parents[2] / 'docs/proofs/pq16-envelope/summary.md'
YC_SWEEP = Path('/home/dev/bigint/libsbn_v3/experiments/results/yc_precision_2026-09-08/yc-sweep-analysis.jsonl')


def yc_entries():
    data = BINARY.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA256, 'binary changed'
    for name, addr, count in TABLES:
        for i in range(count):
            lo, hi = struct.unpack_from('<HH', data, addr - RODATA + 4 * i)
            cbits = (lo & 0x3ff) << (lo >> 10)
            radix, bits, lg, bal = hi & 7, (hi >> 3) & 31, (hi >> 8) & 0x7f, hi >> 15
            assert (radix << lg) * bits == cbits, (name, i)
            yield name, i, cbits, radix, bits, lg, bool(bal)


def ours_admitted():
    rows = []
    for line in SUMMARY.read_text().splitlines():
        m = re.match(r'\| (pfa|ct|rac) \| (\d+) \| (是|否) \| (\d) \| (\d+) \| ([0-9.]+) \|.*\| (\S+) \|$', line.strip())
        if m:
            rec, b, bal, M, N, err, verdict = m.groups()
            rows.append((rec, int(b), bal == '是', int(M), int(N), float(err), '准入' in verdict))
    return rows


def tables():
    out = []
    for name, i, cbits, radix, bits, lg, bal in yc_entries():
        if i == 0: out.append(f'== {name}\n# entry  capacity_bits  radix  log2  real_points  complex_points  bits  balanced')
        out.append(f'{i:3d} {cbits:9d} {radix} {lg:2d} {radix << lg:8d} {(radix << lg) // 2:8d} {bits:2d} {int(bal)}')
    (HERE / 'yc_tables.txt').write_text('\n'.join(out) + '\n')


def compare():
    yc = collections.defaultdict(set)
    most_yc = collections.defaultdict(lambda: (0, ''))
    for _, _, _, radix, bits, lg, bal in yc_entries():
        N = (radix << lg) // 2
        yc[(bits, bal, radix)].add(N)
        if bits + 0.5 * bal > most_yc[(radix, N)][0]: most_yc[(radix, N)] = (bits + 0.5 * bal, f"{bits}{'b' if bal else 'u'}")
    adm = collections.defaultdict(dict)
    most = collections.defaultdict(lambda: (0, ''))
    for rec, b, bal, M, N, err, ok in ours_admitted():
        cur = adm[(b, bal, M)].get(N)
        if cur is None or (ok and (not cur[2] or err < cur[0])): adm[(b, bal, M)][N] = (err, rec, ok)
        if ok and b + 0.5 * bal > most[(M, N)][0]: most[(M, N)] = (b + 0.5 * bal, f"{b}{'b' if bal else 'u'} {err:.3f}")
    out = ['# Longest complex length per (bits, balanced, radix): YC (union of its four tables) and ours (admitted, < 0.25)',
           '# bits  digits  M | YC N | ours N (worst error, recipe) | our error at YC N | ours / YC']
    for key in sorted(set(yc) | set(adm)):
        b, bal, M = key
        if b < 16: continue
        ycN = max(yc[key]) if key in yc else None
        ok = [(N, v) for N, v in adm.get(key, {}).items() if v[2]]
        oN, ov = max(ok) if ok else (None, None)
        at = adm.get(key, {}).get(ycN) if ycN else None
        out.append(f"{b} {'bal' if bal else 'uns'} {M} | {ycN or '-'} | {oN or '-'} {f'({ov[0]:.3f} {ov[1]})' if ov else ''} | "
                   f"{f'{at[0]:.3f} {at[1]}' if at else '-'} | {f'{oN / ycN:.1f}x' if oN and ycN else '-'}")
    out += ['', '# Most bits per point at each complex length (b = balanced, u = unsigned): YC | ours (worst error) | ours - YC']
    for M, N in sorted(set(most_yc) | set(most), key=lambda k: (k[1], k[0])):
        if not 256 <= N <= 262144: continue
        y, o = most_yc[(M, N)][1], most[(M, N)][1]
        d = f'{int(o.split()[0][:-1]) - int(y[:-1]):+d}' if y and o else ''
        out.append(f'{M} {N} | {y or "-"} | {o or "-"} | {d}')
    out += ['', '# YC shapes below 16 bits (complex lengths)']
    out += [f"{b} {'bal' if bal else 'uns'} M{M}: {sorted(v)}" for (b, bal, M), v in sorted(yc.items()) if b < 16]
    (HERE / 'edges.txt').write_text('\n'.join(out) + '\n')


def same():
    yc = {json.loads(l)['case']: json.loads(l) for l in YC_SWEEP.read_text().splitlines()}
    ours = collections.defaultdict(dict)
    for l in (HERE / 'ours_v4.jsonl').read_text().splitlines():
        x = json.loads(l)
        assert x['equal'] and not x['bad'] and not x['missing'] and not x['extra']
        ours[x['case']][x['recipe']] = x['max_error']
    shape = collections.defaultdict(lambda: collections.defaultdict(float))
    for c, x in yc.items():
        sh = shape[(x['bits'], x['radix'], x['ncomplex'], x['flag'], x['an'])]
        sh['yc_ext'] = max(sh['yc_ext'], x['max_dev_long'])
        sh['yc_dbl'] = max(sh['yc_dbl'], x['max_dev_double'])
        for r, e in ours[c].items(): sh[r] = max(sh[r], e)
    out = ['# Worst over the 8 patterns of each shape, same operand words. yc_ext/yc_dbl: YC final pass rebuilt in long double /',
           '# double (2026-09-08). pfa/ct/rac: v4 production recipes. Ratios to yc_ext.',
           '# bits M N(complex) balanced an | yc_ext yc_dbl | pfa ct rac | pq/yc rac/yc']
    gm = collections.defaultdict(list)
    f = lambda sh, r: f'{sh[r]:.4f}' if r in sh else '-'
    for key in sorted(shape, key=lambda k: (k[3], k[2], k[0])):
        sh = shape[key]
        pq = [sh[r] for r in ('pfa', 'ct') if r in sh]
        rp = min(pq) / sh['yc_ext'] if pq else None
        rr = sh['rac'] / sh['yc_ext'] if 'rac' in sh else None
        if rp: gm[('PQ/CT', key[3])].append(rp)
        if rr: gm[('RAC', key[3])].append(rr)
        out.append(' '.join(map(str, key)) + f" | {sh['yc_ext']:.4f} {sh['yc_dbl']:.4f} | {f(sh, 'pfa')} {f(sh, 'ct')} {f(sh, 'rac')} | "
                   f"{f'{rp:.2f}' if rp else '-'} {f'{rr:.2f}' if rr else '-'}")
    out.append('')
    for (k, bal), v in sorted(gm.items()):
        out.append(f"{k} {'balanced' if bal else 'unsigned'}: geomean {math.exp(sum(map(math.log, v)) / len(v)):.3f}, "
                   f"range {min(v):.2f}-{max(v):.2f}, {len(v)} shapes")
    (HERE / 'same_shape.txt').write_text('\n'.join(out) + '\n')


if __name__ == '__main__':
    {'tables': tables, 'compare': compare, 'same': same}[sys.argv[1]]()
