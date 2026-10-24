#!/usr/bin/env python3
"""Alternative tuning tables for same-run table A/B (SBN4_ALT_TUNING; README).
Reads a tuning blob (tools/gen_tuning_default.parse), decodes the route tables into intervals of totals,
replaces the routes over given intervals and writes the blob again (same header, new size and checksum).
  alttab.py show BLOB [mul|sqr]                 the intervals and their entries
  alttab.py copy BLOB OUT                       re-encode unchanged (must be byte-identical: the A/A table)
  alttab.py edit BLOB OUT OP:LO:HI:NFULL:RADIX:RECIPE:BITS[b] ...
                                                route totals LO..HI of OP through the fold of that shape
"""
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools'))
import gen_tuning_default as g   # noqa: E402

TIER = ('small', 'u52', 'pq16', 'ntt48', 'fold')
MAX32 = 2 ** 32 - 1


def key_class(k):
    e = k.bit_length() - 1
    return 8 * e + ((k >> (e - 3)) & 7)


def key_class_first(c):
    return (8 + c % 8) << (c // 8 - 3)


def name(e):
    nfull, tier, radix, recipe, bits = e
    if tier in (0, 1, 3):
        return TIER[tier]
    s = '%s-%d%s-M%d-%d' % ('ct' if recipe else 'pfa', bits & 0x7f, 'b' if bits & 0x80 else 'u', radix, nfull)
    return ('fold ' + s) if tier == 4 else s


def intervals(block, first):
    out, lo = [], first
    for k, d in zip(block['key'], block['data']):
        out.append((lo, k, d))
        lo = k + 1
    return out


def encode_block(b, keys, data, entry):
    """b: the original block (offset and index length kept); keys ascending, the last MAX32."""
    off, length = b['head'][0], b['head'][1]
    prefix = [sum(1 for k in keys if k < key_class_first(off + c)) if off + c >= 24 else 0 for c in range(length)]
    out = struct.pack('<3HBB', off, length, len(keys), 4, 8 if entry else 4)
    out += struct.pack('<%dH' % length, *prefix).ljust(g.pad8(2 * length), b'\0')
    kk = list(keys) + [MAX32] * g.PAD[4]
    out += struct.pack('<%dI' % len(kk), *kk).ljust(g.pad8(4 * len(kk)), b'\0')
    if entry:
        out += b''.join(struct.pack('<IBBBB', *d) for d in data)
    else:
        out += struct.pack('<%dI' % len(data), *data).ljust(g.pad8(4 * len(data)), b'\0')
    return out, prefix


def encode(blob, routes, lows):
    head = bytearray(blob[:g.HEADER])
    body = b''
    for r in routes:
        body += struct.pack('<II', r['first'], 0)
        for tab, entry in (('total', True), ('short', False)):
            enc, _ = encode_block(r[tab], r[tab]['key'][:r[tab]['head'][2]], r[tab]['data'], entry)
            body += enc
    for b in lows:
        body += blob_block(b)
    out = bytearray(head + body)
    struct.pack_into('<I', out, 12, len(out))
    struct.pack_into('<Q', out, 24, 0)
    struct.pack_into('<Q', out, 24, g.fnv(bytes(out[:24]) + b'\0' * 8 + bytes(out[32:])))
    return bytes(out)


def blob_block(b):
    """a mullo block, re-encoded verbatim"""
    off, length, count = b['head']
    out = struct.pack('<3HBB', off, length, count, b['kb'], 4)
    out += struct.pack('<%dH' % length, *b['prefix']).ljust(g.pad8(2 * length), b'\0')
    kk = list(b['key'])
    out += struct.pack('<%dI' % len(kk), *kk).ljust(g.pad8(4 * len(kk)), b'\0')
    out += b''.join(struct.pack('<BBBB', m, beta, 0, 0) for m, beta in b['data'])
    return out.ljust(len(out) + (-len(out)) % 8, b'\0')


def replace(r, lo, hi, entry):
    iv = intervals(r['total'], r['first'])
    new = []
    for a, b, d in iv:
        if b < lo or a > hi:
            new.append((a, b, d))
            continue
        if a < lo:
            new.append((a, lo - 1, d))
        if not new or new[-1][1] < lo:
            new.append((lo, hi, entry))
        if b > hi:
            new.append((hi + 1, b, d))
    merged = []
    for a, b, d in new:   # adjacent equal entries become one interval
        if merged and merged[-1][2] == d and merged[-1][1] + 1 == a:
            merged[-1] = (merged[-1][0], b, d)
        else:
            merged.append((a, b, d))
    t = dict(r['total'])
    t['key'] = [b for _, b, _ in merged]
    t['data'] = [d for _, _, d in merged]
    t['head'] = (t['head'][0], t['head'][1], len(merged))
    r['total'] = t


def main():
    cmd, src = sys.argv[1], Path(sys.argv[2])
    blob = src.read_bytes()
    voc, machine, routes, lows = g.parse(blob)
    if cmd == 'show':
        for op, r in zip(('mul', 'sqr'), routes):
            if len(sys.argv) > 3 and sys.argv[3] != op:
                continue
            print('%s: from %d' % (op, r['first']))
            for a, b, d in intervals(r['total'], r['first']):
                print('  %8d .. %10s %s' % (a, '' if b == MAX32 else b, name(d)))
        return
    out = Path(sys.argv[3])
    if cmd == 'copy':
        enc = encode(blob, routes, lows)
        for op, r in zip(('mul', 'sqr'), routes):   # the index rule reproduces the tuner's
            for tab, entry in (('total', True), ('short', False)):
                _, p = encode_block(r[tab], r[tab]['key'][:r[tab]['head'][2]], r[tab]['data'], entry)
                if tuple(p) != tuple(r[tab]['prefix']):
                    sys.exit('%s %s: prefix rule differs' % (op, tab))
        if enc != blob:
            sys.exit('re-encoding differs from the blob')
        out.write_bytes(enc)
        print('identical copy: %s (%d bytes)' % (out, len(enc)))
        return
    if cmd == 'edit':
        for spec in sys.argv[4:]:
            op, lo, hi, nfull, radix, recipe, bits = spec.split(':')
            bal = bits.endswith('b')
            entry = (int(nfull), 4, int(radix), int(recipe), int(bits.rstrip('bu')) | (0x80 if bal else 0))
            replace(routes[('mul', 'sqr').index(op)], int(lo), int(hi), entry)
        out.write_bytes(encode(blob, routes, lows))
        print('wrote %s' % out)
        return
    sys.exit(__doc__)


if __name__ == '__main__':
    main()
