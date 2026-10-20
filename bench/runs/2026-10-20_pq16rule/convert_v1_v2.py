#!/usr/bin/env python3
"""One-off (2026-10-20): re-encode the measured tuning blob from format 1 (intervals + a 16-class
index + per-quarter short bounds) to format 2 (key tables, plan/tuning.hpp). Same measurement
(bh run 5783bf03), same intervals and bounds; the short bounds become runs keyed by the longer
side. Usage: convert_v1_v2.py IN OUT"""
import struct, sys

MAX = 2 ** 64 - 1
WINDOW = 8


def fnv(data):
    h = 0xcbf29ce484222325
    for b in data:
        h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return h


def pad8(n):
    return (n + 7) & ~7


def key_class(k):
    e = k.bit_length() - 1
    return 8 * e + ((k >> (e - 3)) & 7)


def key_class_first(c):
    return (8 + c % 8) << (c // 8 - 3)


def quarter_first(q):
    return (4 + q % 4) << (q // 4 - 2)


def parse_v1(blob):
    version, size, vocabulary = struct.unpack_from('<IIQ', blob, 8)
    assert blob[:8] == b'SBN4TUNE' and version == 1 and size == len(blob)
    machine = blob[32:96]
    routes, at = [], 128 + 64
    for k in range(2):
        first, count, class_lo, class_count, short_lo, short_count = struct.unpack_from('<6I', blob, 128 + 32 * k)
        last = struct.unpack_from(f'<{count}Q', blob, at)
        at += pad8(8 * count)
        entry = [blob[at + 8 * i: at + 8 * i + 8] for i in range(count)]
        at += pad8(8 * count) + pad8(2 * class_count)
        short = struct.unpack_from(f'<{short_count}I', blob, at)
        at += pad8(4 * short_count)
        routes.append((first, list(last), entry, short_lo, list(short)))
    assert at == len(blob)
    return vocabulary, machine, routes


def block(offset, keys, data, size):
    top = key_class(keys[-2]) if len(keys) > 1 else offset
    length = top - offset + 1
    padded = list(keys) + [MAX] * (WINDOW - 1)
    prefix = []
    for c in range(length):
        first = key_class_first(offset + c)
        prefix.append(sum(1 for k in keys if k < first))
        inside = sum(1 for k in keys[:-1] if first <= k < (key_class_first(offset + c + 1) if c + 1 < length else MAX))
        assert inside <= WINDOW, (c, inside)
    out = struct.pack('<4H', offset, length, len(keys), size)
    out += struct.pack(f'<{length}H', *prefix).ljust(pad8(2 * length), b'\0')
    out += struct.pack(f'<{len(padded)}Q', *padded)
    out += b''.join(data).ljust(pad8(size * len(keys)), b'\0')
    return out


def main():
    vocabulary, machine, routes = parse_v1(open(sys.argv[1], 'rb').read())
    body = b''
    for first, last, entry, short_lo, short in routes:
        body += struct.pack('<II', first, 0)
        body += block(key_class(first), last, entry, 8)
        skeys, svals = [], []
        for i, v in enumerate(short):
            end = MAX if i == len(short) - 1 else quarter_first(short_lo + i + 1) - 1
            if svals and svals[-1] == v:
                skeys[-1] = end
            else:
                skeys.append(end)
                svals.append(v)
        body += block(key_class(128), skeys, [struct.pack('<I', v) for v in svals], 4)
    size = 128 + len(body)
    head = b'SBN4TUNE' + struct.pack('<IIQQ', 2, size, vocabulary, 0) + machine + struct.pack('<I', 2) + b'\0' * 28
    blob = head + body
    blob = blob[:24] + struct.pack('<Q', fnv(blob[:24] + b'\0' * 8 + blob[32:])) + blob[32:]
    open(sys.argv[2], 'wb').write(blob)
    print(f'{sys.argv[2]}: {size} bytes')


if __name__ == '__main__':
    main()
