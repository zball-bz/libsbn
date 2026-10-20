#!/usr/bin/env python3
"""One-off (2026-10-20): re-encode the tuning blob from format 2 (u64 keys, 7 pad keys) to format 3
(u32 keys for the route tables, 2 pad keys, scalar groups of three; plan/tuning.hpp). Same
measurement (bh run 5783bf03) and the same intervals. Usage: convert_v2_v3.py IN OUT"""
import struct, sys


def fnv(data):
    h = 0xcbf29ce484222325
    for b in data:
        h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return h


def pad8(n):
    return (n + 7) & ~7


def main():
    blob = open(sys.argv[1], 'rb').read()
    assert blob[:8] == b'SBN4TUNE' and struct.unpack_from('<I', blob, 8)[0] == 2
    out, at = bytearray(blob[:128]), 128
    for _ in range(2):
        out += blob[at:at + 8]
        at += 8
        for _ in range(2):
            offset, length, count, size = struct.unpack_from('<4H', blob, at)
            at += 8
            prefix = blob[at:at + pad8(2 * length)]
            at += pad8(2 * length)
            keys = struct.unpack_from(f'<{count}Q', blob, at)
            at += 8 * (count + 7)
            data = blob[at:at + pad8(size * count)]
            at += pad8(size * count)
            assert keys[-1] == 2 ** 64 - 1 and all(k < 2 ** 32 - 1 for k in keys[:-1])
            k32 = [min(k, 2 ** 32 - 1) for k in keys] + [2 ** 32 - 1] * 2
            out += struct.pack('<3HBB', offset, length, count, 4, size) + prefix
            out += struct.pack(f'<{len(k32)}I', *k32).ljust(pad8(4 * len(k32)), b'\0') + data
    assert at == len(blob)
    struct.pack_into('<II', out, 8, 3, len(out))
    struct.pack_into('<Q', out, 24, 0)
    struct.pack_into('<Q', out, 24, fnv(bytes(out[:24]) + b'\0' * 8 + bytes(out[32:])))
    open(sys.argv[2], 'wb').write(out)
    print(f'{sys.argv[2]}: {len(out)} bytes')


if __name__ == '__main__':
    main()
