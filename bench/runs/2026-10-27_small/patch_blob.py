"""A diagnostic tuning blob: the serial mul route without the S tier's short-side bound (every bn routed by the total)
and without unbalanced routes (serial slot ratio16 = max). Usage: patch_blob.py IN OUT"""
import struct, sys
sys.path.insert(0, '/home/dev/bigint/libsbn_v4-unbal/tools')
import gen_tuning_default as g
blob = bytearray(open(sys.argv[1], 'rb').read())
calls = []
orig = g.read_block
def rb(b, at, entry, mullo=False, mid=False, fp=False, unbal=False):
    offset, length, count, kb, db = struct.unpack_from('<3HBB', b, at)
    data_at = at + 8 + g.pad8(2 * length) + g.pad8(kb * (count + g.PAD[kb]))
    calls.append((entry, mullo, mid, fp, unbal, data_at, count))
    return orig(b, at, entry, mullo, mid, fp, unbal)
g.read_block = rb
g.parse(bytes(blob))
_, _, _, _, _, at, n = calls[1]          # route 0 (mul) short side: uint32 values
struct.pack_into(f'<{n}I', blob, at, *([0] * n))
u = [c for c in calls if c[4]][0]        # the serial unbalanced slot: entries <IBBBB>, ratio16 first
for i in range(u[6]): struct.pack_into('<I', blob, u[5] + 8 * i, 0xffffffff)
struct.pack_into('<Q', blob, 24, g.fnv(bytes(blob[:24]) + b'\0' * 8 + bytes(blob[32:])))
open(sys.argv[2], 'wb').write(blob)
g.read_block = orig
g.parse(bytes(blob))
print('short entries', n, 'unbal entries', u[6])
