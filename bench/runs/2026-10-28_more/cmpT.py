"""Compare two tuning blobs' cost tables: per shape A, F and the fold base (via tune show is not enough: parse the blob)."""
import struct, sys, math
sys.path.insert(0, '/home/dev/bigint/libsbn_v4-unbal/tools')
import gen_tuning_default as g
def bc(p):
    return g.parse(open(p,'rb').read())[-1]
a, b = bc(sys.argv[1]), bc(sys.argv[2])
def cmp(name, xa, xb):
    r = sorted((y / x, i) for i, (x, y) in enumerate(zip(xa, xb)) if x > 0 and y > 0)
    v = [t[0] for t in r]
    print('%-5s n %d median %.3f p5 %.3f p95 %.3f min %.3f (%d) max %.3f (%d), |ln|>0.05: %d' % (name, len(v), v[len(v)//2], v[len(v)//20], v[len(v)*19//20], r[0][0], r[0][1], r[-1][0], r[-1][1], sum(abs(math.log(x)) > 0.05 for x in v)))
cmp('A', [s[0] for s in a['shapes']], [s[0] for s in b['shapes']])
cmp('F', [s[1] for s in a['shapes']], [s[1] for s in b['shapes']])
if 'fold' in a and 'fold' in b: cmp('fold', [s[0] for s in a['fold']], [s[0] for s in b['fold']])
