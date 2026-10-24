#!/usr/bin/env python3
"""Compare two versions of the generated PQ16 envelope headers (admitted shapes, fold ranges).
usage: envcmp.py OLD_REV [NEW_REV]   (git revisions; NEW_REV default: the working tree)"""
import math
import re
import subprocess
import sys

V4 = __import__('os').path.abspath(__import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..', '..'))


def text(rev, path):
    if rev is None:
        return open(V4 + '/' + path).read()
    return subprocess.run(['git', 'show', '%s:%s' % (rev, path)], capture_output=True, text=True, cwd=V4,
                          check=True).stdout


def rows(src):
    out = {}
    for m in re.finditer(r'\{(\d+), (\d+), (\d+), (\d), (\d+), (true|false), ([^}]*)\}', src):
        key = (int(m.group(1)), int(m.group(3)), int(m.group(4)), int(m.group(5)), m.group(6) == 'true')
        out[key] = [float(x) for x in m.group(7).split(', ')]
    return out


def name(k):
    return 'N=%d M=%d %s %d%s' % (k[0], k[1], 'ct' if k[2] else 'pfa', k[3], 'b' if k[4] else 'u')


def main():
    old_rev = sys.argv[1]
    new_rev = sys.argv[2] if len(sys.argv) > 2 else None
    a, b = rows(text(old_rev, 'src/gen/pq16_envelope.hpp')), rows(text(new_rev, 'src/gen/pq16_envelope.hpp'))
    print('linear: %d -> %d admitted' % (len(a), len(b)))
    for k in sorted(set(a) - set(b)):
        print('  left:   %s (worst was %.4g)' % (name(k), a[k][-1]))
    for k in sorted(set(b) - set(a)):
        print('  joined: %s (worst %.4g)' % (name(k), b[k][-1]))
    both = sorted(set(a) & set(b))
    q = [b[k][-1] / a[k][-1] for k in both]
    print('  worst error new/old over %d shapes: geomean %.3f, lower %d, equal %d, higher %d, max ratio %.2f' % (
        len(both), math.exp(sum(map(math.log, q)) / len(q)), sum(x < 1 for x in q), sum(x == 1 for x in q),
        sum(x > 1 for x in q), max(q)))
    fa, fb = rows(text(old_rev, 'src/gen/pq16_fold.hpp')), rows(text(new_rev, 'src/gen/pq16_fold.hpp'))
    print('fold: %d -> %d ranges' % (len(fa), len(fb)))
    for k in sorted(set(fa) - set(fb)):
        print('  fold left:   %s [%d, %d]' % (name(k), fa[k][1], fa[k][2]))
    for k in sorted(set(fb) - set(fa)):
        print('  fold joined: %s [%d, %d]' % (name(k), fb[k][1], fb[k][2]))
    narrower = wider = 0
    for k in sorted(set(fa) & set(fb)):
        (ra, loa, hia), (rb, lob, hib) = fa[k][:3], fb[k][:3]
        if (lob, hib) != (loa, hia):
            if hib < hia or lob > loa:
                narrower += 1
                print('  fold narrower: %s ring %d: [%d, %d] -> [%d, %d]' % (name(k), ra, loa, hia, lob, hib))
            else:
                wider += 1
    print('  fold ranges: %d wider, %d narrower, %d unchanged' % (wider, narrower,
                                                                 len(set(fa) & set(fb)) - wider - narrower))


if __name__ == '__main__':
    main()
