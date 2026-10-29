"""Specs for the candidate v4-1027a (branch mul-small): kladder-v2 (the A/B against v4-1026r and the star) and the
dense probes' grids (diag: the route on P1a / P1b / P3, u52 forced on P3). usage: mkspecs_1027.py VER CODE COMMIT"""
import json, sys
ver, code, commit = sys.argv[1:4]
S = '/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/m2d/'
desc = ('libsbn v4, branch mul-small (%s, code %s): the S tier basecase per short side by measurement, u52 long shapes in '
        'blocks below 160 digits, no u52 chunks within its range, short-side bounds by tune short (1/16 octave), the serial '
        'unbalanced routes re-tuned (tables 27b)' % (commit, code))
k2 = json.load(open(S + 'mul2d-cand-w1.json'))
k2['name'] = k2['method_key'] = 'mul2d-kladder-' + ver
k2['impls']['v4.mul'].update(ver=ver, code=code, desc=desc + ' on the 2-D schedule kladder-v2')
k2['tags'] = ['mul2d-candidate']
json.dump(k2, open(S + 'k2_%s.json' % ver, 'w'), indent=1)
for p in ('p1a', 'p1b', 'p3'):
    s = json.load(open(S + p + '.json'))
    s['name'] = s['method_key'] = 'small2d-%s-%s' % (p, ver)
    tmpl = next(iter(s['impls'].values()))
    imps = {'v4.mul': dict(tmpl, ver='route-' + ver[3:], code=code, desc=desc + '; sbn4::mul as it routes')}
    if p == 'p3':
        imps['v4.u52'] = dict(tmpl, ver='u52-' + ver[3:], code=code, desc=desc + '; the u52 S-tier kernel forced (core::mul_u52)')
    s['impls'] = imps
    s['modes'] = [dict(s['modes'][0], impls=list(imps))]
    json.dump(s, open(S + '%s_%s.json' % (p, ver), 'w'), indent=1)
print('ok')
