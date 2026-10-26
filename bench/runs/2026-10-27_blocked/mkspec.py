"""The kladder-v2 W1 spec of a candidate (from v4-1027d's). usage: mkspec.py VER CODE COMMIT TABLES"""
import json, os, sys
ver, code, commit, tables = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
k2 = json.load(open(os.path.join(here, '../2026-10-27_small/k2_v4-1027d.json')))
k2['name'] = k2['method_key'] = 'mul2d-kladder-' + ver
desc = ('libsbn v4, branch blocked-pq16 (%s, code %s): v4-1027d with the blocked PQ16 chunks on the route\'s direct shape '
        'at their own total, m chosen per shape by the cost model among 2, 4, 8, the serial PQ16 thresholds on the '
        '1/16-octave ratio grid at four short sides per row (tables %s) on the 2-D schedule kladder-v2' % (commit, code, tables))
k2['impls']['v4.mul'].update(ver=ver, code=code, desc=desc)
json.dump(k2, open(os.path.join(here, 'k2_%s.json' % ver), 'w'), indent=1)
print('ok', ver, code)
