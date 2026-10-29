"""The kladder-v2 W1 spec of a candidate (from v4-1027l's). usage: mkspec.py VER CODE COMMIT TABLES"""
import json, os, sys
ver, code, commit, tables = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
k2 = json.load(open(os.path.join(here, '../2026-10-27_2d/k2_v4-1027l.json')))
k2['name'] = k2['method_key'] = 'mul2d-kladder-' + ver
desc = ('libsbn v4, branch blocked-hull (%s, code %s): serial blocked PQ16 planned from measured costs (tuning blob '
        'version 14: per shape A and F in the blocked loop, the frontier by bn, the cheapest holder by chunk total, the '
        'route by the total by total; at most 11 candidates per call against the route by the total), tables %s, on the '
        '2-D schedule kladder-v2' % (commit, code, tables))
k2['impls']['v4.mul'].update(ver=ver, code=code, desc=desc)
k2['facts_tool'] = os.path.join(here, 'facts_unbal.sh')
json.dump(k2, open(os.path.join(here, 'k2_%s.json' % ver), 'w'), indent=1)
print('ok', ver, code, len(desc))
