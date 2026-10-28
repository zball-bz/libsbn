"""The kladder-v2 W1 spec of a candidate (from v4-1027r's). usage: mkspec.py VER CODE COMMIT TABLES DESC"""
import json, os, sys
ver, code, commit, tables, what = sys.argv[1:6]
here = os.path.dirname(os.path.abspath(__file__))
k2 = json.load(open(os.path.join(here, '../2026-10-27_hull/k2_v4-1027r.json')))
k2['name'] = k2['method_key'] = 'mul2d-kladder-' + ver
desc = 'libsbn v4, branch blocked-more (%s, code %s): %s, tables %s, on the 2-D schedule kladder-v2' % (commit, code, what, tables)
k2['impls']['v4.mul'].update(ver=ver, code=code, desc=desc)
k2['facts_tool'] = os.path.join(here, 'facts_unbal.sh')
json.dump(k2, open(os.path.join(here, 'k2_%s.json' % ver), 'w'), indent=1)
print('ok', ver, code, len(desc))
