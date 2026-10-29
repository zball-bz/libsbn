"""The kladder-v2 W1 spec of a candidate (from v4-1027i's). usage: mkspec.py VER CODE COMMIT TABLES"""
import json, os, sys
ver, code, commit, tables = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
k2 = json.load(open(os.path.join(here, '../2026-10-27_blocked/k2_v4-1027i.json')))
k2['name'] = k2['method_key'] = 'mul2d-kladder-' + ver
desc = ('libsbn v4, branch blocked-2d (%s, code %s): v4-1027i with ratio bands in the unbalanced route (tuning blob '
        'version 13): per 1/16-octave short side of the serial PQ16 rows, bands on the 1/16-octave ratio grid, each the '
        'route by the total or PQ16 chunks of at most 2, 4 or 8 bn (tables %s) on the 2-D schedule kladder-v2'
        % (commit, code, tables))
k2['impls']['v4.mul'].update(ver=ver, code=code, desc=desc)
k2['facts_tool'] = os.path.join(here, 'facts_unbal.sh')   # (v4-1027i's lived in a scratch folder)
json.dump(k2, open(os.path.join(here, 'k2_%s.json' % ver), 'w'), indent=1)
print('ok', ver, code, len(desc))
