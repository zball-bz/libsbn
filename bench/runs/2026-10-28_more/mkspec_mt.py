"""The kladder-v2 paired spec of a candidate at a team width: v4.mul (default tables) and v4.service.alt (SBN4_ALT_TUNING).
usage: mkspec_mt.py VER CODE COMMIT TABLES ALT_VER WIDTH DESC ALT_DESC"""
import copy, json, os, sys
ver, code, commit, tables, alt_ver, width, what, alt_what = sys.argv[1:9]
here = os.path.dirname(os.path.abspath(__file__))
k = json.load(open(os.path.join(here, '../2026-10-27_hull/k2_v4-1027r.json')))
k['name'] = k['method_key'] = 'mul2d-kladder-pair-w%s-%s' % (width, ver)
k['modes'] = [{'mode': 'fresh-w%s' % width, 'protocol': 'fresh_operation', 'workers': int(width), 'cpuset': 'w%s' % width,
               'impls': ['v4.service.alt', 'v4.mul']}]
k['driver_cpus_env'] = True
desc = 'libsbn v4, branch blocked-more (%s, code %s): %s, tables %s, on the 2-D schedule kladder-v2' % (commit, code, what, tables)
k['impls']['v4.mul'].update(ver=ver, code=code, desc=desc)
alt = copy.deepcopy(k['impls']['v4.mul'])
alt.update(lib='libsbn/diag', ver=alt_ver, desc=alt_what)
k['impls']['v4.service.alt'] = alt
k['tags'] = ['mul2d-candidate', 'paired']
k['facts_tool'] = os.path.join(here, 'facts_unbal.sh')
out = os.path.join(here, 'k2p_w%s_%s.json' % (width, ver))
json.dump(k, open(out, 'w'), indent=1)
print('ok', out, len(desc), len(alt_what))
