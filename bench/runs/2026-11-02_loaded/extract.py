#!/usr/bin/env python3
# raw.log (nload's JSON lines under longpin) -> bench/rules/ntt48-loaded-candidates-<date>.json
# usage: extract.py RAW LIBRARY_CODE OUT
import json, sys
raw, code, out = sys.argv[1:4]
classes, plans, skips = {}, {}, {}
for line in open(raw):
    line = line.strip()
    if not line.startswith('{'):
        continue
    d = json.loads(line)
    w, x = str(d['w']), str(d['x'])
    if 'skip' in d:
        skips.setdefault(w, {})[x] = d['skip']
        continue
    classes.setdefault(w, {})[x] = d['ns']
    plans.setdefault(w, {})[x] = d['default_plan']
json.dump({'driver': 'bench/runs/2026-11-02_loaded/nload.cpp', 'library_code': code, 'classes': classes,
           'default_plans': plans, 'skipped': skips}, open(out, 'w'), indent=1, sort_keys=True)
