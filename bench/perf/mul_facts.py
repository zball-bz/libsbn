#!/usr/bin/env python3
"""bh perfrun facts tool of the product API (spec facts_tool; 2026-10-24): `mul_facts.py DRIVER requests.tsv` runs
the driver's query (no timing) and prints one {"case_id", "facts"} line per v4.mul case from its geometry, the plan
the timed call makes (sbn4::mul_describe of mul_query with the driver's region and the request's team width). bh keeps
the mul fact keys (bh/convert/perf.py FACT_KEYS: algorithm, np, trunk_bits, codec, C, M2, workers): the algorithm as
bh's ids (1 Bailey NTT, 2 Flat NTT, 3 scalar, 4 u52, 5 PQ16 FFT) or by name for the folds. perfrun calls the tool
with the TSV alone, so a campaign points facts_tool at a wrapper that names its driver."""
import json
import subprocess
import sys

KEYS = ('algorithm', 'np', 'trunk_bits', 'codec', 'C', 'M2', 'workers')

driver, tsv = sys.argv[1], sys.argv[2]
out = subprocess.run([driver, '--query', tsv, '600'], capture_output=True, text=True, timeout=900, check=True).stdout
for line in out.splitlines():
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get('kind') != 'query' or r.get('implementation') != 'v4.mul' or r.get('status') != 'ok':
        continue
    g = r.get('geometry') if isinstance(r.get('geometry'), dict) else {}
    print(json.dumps({'case_id': r['case_id'], 'facts': {k: g[k] for k in KEYS if k in g}}))
