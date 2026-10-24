import collections, glob, json, lzma, os, statistics as st, sys
arch = os.path.expanduser('~/.local/share/bh/archive')
for run, flagged in [(a.split(':')[0], set(map(int, a.split(':')[1].split(',')))) if ':' in a else (a, set()) for a in sys.argv[1:]]:
    path = (glob.glob(f'{arch}/{run}*.ndjson.xz') + glob.glob(f'{arch}/{run}*.ndjson'))[0]
    op = lzma.open if path.endswith('.xz') else open
    vals = collections.defaultdict(dict)
    proc = 0
    with op(path, 'rt') as f:
        for line in f:
            if not line.startswith('{'): continue
            r = json.loads(line)
            if r.get('t') == 'hdr': proc = r.get('proc', proc)
            if r.get('t') == 'm' and 'ns' in r:
                vals[(r['a']['op'], r['x'][0])][proc] = r['ns']
    dev = collections.defaultdict(list)
    for k, pv in vals.items():
        if len(pv) < 3: continue
        m = st.median(pv.values())
        for p, v in pv.items(): dev[p].append(v / m)
    allf = [x for p, xs in dev.items() if p in flagged for x in xs]
    allu = [x for p, xs in dev.items() if p not in flagged for x in xs]
    q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else float('nan')
    print(run[:8], 'flagged procs', sorted(flagged), 'n', len(allf), 'p10/p50/p90', [round(q(allf, f), 4) for f in (.1, .5, .9)],
          '| others n', len(allu), [round(q(allu, f), 4) for f in (.1, .5, .9)])
    for p in sorted(flagged):
        xs = dev[p]; print('   p%d' % p, 'n', len(xs), 'p50', round(q(xs, .5), 4), 'p90', round(q(xs, .9), 4), 'max', round(max(xs), 4))
