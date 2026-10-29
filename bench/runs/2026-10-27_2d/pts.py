# usage: pts.py TUNE.ndjson BN[,BN..]: a tune unbal run's points of one short side, each route / the route by the total
import json,sys,collections
d=collections.defaultdict(dict)
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r.get('t')!='m': continue
    an,bn=r['x']; v=r['a']['ver']
    d[(bn,an)][v]=r['ns']   # last wins (re-timed)
bs=[int(x) for x in sys.argv[2].split(',')]
for b in bs:
    print('bn',b)
    for (bn,an),v in sorted(d.items()):
        if bn!=b or 'whole' not in v: continue
        W=v['whole']; s=' '.join('%s=%.3f'%(k.replace('pq16-',''),v[k]/W) for k in ('pq16-m2','pq16-m4','pq16-m8') if k in v)
        print('  %7d r=%6.2f W=%9.0f %s'%(an,an/bn,W,s))
