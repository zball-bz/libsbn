import json,glob,math,statistics,sys
P='/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/pmu/'
req={}
for l in open(P+'req_n.tsv'):
    p=l.split(); req[p[0]]=(p[1],int(p[2]))
def load(f):
    d={}
    for l in open(f):
        try: r=json.loads(l)
        except: continue
        if r.get('kind')=='sample' and r.get('status')=='ok': d.setdefault(r['case_id'],[]).append(r['ns_per_call'])
    return {k:statistics.median(v) for k,v in d.items()}
tag=sys.argv[1] if len(sys.argv)>1 else 'alt'
runs={b:[load(f) for f in sorted(glob.glob(P+f'{tag}_{b}_*.out'))] for b in ('n','o')}
print('%-5s %7s  %10s %10s  %6s  %s'%('op','n','n med','o med','o/n','per-round o/n'))
for cid,(op,n) in sorted(req.items(),key=lambda x:(x[1][0],x[1][1])):
    vn=[r[cid] for r in runs['n'] if cid in r]; vo=[r[cid] for r in runs['o'] if cid in r]
    pr=[o/nn for o,nn in zip(vo,vn)]
    print('%-5s %7d  %10.0f %10.0f  %6.3f  %s'%(op,n,statistics.median(vn),statistics.median(vo),statistics.median(vo)/statistics.median(vn),' '.join('%.3f'%x for x in pr)))
