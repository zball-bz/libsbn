# Layout spread: drivers drv_s<seed> (same code, shuffled function order), files <pfx>_s<seed>_r<round>.out.
# Per route family and per seed, the geomean over the family's points of time / all-seed mean; prints the
# range over seeds next to the within-seed round-to-round spread.
import json,glob,math,re,statistics,sys,collections
D,pfx,req,routesf=sys.argv[1:5]
routes={'mul':[],'sqr':[]};op=None
for l in open(routesf):
    m=re.match(r'(mul|sqr):',l)
    if m: op=m.group(1); continue
    m=re.match(r'\s+(\d+) \.\.\s+(\d*)\s+(.*)',l)
    if m and op: routes[op].append((int(m.group(1)),int(m.group(2)) if m.group(2) else 1<<62,m.group(3).strip()))
def fam(op,n):
    r=next((r for lo,hi,r in routes[op] if lo<=2*n<=hi),'?')
    m=re.search(r'(fold )?((?:pfa|ct)-\d+[ub]-M\d)',r)
    if m: return m.group(2)
    return r.split()[0] if r!='?' else '?'
cases={}
for l in open(req):
    p=l.split(); cases[p[0]]=(p[1],int(p[2]))
def load(f):
    d={}
    for l in open(f):
        try: r=json.loads(l)
        except ValueError: continue
        if r.get('kind')=='sample' and r.get('status')=='ok': d.setdefault(r['case_id'],[]).append(r['ns_per_call'])
    return {k:statistics.median(v) for k,v in d.items()}
T=collections.defaultdict(dict)   # T[(seed,round)][case]
for f in glob.glob('%s/%s_s*_r*.out'%(D,pfx)):
    m=re.search(r'_s(\d+)_r(\d+)\.out$',f); T[(int(m.group(1)),int(m.group(2)))]=load(f)
seeds=sorted({k[0] for k in T}); rounds=sorted({k[1] for k in T})
g=lambda xs: math.exp(sum(map(math.log,xs))/len(xs))
for op in ('mul','sqr'):
    fams=collections.defaultdict(list)
    for c,(o,n) in cases.items():
        if o==op: fams[fam(op,n)].append(c)
    print('%s: %d seeds x %d rounds; per family: seed factors (geomean over points of seed mean / all-seed mean), range, within-seed round spread'%(op,len(seeds),len(rounds)))
    for f,cs in sorted(fams.items(),key=lambda x:-len(x[1])):
        cs=[c for c in cs if all(c in T[(s,r)] for s in seeds for r in rounds)]
        if not cs: continue
        sm={s:{c:g([T[(s,r)][c] for r in rounds]) for c in cs} for s in seeds}
        allm={c:g([sm[s][c] for s in seeds]) for c in cs}
        fac={s:g([sm[s][c]/allm[c] for c in cs]) for s in seeds}
        # within: per seed, per round family factor vs seed mean
        wr=[g([T[(s,r)][c]/sm[s][c] for c in cs]) for s in seeds for r in rounds]
        print('   %-14s %2d pts  seeds %s  range %.3f  within-seed %.3f..%.3f'%(f,len(cs),' '.join('%.3f'%fac[s] for s in seeds),max(fac.values())/min(fac.values()),min(wr),max(wr)))
