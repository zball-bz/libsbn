# K4 A/B by route class: changed (16-bit balanced wide codec, or wide codec with M >= 5) vs unchanged
# (classic 16u, u52, basecase, NTT48, wide B > 16 with M < 5), raw and normalized per process pair.
import json,glob,math,statistics,re,sys
P='/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/k3/'
routes={'mul':[],'sqr':[]};op=None
for l in open(P+'routes.txt'):
    m=re.match(r'(mul|sqr):',l)
    if m: op=m.group(1); continue
    m=re.match(r'\s+(\d+) \.\.\s+(\d*)\s+(.*)',l)
    if m and op: routes[op].append((int(m.group(1)),int(m.group(2)) if m.group(2) else 1<<62,m.group(3)))
def route(op,x):
    t=2*x
    for lo,hi,r in routes[op]:
        if lo<=t<=hi: return r
    return '?'
def changed(r):
    m=re.search(r'ct-(\d+)([ub])-M(\d)',r)
    if not m: return False
    bits,bal,M=int(m.group(1)),m.group(2)=='b',int(m.group(3))
    wide=bits>16 or bal
    return wide and ((bits==16 and bal) or M>=5)
req={}
for l in open(P+'req_all.tsv'):
    p=l.split(); req[p[0]]=(p[1],int(p[2]))
def load(f):
    d={}
    for l in open(f):
        try: r=json.loads(l)
        except: continue
        if r.get('kind')=='sample' and r.get('status')=='ok': d.setdefault(r['case_id'],[]).append(r['ns_per_call'])
    return {k:statistics.median(v) for k,v in d.items()}
a,b=sys.argv[1],sys.argv[2]
A=[load(f) for f in sorted(glob.glob(P+a+'_*.out'),key=lambda s:int(s.split('_')[-1][:-4]))]
B=[load(f) for f in sorted(glob.glob(P+b+'_*.out'),key=lambda s:int(s.split('_')[-1][:-4]))]
g=lambda xs: math.exp(sum(map(math.log,xs))/len(xs)) if xs else float('nan')
print('%s / %s: %d rounds'%(a,b,len(A)))
for op in ('mul','sqr'):
    cases=[(cid,n,route(op,n)) for cid,(o,n) in req.items() if o==op]
    ch=[c for c in cases if changed(c[2])]; un=[c for c in cases if not changed(c[2]) and c[1]>=256]
    per_round=[]
    for ra,rb in zip(A,B):
        rc=g([ra[c[0]]/rb[c[0]] for c in ch]); ru=g([ra[c[0]]/rb[c[0]] for c in un]); per_round.append((rc,ru))
    print(op,'changed %d pts, unchanged %d pts'%(len(ch),len(un)))
    print('   per round changed/unchanged:',' '.join('%.3f/%.3f'%r for r in per_round))
    rc=[r[0] for r in per_round]; ru=[r[1] for r in per_round]
    print('   median over rounds: changed %.3f, unchanged %.3f, changed relative to unchanged %.3f'%(statistics.median(rc),statistics.median(ru),statistics.median([x/y for x,y in per_round])))
    # by shape family among changed points
    fam={}
    for cid,n,r in ch:
        k=re.search(r'ct-\d+[ub]-M\d',r).group(0); fam.setdefault(k,[]).append(cid)
    for k,ids in sorted(fam.items()):
        vals=[g([ra[c]/rb[c] for c in ids])/ru_ for (ra,rb),(_,ru_) in zip(zip(A,B),per_round)]
        print('      %-12s %3d pts: rel. to unchanged, median over rounds %.3f'%(k,len(ids),statistics.median(vals)))
