import json,math,statistics,sys
S='/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/pin/'
def load(f):
    d={}
    for l in open(f):
        try: r=json.loads(l)
        except: continue
        if r.get('kind')=='sample' and r.get('status')=='ok': d.setdefault(r['case_id'],[]).append(r['ns_per_call'])
    return {k:statistics.median(v) for k,v in d.items()}
def ghz(p):
    v={}
    for l in open(p):
        f=l.strip().split(',')
        if len(f)>2:
            try: v[f[2]]=float(f[0])
            except ValueError: pass
    return v['cycles']/(v['task-clock']*1e6)
req={l.split()[0]:(l.split()[1],int(l.split()[2])) for l in open(S+'req_all.tsv')}
g=lambda xs: math.exp(sum(map(math.log,xs))/len(xs))
sd=lambda xs: 100*statistics.stdev([math.log(x) for x in xs])
tags=sys.argv[1:] or ['none','p50','p48','p46']
base=None
for tag in tags:
    P=[load(S+'%s_%d.out'%(tag,i)) for i in range(1,7)]; G=[ghz(S+'%s_%d.perf'%(tag,i)) for i in range(1,7)]
    temps=[l.split() for l in open(S+tag+'.temps')]
    cs=[c for c in P[0] if all(c in p for p in P)]
    out=[]
    for op in ('mul','sqr'):
        for lo,hi in ((128,32768),(32769,131072)):
            cc=[c for c in cs if req[c][0]==op and lo<=req[c][1]<=hi]
            ref={c:g([p[c] for p in P]) for c in cc}
            out.append(sd([g([p[c]/ref[c] for c in cc]) for p in P]))
    med={c:statistics.median([p[c] for p in P]) for c in cs}
    if base is None: base=med
    sp={op:g([med[c]/base[c] for c in cs if req[c][0]==op and c in base]) for op in ('mul','sqr')}
    print('%-5s GHz %s  spread %.2f%%  Tctl end %s  | process sd mul %.2f%% / %.2f%%  sqr %.2f%% / %.2f%% (n<=32768 / above) | time vs none mul %.3f sqr %.3f'%(
        tag,' '.join('%.3f'%x for x in G),100*(max(G)/min(G)-1),'/'.join(t[2] for t in temps),out[0],out[1],out[2],out[3],sp['mul'],sp['sqr']))
