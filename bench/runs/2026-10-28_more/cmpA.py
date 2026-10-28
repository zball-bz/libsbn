import json, lzma, sys, math, collections
def load(run):
    d={}
    for l in lzma.open('/home/dev/.local/share/bh/archive/%s.ndjson.xz'%run,'rt'):
        if not l.startswith('{"t":"m"'): continue
        r=json.loads(l); v=r['a']['ver']
        d[(v,tuple(r['x']))]=(r['ns'],r['reps'])
    return d
a=load(sys.argv[1]); b=load(sys.argv[2])
shapes=collections.defaultdict(dict)
for (v,x),(ns,reps) in a.items():
    if v.endswith('-q2') or v.endswith('-q6'):
        base=v.rsplit('-',1)[0]; q=v.rsplit('-',1)[1]
        if (v,x) in b: shapes[base][q]=(ns,b[(v,x)][0],x, max(reps)/min(reps), max(b[(v,x)][1])/min(b[(v,x)][1]))
rat=[]
for s,d in shapes.items():
    if 'q2' in d and 'q6' in d:
        A1=(d['q6'][0]-d['q2'][0])/4; A2=(d['q6'][1]-d['q2'][1])/4
        if A1>0 and A2>0: rat.append((A2/A1,s,A1,A2,d['q6'][3],d['q6'][4],d['q6'][2]))
rat.sort()
r=[x[0] for x in rat]
print('shapes',len(r),'A2/A1 median %.3f p5 %.3f p95 %.3f min %.3f max %.3f'%(r[len(r)//2],r[len(r)//20],r[len(r)*19//20],r[0],r[-1]))
print('|ln| > 0.05:', sum(abs(math.log(x))>0.05 for x in r))
for x in rat[:6]+rat[-6:]: print('%.3f %-28s A1 %7.0f A2 %7.0f spread %.2f %.2f x %s'%x)
