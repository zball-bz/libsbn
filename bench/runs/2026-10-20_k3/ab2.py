# Two arms (file prefixes) of directly alternated driver runs: per x median over rounds, band geomeans.
import json,glob,math,statistics,sys
P='/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/k3/'
req={}
for l in open(P+sys.argv[3]):
    p=l.split(); req[p[0]]=(p[1],int(p[2]))
def load(f):
    d={}
    for l in open(f):
        try: r=json.loads(l)
        except: continue
        if r.get('kind')=='sample' and r.get('status')=='ok': d.setdefault(r['case_id'],[]).append(r['ns_per_call'])
    return {k:statistics.median(v) for k,v in d.items()}
A=[load(f) for f in sorted(glob.glob(P+sys.argv[1]+'_*.out'))]; B=[load(f) for f in sorted(glob.glob(P+sys.argv[2]+'_*.out'))]
g=lambda xs: math.exp(sum(map(math.log,xs))/len(xs)) if xs else float('nan')
bands=[(128,263),(264,1024),(1025,4096),(4097,8192),(8193,16384),(16385,32768),(32769,74368),(74369,131072)]
rows=[]
for cid,(op,n) in req.items():
    va=[r[cid] for r in A if cid in r]; vb=[r[cid] for r in B if cid in r]
    if not va or not vb: continue
    pr=sorted(x/y for x,y in zip(va,vb)); rows.append((op,n,statistics.median(va)/statistics.median(vb),pr))
print('%s / %s, %d+%d rounds'%(sys.argv[1],sys.argv[2],len(A),len(B)))
for op in ('mul','sqr'):
    print(op,' '.join('%d-%d %.3f'%(lo,hi,g([r[2] for r in rows if r[0]==op and lo<=r[1]<=hi])) for lo,hi in bands))
    sel=sorted([r for r in rows if r[0]==op],key=lambda r:r[2])
    print('   lowest ',' '.join('%d:%.3f'%(r[1],r[2]) for r in sel[:8]))
    print('   highest',' '.join('%d:%.3f'%(r[1],r[2]) for r in sel[-8:]))
    print('   all rounds <0.97:',[r[1] for r in sel if r[3][-1]<0.97],' all rounds >1.03:',[r[1] for r in sel if r[3][0]>1.03])
