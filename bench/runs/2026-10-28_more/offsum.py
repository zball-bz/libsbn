import sys, math
for f in sys.argv[1:]:
    rows=[l.split() for l in open(f) if l[0].isdigit()]
    t=[(int(r[0]),int(r[1]),float(r[2]),float(r[3])) for r in rows if float(r[2])>0]
    if not t: print(f,'none'); continue
    rs=[b/a for _,_,a,b in t]
    g=math.exp(sum(map(math.log,rs))/len(rs))
    band=lambda lo,hi:[r for (an,bn,a,b),r in zip(t,rs) if lo<=an/bn<hi]
    out=[]
    for lo,hi in ((2,4),(4,8),(8,16),(16,1e9)):
        b=band(lo,hi)
        out.append('%g-%g: %d %.3f' % (lo,hi,len(b), math.exp(sum(map(math.log,b))/len(b)) if b else float('nan')))
    w=sorted(zip(rs,t))[-3:]; bst=sorted(zip(rs,t))[:3]
    print(f, 'timed %d of %d, geo %.4f, max %.3f, >1.05 %d, <0.95 %d |'%(len(t),len(rows),g,max(rs),sum(r>1.05 for r in rs),sum(r<0.95 for r in rs)), ' '.join(out))
    print('   worst', ['%d:%d %.3f'%(x[1][0],x[1][1],x[0]) for x in w], 'best', ['%d:%d %.3f'%(x[1][0],x[1][1],x[0]) for x in bst])
