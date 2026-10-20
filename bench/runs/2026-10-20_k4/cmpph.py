import re,sys,math,statistics
P='/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/k3/'
def load(f):
    d={}
    for l in open(P+f):
        m=re.match(r'(\S+)\s+total\s+([\d.]+) us \| fwdB\s+([\d.]+) fwdA\s+([\d.]+) \(xfm\s+([\d.]+)\) pw\s+([\d.]+) inv\s+([\d.]+) emit\s+([\d.]+)',l)
        if m: d[m.group(1)]=list(map(float,m.groups()[1:]))
    return d
a,b=sys.argv[1],sys.argv[2]; n=int(sys.argv[3])
A=[load(f'{a}_{r}.txt') for r in range(1,n+1)]; B=[load(f'{b}_{r}.txt') for r in range(1,n+1)]
med=lambda L,s,k: statistics.median(x[s][k] for x in L)
g=lambda xs: math.exp(sum(map(math.log,xs))/len(xs))
print('%-18s %7s %7s %7s %7s %7s   (new/old; input = fwdA - xfm)'%('shape','total','fwdA','input','emit','pw'))
tot=[];inp=[];em=[]
for s in A[0]:
    t=med(B,s,0)/med(A,s,0); f=med(B,s,2)/med(A,s,2); i=(med(B,s,2)-med(B,s,3))/(med(A,s,2)-med(A,s,3)); e=med(B,s,6)/med(A,s,6); p=med(B,s,4)/med(A,s,4)
    tot.append(t);inp.append(i);em.append(e)
    print('%-18s %7.3f %7.3f %7.3f %7.3f %7.3f'%(s,t,f,i,e,p))
print('geomean total %.3f input %.3f emit %.3f'%(g(tot),g(inp),g(em)))
