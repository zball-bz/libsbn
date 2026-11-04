# (README.md 8) 41-smooth Størmer pairs (x, x + 1), the 13 independent ones with the largest x (rank over Q, greedy)
import heapq, math
from fractions import Fraction
P=[2,3,5,7,11,13,17,19,23,29,31,37,41]
LIM=1<<46
sm=[1]
for p in P:
    out=[]
    for s in sm:
        v=s
        while v<=LIM:
            out.append(v); v*=p
    sm=out
S=set(sm)
pairs=[x for x in sm if x+1 in S and x>=1]
pairs.sort(reverse=True)
def vec(n):
    v=[]
    for p in P:
        e=0
        while n%p==0: n//=p; e+=1
        v.append(e)
    return v
basis=[]; rows=[]
def indep(rows, v):
    M=[list(map(Fraction,r)) for r in rows]+[list(map(Fraction,v))]
    # rank
    m=[r[:] for r in M]; rk=0; cols=len(P)
    for c in range(cols):
        piv=None
        for i in range(rk,len(m)):
            if m[i][c]!=0: piv=i;break
        if piv is None: continue
        m[rk],m[piv]=m[piv],m[rk]
        for i in range(len(m)):
            if i!=rk and m[i][c]!=0:
                f=m[i][c]/m[rk][c]
                m[i]=[a-f*b for a,b in zip(m[i],m[rk])]
        rk+=1
    return rk==len(M)
for x in pairs:
    v=[a-b for a,b in zip(vec(x+1),vec(x))]
    if indep(rows,v):
        rows.append(v); basis.append(x)
    if len(basis)==13: break
print(len(sm),'smooth numbers;',len(pairs),'pairs; the 13:')
for x in basis: print(x, x+1, 'log2(2x+1) = %.1f'%math.log2(2*x+1))
open('log_basis.txt','w').write('\n'.join(str(x) for x in basis)+'\n')
