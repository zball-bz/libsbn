import math
P='/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/k3/'
def load(f): return {l.split()[0]:float(l.split()[4]) for l in open(P+f) if 'emit' in l}
o=[load(f'eo_{r}.txt') for r in (1,2)]; n=[load(f'en_{r}.txt') for r in (1,2)]
g=lambda xs: math.exp(sum(map(math.log,xs))/len(xs))
rs={s:min(x[s] for x in n)/min(x[s] for x in o) for s in o[0]}
for M in ('M1','M3','M5','M7'):
    sel={s:r for s,r in rs.items() if s.startswith('ct-16b-'+M+'-')}
    print(M,'geo %.3f'%g(list(sel.values())),' '.join('%s:%.3f'%(s.split('-')[-1],r) for s,r in sel.items()))
print('classic (unchanged):',' '.join('%s:%.3f'%(s.split('-')[-1],r) for s,r in rs.items() if s.startswith('pfa')))
print('new ns per 64 digits, 16b M1:',' '.join('%s:%.2f'%(s.split('-')[-1],min(x[s] for x in n)) for s in o[0] if s.startswith('ct-16b-M1-')))
