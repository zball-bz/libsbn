# usage: offsum.py abtab.tsv: the off-grid probe by ratio band (B / A)
import gzip, math, sys, collections
rows=[l.split('\t') for l in (gzip.open(sys.argv[1], 'rt') if sys.argv[1].endswith('.gz') else open(sys.argv[1])) if not l.startswith('an')]
gm=lambda v: math.exp(sum(map(math.log,v))/len(v))
def band(an,bn):
    k=an/bn
    return '2-4' if k<4 else '4-8' if k<8 else '8-16' if k<16 else '16-33' if k<33 else '33-128'
by=collections.defaultdict(list)
for r in rows:
    an,bn=int(r[0]),int(r[1]); v=1.0 if r[2]=='-1' else float(r[3])/float(r[2])
    by[band(an,bn)].append(v); by['all'].append(v)
print(sys.argv[1], 'shapes', len(rows), 'timed', sum(r[2]!='-1' for r in rows))
for k in ['2-4','4-8','8-16','16-33','33-128','all']:
    v=by[k]; print('  %-6s n %3d geo %.3f max %.3f min %.3f >1.05 %d >1.10 %d'%(k,len(v),gm(v),max(v),min(v),sum(x>1.05 for x in v),sum(x>1.10 for x in v)))
w=sorted(((float(r[3])/float(r[2]),r[0],r[1]) for r in rows if r[2]!='-1'),reverse=True)[:6]
print('  worst',[('%.3f'%a,b,c) for a,b,c in w])
