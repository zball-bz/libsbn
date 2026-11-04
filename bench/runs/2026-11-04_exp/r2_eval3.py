import collections, math
def load(f):
    T = collections.defaultdict(dict)
    for l in open(f):
        if l[0].isdigit():
            W,R,m,p,t = l.split(); T[int(W)][(int(R),int(m),int(p))] = float(t)
    return T
def N_of(W, R):
    lf=0; N=1
    while True:
        lf += (N+1).bit_length()-1
        if (N+1)*R+lf >= 64*W+3: return N
        N+=1
def cur(W):
    R = (32 if W <= 11 else 40 if W <= 13 else 48 if W <= 15 else 64 if W <= 22 else 80 if W <= 26 else 64 if W <= 34 else 80 if W <= 41
         else 96 if W <= 52 else 112 if W <= 63 else 128 if W <= 120 else 160 if W <= 152 else 192 if W <= 216 else 256 if W <= 360 else 320)
    m = 4 if W <= 27 else 5 if W <= 33 else 6 if W <= 38 else 5 if W <= 41 else 4 if W <= 49 else 6
    return (R, m, 1 if W >= 39 else 0)
def cand(W):
    R = (24 if W <= 15 else 32 if W <= 18 else 40 if W <= 22 else 48 if W <= 28 else 64 if W <= 60 else 96 if W <= 72 else 112 if W <= 88
         else 128 if W <= 136 else 160 if W <= 168 else 192 if W <= 248 else 256 if W <= 376 else 288 if W <= 392 else 320)
    m = 6 if W <= 18 else 5 if W <= 34 else 6
    return (R, m, 1 if W >= 79 else 0)
for f in ('scan4k2.txt', 'scan2.txt'):
    T = load('/home/dev/bigint/libsbn_v4/build/scratch/rs/' + f)
    for name, g in (('current', cur), ('candidate', cand)):
        rs=[]; worst=(0,0); miss=0
        for W in sorted(T):
            c=g(W); b=min(T[W].values())
            if c not in T[W]: miss+=1; continue
            r=T[W][c]/b; rs.append(r)
            if r>worst[0]: worst=(r,W)
        print(f"{f:12s} {name:9s}: geomean vs per-W best {math.exp(sum(map(math.log,rs))/len(rs)):.4f}, worst {worst[0]:.3f} at W {worst[1]} ({len(rs)} W, {miss} not scanned)")
