# Per-function instruction features of a stripped binary (functions from .eh_frame FDEs).
import sys, re, bisect, json, subprocess
B, P = sys.argv[1], sys.argv[2]
fd = sorted(tuple(int(x, 16) for x in l.split()) for l in open(P + '/fdes.txt'))
starts = [a for a, b in fd]
feat = {}
cur = None
proc = subprocess.Popen(['objdump', '-d', '--no-show-raw-insn', B], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
line_re = re.compile(r'^\s*([0-9a-f]+):\t(\S+)\s*(.*)$')
FMA = re.compile(r'^vf(n?m(add|sub)|maddsub|msubadd)\d*(pd|sd)$')
for line in proc.stdout:
    m = line_re.match(line)
    if not m: continue
    addr = int(m.group(1), 16); mn = m.group(2); ops = m.group(3)
    i = bisect.bisect_right(starts, addr) - 1
    if i < 0 or addr >= fd[i][1]: continue
    f = feat.get(i)
    if f is None: f = feat[i] = {'n': 0, 'fma': 0, 'fp': 0, 'imulv': 0, 'ifma': 0, 'zmm': 0, 'refs': set()}
    f['n'] += 1
    if FMA.match(mn): f['fma'] += 1
    elif mn in ('vaddpd', 'vsubpd', 'vmulpd', 'vaddsubpd', 'vdivpd', 'vsqrtpd'): f['fp'] += 1
    if mn in ('vpmadd52luq', 'vpmadd52huq'): f['ifma'] += 1
    elif mn in ('vpmuludq', 'vpmullq', 'vpmuldq', 'vpmulld'): f['imulv'] += 1
    if 'zmm' in ops: f['zmm'] += 1
    for r in re.findall(r'# ([0-9a-f]+)', ops): f['refs'].add(int(r, 16))
out = []
for i, (a, b) in enumerate(fd):
    f = feat.get(i, {'n': 0, 'fma': 0, 'fp': 0, 'imulv': 0, 'ifma': 0, 'zmm': 0, 'refs': set()})
    out.append({'a': a, 'size': b - a, 'n': f['n'], 'fma': f['fma'], 'fp': f['fp'], 'imulv': f['imulv'], 'ifma': f['ifma'], 'zmm': f['zmm'], 'refs': sorted(f['refs'])})
json.dump(out, open(P + '/funcs.json', 'w'))
print(len(out), 'functions')
