# Compile PQ16's two objects at a commit with that commit's own flags; print section sizes and line counts.
import json, os, subprocess, sys, tarfile, io, re
ROOT = '/home/dev/bigint/libsbn_v4'
P = '/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/size/'
c = sys.argv[1]; do_bank = len(sys.argv) > 2
d = P + c
if not os.path.isdir(d):
    os.makedirs(d)
    data = subprocess.run(['git', '-C', ROOT, 'archive', c, 'src', 'config'], capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(d)
tc = json.load(open(d + '/config/toolchain.json')); src = json.load(open(d + '/config/sources.json'))
base = tc['common_flags'] + tc['cxx_flags'] + tc['groups']['native']['flags']
base = [f for f in base if f not in ('-g', '-Werror')]
def extra(path):
    def walk(x):
        if isinstance(x, dict):
            if x.get('path') == path: return x.get('extra_flags', [])
            for v in x.values():
                r = walk(v)
                if r is not None: return r
        elif isinstance(x, list):
            for v in x:
                r = walk(v)
                if r is not None: return r
    return walk(src) or []
def sections(obj):
    out = subprocess.run(['size', '-A', obj], capture_output=True, text=True).stdout
    s = {'text': 0, 'rodata': 0, 'data': 0}
    for l in out.splitlines():
        p = l.split()
        if len(p) >= 2 and p[1].isdigit():
            if p[0].startswith('.text'): s['text'] += int(p[1])
            elif p[0].startswith('.rodata'): s['rodata'] += int(p[1])
            elif p[0].startswith('.data'): s['data'] += int(p[1])
    return s
res = {'commit': c}
for path, key in (('src/core/pq16.cpp', 'unit'), ('src/core/pq16/root_bank.cpp', 'bank')):
    if key == 'bank' and not do_bank: continue
    obj = d + '/' + key + '.o'
    subprocess.run(['clang++'] + base + extra(path) + ['-c', d + '/' + path, '-o', obj], cwd=d, check=True)
    res[key] = sections(obj)
lines = 0
for root, _, files in os.walk(d + '/src/core/pq16'):
    for f in files: lines += sum(1 for _ in open(os.path.join(root, f)))
res['lines'] = lines + sum(1 for _ in open(d + '/src/core/pq16.cpp'))
res['gen_lines'] = sum(sum(1 for _ in open(d + '/src/gen/' + f)) for f in os.listdir(d + '/src/gen') if f.startswith('pq16'))
print(json.dumps(res))
