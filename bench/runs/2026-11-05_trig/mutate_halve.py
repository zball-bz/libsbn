#!/usr/bin/env python3
# (README.md 9) mutations of the halved sin, cos, tan and the three-product complex multiplication (src/plan/ftrig.cpp,
# 2026-11-06): each (file, old, new) patched in, the library and fp_trig_large_gate built and run, the file restored.
import subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
F = 'src/plan/ftrig.cpp'
M = [
    ("halve: the angle shifted one bit too many", F, "        const unsigned rb = unsigned(h & 63);", "        const unsigned rb = unsigned((h + 1) & 63);"),
    ("doubling: g <- 2 g - g^2 (no factor 2)", F, "            g[j] = (wj << 1) | hi;\n            hi = wj >> 63;", "            g[j] = wj | (hi & 0);\n            hi = wj >> 63;"),
    ("cos t = g (not 1 - g)", F, "        for (int64_t j = 0; j <= Wh; ++j) dst[j] = __builtin_subcll(j == Wh ? limb(1) : 0, g[j], bw, &bw);\n    };",
     "        for (int64_t j = 0; j <= Wh; ++j) dst[j] = g[j] | limb(bw & 0);\n    };"),
    ("no guard limb", F, "    const int64_t Wh = Wd + (2 * TRIG_HALVE + 63) / 64;", "    const int64_t Wh = Wd;"),
    ("cmul3: k3 not negated", F, "        k3.neg = k3.v.n && !k3.neg;", "        k3.neg = k3.v.n && k3.neg;"),
    ("cmul3: the conjugate ignored", F, "        const sval Sp{S.v, S.neg != back};", "        const sval Sp{S.v, S.neg};\n        (void)back;"),
    ("t >= 1 halved HALVE times only", F, "v[Wd] ? TRIG_HALVE + 1 :", "v[Wd] ? TRIG_HALVE :"),
]
sel = sys.argv[1:]
res = []
for i, (name, f, old, new) in enumerate(M):
    if sel and str(i) not in sel: continue
    p = f'{root}/{f}'
    src = open(p).read()
    pairs = old if new is None else [(old, new)]   # (several replacements: a list of (old, new) and new None)
    if any(src.count(o) != 1 for o, _ in pairs):
        res.append((name, 'pattern not found')); print(res[-1], flush=True); continue
    s2 = src
    for o, n2 in pairs: s2 = s2.replace(o, n2)
    open(p, 'w').write(s2)
    try:
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'lib', '--locks-held'], cwd=root, capture_output=True, text=True)
        if b.returncode:
            res.append((name, 'COMPILE ERROR')); print(res[-1], flush=True); continue
        r = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', 'fp_trig_large_gate', '--locks-held'], cwd=root,
                           capture_output=True, text=True, timeout=600)
        line = [l for l in r.stdout.split('\n') if l.startswith('gate ')]
        res.append((name, ('caught: ' if r.returncode else 'SURVIVED: ') + (line[-1] if line else r.stdout[-200:])))
    finally:
        open(p, 'w').write(src)
    print(res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
