#!/usr/bin/env python3
# (README.md 8) mutations of the planned sin, cos, tan, atan (src/plan/ftrig.cpp, 2026-11-06): each (file, old, new) patched
# in, the library and fp_trig_large_gate built and run (native), the file restored. Run under both locks on CPUs 2-5.
import subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
F = 'src/plan/ftrig.cpp'
M = [
    ("leaf: the real part's sign not flipped", F, "        rneg = nr ? !ineg : false;", "        rneg = nr ? ineg : false;"),
    ("node: i^2 not negated", F, "        Pr.neg = !Pr.neg, Pi.neg = !Pi.neg;\n", "\n"),
    ("node: i^1 without the swap", F, "        std::swap(br, bi);\n        br->neg = !br->neg;", "        br->neg = !br->neg;"),
    ("chunk: C = D - Tr", F, "    sadd(c, C, sval{D, false}, Tr);", "    Tr.neg = !Tr.neg;\n    sadd(c, C, sval{D, false}, Tr);"),
    ("cmul: conj ignored", F, "    if (!back) b2.neg = !b2.neg;   // real: Ur C -+ Ui S\n    else e.neg = !e.neg;           // imaginary: Ui C +- Ur S",
     "    b2.neg = !b2.neg;\n    (void)back;"),
    ("burst: the units not folded", F, "                ui |= nf << w;\n                apply(", "                apply("),
    ("rest: cos r = 1 - u G1 (not halved)", F, "        p[j] = (w >> 1) | hb;", "        p[j] = w | (hb & 0);"),
    ("reduce: no corrections", F, "    for (int it = 0; it < 8; ++it) {\n        bool ge = false;", "    for (int it = 0; it < 0; ++it) {\n        bool ge = false;"),
    ("pi / 2 computed: not doubled", F, "        P2[i] = (o[i] << 1) | hb;\n        hb = o[i] >> 63;\n    }\n    return ok_status();",
     "        P2[i] = o[i] | (hb & 0);\n        hb = o[i] >> 63;\n    }\n    return ok_status();"),
    ("atan: reading floored, not rounded", F, "    fix_add(d, F + 1, 1, &half, 1, false);", "    (void)half;"),
    ("atan: rotation the wrong way for V < 0", F, "            rotate(val{ub, un, 0}, 64 * (D + L), terms_for(D, Wd), !qneg);",
     "            rotate(val{ub, un, 0}, 64 * (D + L), terms_for(D, Wd), true);"),
    ("atan: |x| >= 1 without pi / 2 minus", F, "        (void)core::sub_n(o, P2, o, size_t(Wd + 1));\n        o[Wd + 1] = 0;", "        o[Wd + 1] = 0;"),
    ("tiny: sin's x^3 / 3", F, "fn == int(fp_trig_fn::sin) ? 6 : 3", "fn == int(fp_trig_fn::sin) ? 3 : 3"),
    ("tan: no pole limbs", F, "(fn == int(fp_trig_fn::tan) && lz ? 2 * lz + 2 : 0)", "(fn == int(fp_trig_fn::tan) && lz ? 0 : 0)"),
    ("series: atan's terms one short", F, "    while (double(2 * N + 3) * double(Ru) / 2 < 64.0 * double(W - 1) + 16) ++N;\n    return N;",
     "    while (double(2 * N + 3) * double(Ru) / 2 < 64.0 * double(W - 1) + 16) ++N;\n    return N > 0 ? N - 1 : N;"),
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
