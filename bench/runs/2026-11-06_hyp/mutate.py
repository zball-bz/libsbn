#!/usr/bin/env python3
# (README.md 3) mutations of sinh .. atanh (src/plan/fhyp.cpp, src/core/fp/format.hpp, 2026-11-06): each (file, old, new)
# patched in (the original kept as <file>.mutate_orig, restored at the next start if a run is killed), the library and
# fp_hyp_gate built, the gate run under 120 s / 24 GB, the file restored. Run under both benchmark locks (taskset -c
# 2-5); never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
H = 'src/plan/fhyp.cpp'
F = 'src/core/fp/format.hpp'
M = [
    ("sinh: E - R", H, "    const fx S = addg(r.b[5], E, R, g);", "    const fx S = addg(r.b[5], E, R, g, true);"),
    ("sinh: not halved", H, "    const fx S = addg(r.b[5], E, R, g);\n    return cut_grid(z, S, L2, r.k, neg, true);",
     "    const fx S = addg(r.b[5], E, R, g);\n    return cut_grid(z, S, L2, r.k, neg, false);"),
    ("sinh: the shortcut from e^-s < B^(L2 + 3)", H, "    if (s.e >= 1 && fp::exp_top(ms) <= L2 - 3) {", "    if (s.e >= 1 && fp::exp_top(ms) <= L2 + 3) {"),
    ("sinh: D = E + 2", H, "    const fx D = addn(r.b[1], r.b[2], E, ONE, r.N);", "    const fx D = addn(r.b[1], r.b[2], E, TWO, r.N);"),
    ("cosh: 1 / Y skipped 33 limbs early", H, "    if (fp::exp_top(ms) <= L2 - 3) return cut_grid(z, Y, L2, r.k, false, true);", "    if (fp::exp_top(ms) <= L2 + 30) return cut_grid(z, Y, L2, r.k, false, true);"),
    ("cosh: Y - 1 / Y", H, "    const fx S = addg(r.b[3], Y, of(r.b[2], o), g);", "    const fx S = addg(r.b[3], Y, of(r.b[2], o), g, true);"),
    ("tanh: 2 s not doubled", H, "        t2[i] = (sf.d[i] << 1) | hi;\n        hi = sf.d[i] >> 63;\n    }\n    t2[N] = hi;\n    const fx T2",
     "        t2[i] = sf.d[i] | (hi & 0);\n        hi = 0;\n    }\n    t2[N] = hi;\n    const fx T2"),
    ("tanh: D = E + 1", H, "    const fx D = addn(r.b[3], r.b[4], E, TWO, N);", "    const fx D = addn(r.b[3], r.b[4], E, ONE, N);"),
    ("tanh: the shortcut two limbs early", H, "    if (s.e >= 1 && fp::exp_top(mt) + 1 <= g) {", "    if (s.e >= 1 && fp::exp_top(mt) + 1 <= L2) {"),
    ("asinh s < 1: u to 2 limbs", H, "        u = addn(r.b[1], r.b[2], sf, q, N);", "        u = addn(r.b[1], r.b[2], sf, q, 2);"),
    ("asinh s < 1: d = r", H, "        const fx d = addn(r.b[2], r.b[3], rt, ONE, N);", "        const fx d = rt;"),
    ("asinh s >= 1: u = sqrt(s^2 + 1)", H, "        u = addn(r.b[1], r.b[2], sf, rt, N);", "        u = rt;"),
    ("acosh x < 2: t one limb low", H, "t = fit(r.b[0], fx{x.d, -(n - 2 - i), uint64_t(i + 1)}, N);", "t = fit(r.b[0], fx{x.d, -(n - 1 - i), uint64_t(i + 1)}, N);"),
    ("acosh x >= 2: t = x", H, "        t = fit(r.b[0], addg(r.b[2], xf, ONE, xf.e - N, true), N);", "        t = fit(r.b[0], xf, N);"),
    ("acosh: t + 1 for t + 2", H, "        const fx tp2 = addn(r.b[1], r.b[2], t, TWO, N);", "        const fx tp2 = addn(r.b[1], r.b[2], t, ONE, N);"),
    ("atanh: the all-ones count from 1", H, "    int64_t j = 0;\n    if (s.e == 0)", "    int64_t j = 1;\n    if (s.e == 0)"),
    ("atanh: d's window one limb short", H, "const int64_t N = r.N, n = fp::len(s.ns), M = N + 1;", "const int64_t N = r.N, n = fp::len(s.ns), M = 2;"),
    ("atanh: 2 s not doubled", H, "        s2[i] = (sf.d[i] << 1) | hi;\n        hi = sf.d[i] >> 63;", "        s2[i] = sf.d[i] | (hi & 0);\n        hi = 0;"),
    ("atanh: not halved", H, "    return cut_grid(z, L, r.L2, r.k, neg, true);\n}", "    return cut_grid(z, L, r.L2, r.k, neg, false);\n}"),
    ("fit: the limbs below not zeroed", H, "    for (int64_t i = 0; i < n - m; ++i) dst[i] = 0;\n", "    for (int64_t i = 0; i < n - m; ++i) dst[i] = dst[i] | 1;\n"),
    ("cut_grid: saturation at m > k", H, "    if (m > k + 1) {   // (S's top limb", "    if (m > k) {   // (S's top limb"),
    ("sinh_top: sinh 1 taken as 1", F, "* 1.1752011936438014 * (1 + 0x1p-40) >= 0x1p64", "* 1.0 * (1 + 0x1p-40) >= 0x1p64"),
    ("atanh_top: 0 for |x| >= 1/2", F, "    if (x.e == 0) return t >> 63 ? 1 : 0;", "    if (x.e == 0) return 0;"),
    ("acosh_top: one limb low", F, "    return 1 - (j + 1) / 2;", "    return -(j + 1) / 2;"),
]
for f in {H, F}:
    bk = f'{root}/{f}.mutate_orig'
    if os.path.exists(bk):
        os.replace(bk, f'{root}/{f}'); print('restored', f, 'from a killed run', flush=True)
sel = sys.argv[1:]
res = []
for i, (name, f, old, new) in enumerate(M):
    if sel and str(i) not in sel: continue
    p = f'{root}/{f}'
    src = open(p).read()
    if src.count(old) != 1:
        res.append((name, 'pattern not found')); print(res[-1], flush=True); continue
    open(p + '.mutate_orig', 'w').write(src)
    open(p, 'w').write(src.replace(old, new))
    try:
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', 'fp_hyp_gate', '--locks-held', '--build-only'],
                           cwd=root, capture_output=True, text=True)
        if b.returncode:
            res.append((name, 'COMPILE ERROR')); print(res[-1], flush=True); continue
        r = subprocess.run(['sh', '-c', 'ulimit -v 25165824; exec timeout -s KILL 120 build/native/gates/fp_hyp_gate'],
                           cwd=root, capture_output=True, text=True)
        fails = [l for l in r.stdout.split('\n') if l.startswith('FAIL')]
        tail = (fails[0][:170] if fails else (r.stdout + r.stderr)[-170:].replace('\n', ' | '))
        res.append((name, ('caught' if r.returncode else 'SURVIVED') + f' (exit {r.returncode}): ' + tail))
    finally:
        open(p, 'w').write(src)
        os.remove(p + '.mutate_orig')
    print(res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
