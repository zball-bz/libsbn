#!/usr/bin/env python3
# (README.md 3) mutations of root x^(1/n) (src/plan/fpow.cpp, src/core/fp/format.hpp, 2026-11-06): each (file, old, new)
# patched in (the original kept as <file>.mutate_orig, restored at the next start if a run is killed), the library and
# fp_rootn_gate built, the gate run under 120 s / 24 GB, the file restored. Run under both benchmark locks (taskset -c
# 2-5); never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
P = 'src/plan/fpow.cpp'
F = 'src/core/fp/format.hpp'
GATE = 'fp_rootn_gate'
M = [
    ("exp at the result's grid", P, "    const int64_t g3 = piece_grid(r, fp::exp_top(Wv), r.L2 - 1);", "    const int64_t g3 = piece_grid(r, fp::exp_top(Wv), r.L2);"),
    ("log one limb coarse", P, "g1 = piece_grid(r, tl, -(r.k + 1));", "g1 = piece_grid(r, tl, -(r.k - 1));"),
    ("the operand fitted to k limbs", P, "    run_ctx r{e, tu, bs, k, top - k, k + GUARD, {}, planned, ok_status()};", "    run_ctx r{e, tu, bs, k, top - k, k, {}, planned, ok_status()};"),
    ("the quotient by n - 1", P, "        W[i] = limb(t / n), rem = limb(t % n);", "        W[i] = limb(t / (n - 1)), rem = limb(t % (n - 1));"),
    ("the quotient's sign dropped", P, "    const fx Wv{W, ol.e - (nl - nw), uint64_t(nw) | (ol.ns & fp::sign_bit)};", "    const fx Wv{W, ol.e - (nl - nw), uint64_t(nw)};"),
    ("sqrt / cbrt at the result's grid", P, "    const int64_t g = r.L2 - 1;\n    fxr o{0, 0};\n    if (cube)", "    const int64_t g = r.L2;\n    fxr o{0, 0};\n    if (cube)"),
    ("cbrt for sqrt", P, "    if (cube) ROOT_OK(fp_cbrt_call(", "    if (!cube) ROOT_OK(fp_cbrt_call("),
    ("odd n's sign dropped", P, "    const bool neg = (x.ns & fp::sign_bit) && fp::len(x.ns);", "    const bool neg = false;"),
    ("the copy route one limb short", P, "        out = cut_grid(z, s, top - k, k, neg, false);", "        out = cut_grid(z, s, top - k + 1, k, neg, false);"),
    ("root_top one limb low (x.e > 0)", F, "    if (x.e > 0) return 1 + int64_t(uint64_t(x.e - 1) / n);", "    if (x.e > 0) return int64_t(uint64_t(x.e - 1) / n);"),
    ("root_top one limb low (x.e <= 0)", F, "    return -int64_t(uint64_t(-x.e) / n);\n}", "    return -int64_t(uint64_t(-x.e) / n) - 1;\n}"),
]
for f in {P, F}:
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
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', GATE, '--locks-held', '--build-only'],
                           cwd=root, capture_output=True, text=True)
        if b.returncode:
            res.append((name, 'COMPILE ERROR')); print(res[-1], flush=True); continue
        r = subprocess.run(['sh', '-c', 'ulimit -v 25165824; exec timeout -s KILL 120 build/native/gates/' + GATE],
                           cwd=root, capture_output=True, text=True)
        fails = [l for l in r.stdout.split('\n') if l.startswith('FAIL')]
        tail = (fails[0][:170] if fails else (r.stdout + r.stderr)[-170:].replace('\n', ' | '))
        res.append((name, ('caught' if r.returncode else 'SURVIVED') + f' (exit {r.returncode}): ' + tail))
    finally:
        open(p, 'w').write(src)
        os.remove(p + '.mutate_orig')
    print(res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
