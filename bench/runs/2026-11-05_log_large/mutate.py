#!/usr/bin/env python3
# (README.md 5) mutations of the planned log: each (file, old, new) patched in, the library and the two log gates built
# and run (native), the file restored; a mutation counts as caught when a gate fails or the build fails on a runtime
# check (compile errors are reported separately: they catch nothing). Run under both locks on CPUs 2-5.
import subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
F = 'src/plan/flog.cpp'
M = [
    ('top chunks: A one unit 2^-64 high', F, '    const limb add[2] = {w, nf};', '    const limb add[2] = {w + 1, nf};'),
    ('chunk applied on the wrong side', F, 'chunk(c, val{ub, un, 0}, 64 * (D + L), terms_for(D, Wd), lneg ? U : V, lneg ? V : U);',
     'chunk(c, val{ub, un, 0}, 64 * (D + L), terms_for(D, Wd), lneg ? V : U, lneg ? U : V);'),
    ('2^c0 one short', F, '        if (cr[0] > 0) shift_up(V, cr[0]);', '        if (cr[0] > 0) shift_up(V, cr[0] - 1);'),
    ('primes\' sum with the wrong sign', F, '            for (int j = 0; j < src.n; ++j) nc[j] = -cr[j];', '            for (int j = 0; j < src.n; ++j) nc[j] = j ? cr[j] : -cr[j];'),
    ('atanh one term short', F, '    const int N = atanh_terms(Wr, Ru);', '    const int N = atanh_terms(Wr, Ru) > 0 ? atanh_terms(Wr, Ru) - 1 : 0;'),
    ('reading without delta^2 / 2', F, '    e2[0] = (e2[0] >> 1) | (e2[1] << 63), e2[1] >>= 1;', '    e2[0] = 0, e2[1] = 0;'),
    ('U - V sign lost', F, '    const bool neg = br;\n    if (neg) negate(dst.p, n);', '    const bool neg = false;\n    if (br) negate(dst.p, n);'),
    ('log1p: 1 + x one limb short', F, '            const int64_t Ly = Wd + 4, nx = fp::len(x.ns);', '            const int64_t Ly = Wd - 2, nx = fp::len(x.ns);'),
    ('near 1 below: carry dropped', F, '            gb[ng] = cy;   // (at B^-q)', '            gb[ng] = 0;   // (at B^-q)'),
    ('tiny log1p: x^2 / 2 sign', 'src/plan/fexp_parts.hpp', 'add_at(X2, 2 * nt, 2 * et, 1, L1p ? !neg : neg);', 'add_at(X2, 2 * nt, 2 * et, 1, neg);'),
    ('tiny log1p: x^3 / 6', 'src/plan/fexp_parts.hpp', 'xp::div1(X6, X6, m6, L1p ? 3 : 6);', 'xp::div1(X6, X6, m6, 6);'),
    ('t one limb coarser', F, '            const int64_t kq = (Dv.e + Dv.n) - (S.e + S.n) + 1 + Wd;', '            const int64_t kq = (Dv.e + Dv.n) - (S.e + S.n) + Wd;'),
    ('e^n on the wrong side', F, '            const status st = epow(c, Wd, nf, tneg ? U : V);', '            const status st = epow(c, Wd, nf, tneg ? V : U);'),
    ('depth one too deep', F, '        D = depth_of(mag, 64 * WT - 62, Wd - 3);', '        D = depth_of(mag, 64 * WT - 62, Wd - 3) + 1;'),
    ('chunk sum one limb off', F, '            fix_add(A, na, Wd - D - L, ub, un, lneg);', '            fix_add(A, na, Wd - D - L + 1, ub, un, lneg);'),
    ('U from y one limb short', F, '        const int64_t ny = fp::len(y.ns), nu = std::min(ny, c.cut);', '        const int64_t ny = fp::len(y.ns), nu = std::min(ny, c.cut - 2);'),
    ('prime powers not cut', F, '                if (cy) P.p[P.n++] = cy;\n                cut_to(P, c.cut);', '                if (cy) P.p[P.n++] = cy;'),
    ('2 atanh(t) at t\'s grid + 1', F, '                const int64_t at = rt.e - nt + Wd;   // t\'s grid in acc\'s units', '                const int64_t at = rt.e - nt + Wd + 1;   // t\'s grid in acc\'s units'),
]
sel = sys.argv[1:]
res = []
for i, (name, f, old, new) in enumerate(M):
    if sel and str(i) not in sel: continue
    p = f'{root}/{f}'
    src = open(p).read()
    if src.count(old) != 1:
        res.append((name, 'pattern not found')); continue
    open(p, 'w').write(src.replace(old, new))
    try:
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'lib', '--locks-held'], cwd=root, capture_output=True, text=True)
        if b.returncode:
            res.append((name, 'COMPILE ERROR')); continue
        out = ''
        caught = False
        for g in ('fp_log_large_gate', 'fp_log_gate'):
            r = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', g, '--locks-held'], cwd=root,
                               capture_output=True, text=True, timeout=600)
            line = [l for l in r.stdout.split('\n') if l.startswith('gate ')]
            out += (line[-1] if line else r.stdout[-200:]) + ' | '
            if r.returncode: caught = True; break
        res.append((name, ('caught: ' if caught else 'SURVIVED: ') + out))
    finally:
        open(p, 'w').write(src)
    print(res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
