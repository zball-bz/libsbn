#!/usr/bin/env python3
# (README.md) mutations against the axioms gate (tests/gate/cxx_axioms_gate.cpp, tests/support/axioms.hpp)
# 2026-11-06:
# each (file, old, new, gate) patched in (the original kept as <file>.mutate_orig, restored at the next start if a run
# is killed), the library and the gate built, the gate run under 120 s / 24 GB, the file restored. Run under both
# benchmark locks (taskset -c 2-5); never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
E = 'src/ball/elem.cpp'
L = 'src/ball/ball.hpp'
X = 'src/cxx/ball.cpp'
G = 'cxx_axioms_gate'
M = [
    ("estimate: the radius through a clamped double", E,
     "        const double lr = (grow && r.e > -30 ? std::log2(std::expm1(mag_get_d(r))) : mag_log2(r)) + ld;",
     "        const double rd = mag_get_d(r), lr = std::log2(grow ? std::expm1(rd) : rd) + ld;", G),
    ("ball: add of exact inputs claims exact", L, "    if (rz) return plan{leps, exact ? mag_zero() : mag_pow2(leps), how};",
     "    if (rz) return plan{leps, mag_zero(), how};", G),
    ("ball: mul of exact inputs claims exact (inline)", L,
     "            return plan{leps, fp::mul_exact(a.m, b.m, leps) ? mag_zero() : pow2_in(leps), run};",
     "            return plan{leps, mag_zero(), run};", G),
    ("ball: div of exact inputs claims exact (inline)", L,
     "            const int64_t leps = pick(tq, clamp_prec(p), no_top, 2);\n            return plan{leps, pow2_in(leps), run};",
     "            const int64_t leps = pick(tq, clamp_prec(p), no_top, 2);\n            return plan{leps, mag_zero(), run};", G),
    ("ball: sqrt of an exact input claims exact (inline)", L,
     "            const int64_t leps = pick(tb, clamp_prec(p), no_top, 2);\n            return plan{leps, pow2_in(leps), run};",
     "            const int64_t leps = pick(tb, clamp_prec(p), no_top, 2);\n            return plan{leps, mag_zero(), run};", G),
    ("ball: add's propagated radius halved", L,
     "    return plan{leps, A::get(A::sum(A::of(a.r), A::of(br), exact ? A::zero() : A::pow2(leps), A::zero())), how};",
     "    return plan{leps, mag_mul_2exp(A::get(A::sum(A::of(a.r), A::of(br), exact ? A::zero() : A::pow2(leps), A::zero())), -1), how};", G),
    ("ball: sign of an overlapping ball", L, "    if (detail::abs_cmp_mag(a.m, a.r) <= 0) return tri::unknown;\n    return detail::is_neg",
     "    return detail::is_neg", G),
    ("cxx: mul_2exp drops the sign", X, "    dst->ns = nn | (am->ns & sign_bit);", "    dst->ns = nn;", G),
    ("cxx: mul_2exp one bit short", X, "    const int64_t q = e >> 6, s = e & 63;", "    const int64_t q = (e - 1) >> 6, s = (e - 1) & 63;", G),
]
for f in {E, L, X}:
    bk = f'{root}/{f}.mutate_orig'
    if os.path.exists(bk):
        os.replace(bk, f'{root}/{f}'); print('restored', f, 'from a killed run', flush=True)
sel = sys.argv[1:]
res = []
for i, (name, f, old, new, gate) in enumerate(M):
    if sel and str(i) not in sel: continue
    p = f'{root}/{f}'
    src = open(p).read()
    if src.count(old) != 1:
        res.append((name, 'pattern not found')); print(res[-1], flush=True); continue
    open(p + '.mutate_orig', 'w').write(src)
    open(p, 'w').write(src.replace(old, new))
    try:
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', gate, '--locks-held', '--build-only'],
                           cwd=root, capture_output=True, text=True)
        if b.returncode:
            res.append((name, 'COMPILE ERROR')); print(res[-1], flush=True); continue
        r = subprocess.run(['sh', '-c', 'ulimit -v 25165824; exec timeout -s KILL 120 build/native/gates/' + gate],
                           cwd=root, capture_output=True, text=True)
        fails = [l for l in r.stdout.split('\n') if l.startswith('FAIL')]
        tail = (fails[0][:170] if fails else (r.stdout + r.stderr)[-170:].replace('\n', ' | '))
        res.append((name, ('caught' if r.returncode else 'SURVIVED') + f' (exit {r.returncode}): ' + tail))
    finally:
        open(p, 'w').write(src)
        os.remove(p + '.mutate_orig')
    print(res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
