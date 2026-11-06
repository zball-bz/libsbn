#!/usr/bin/env python3
# (README.md 3) mutations of pow x^y (src/plan/fpow.cpp, src/core/fp/format.hpp, 2026-11-06): each (file, old, new)
# patched in (the original kept as <file>.mutate_orig, restored at the next start if a run is killed), the library and
# fp_rootn_gate built, the gate run under 120 s / 24 GB, the file restored. Run under both benchmark locks (taskset -c
# 2-5); never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
P = 'src/plan/fpow.cpp'
F = 'src/core/fp/format.hpp'
GATE = 'fp_pow_gate'
M = [
    ("powering: products to k + 2 limbs", P, "constexpr int64_t PG = 3;", "constexpr int64_t PG = 2;"),
    ("powering: the multiply step skipped", P, "        if (m >> i & 1) {\n            Q = mul_n(", "        if (false && (m >> i & 1)) {\n            Q = mul_n("),
    ("powering: no inverse for y < 0", P, "    if (!inverse) return cut_grid(z, P, r.L2, r.k, neg, false);", "    if (!inverse || m > 0) return cut_grid(z, P, r.L2, r.k, neg, false);"),
    ("exp_log: log without ye's limbs", P, "    const int64_t KL = r.k + 2 + ye, M = r.k + 3;", "    const int64_t KL = r.k + 2 + 0 * ye, M = r.k + 3;"),
    ("exp_log: the product to k + 1 limbs", P, "    const int64_t KL = r.k + 2 + ye, M = r.k + 3;", "    const int64_t KL = r.k + 2 + ye, M = r.k + 1;"),
    ("exp_log: x fitted to k + 1 limbs", P, "    const fx sf = fit(b[0], s, KL);", "    const fx sf = fit(b[0], s, r.k + 1);"),
    ("pow_top: no + 1", F, "    return int64_t(f) + 1;\n}\ninline int64_t pow_need", "    return int64_t(f);\n}\ninline int64_t pow_need"),
    ("pow_top: x < 1 taken as log > 0", F, "        aneg = true;\n    } else {", "        aneg = false;\n    } else {"),
    ("pow_top: the series bound for d < 0 as d > 0", F, "        const double fl = neg ? 1 + ul / 2 : 1 - uh / 2,", "        const double fl = 1 - uh / 2,"),
    ("pow_top: |w| < 2^-59 cut at 2^-1", F, "    if (ew + std::ilogb(wh) < -60) return 1;", "    if (ew + std::ilogb(wh) < -1) return 1;"),
    ("pow_y_odd: always odd", F, "constexpr bool pow_y_odd(const fx &y) noexcept { return y.e == len(y.ns) && (y.d[0] & 1); }", "constexpr bool pow_y_odd(const fx &y) noexcept { return y.e == len(y.ns); }"),
    ("x = 1 shortcut for any one-limb x", P, "    if (fp::len(s.ns) == 1 && s.e == 1 && s.d[0] == 1) {", "    if (fp::len(s.ns) == 1 && s.e == 1) {"),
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
