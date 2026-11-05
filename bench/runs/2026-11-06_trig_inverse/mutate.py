#!/usr/bin/env python3
# (README.md 3) mutations of asin, acos, atan2 above the S tier and atan_wide (src/plan/ftrig.cpp, 2026-11-06): each (old,
# new) patched in (the original kept as <file>.mutate_orig, restored at the next start if a run is killed), the library and
# fp_trig_inverse_gate and fp_trig_large_gate built, the gates run under 120 s / 24 GB each, the file restored. Run under both benchmark locks
# (taskset -c 2-5); never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
F = 'src/plan/ftrig.cpp'
M = [
    ("swap: pi / 2 - the angle dropped", "    if (swap) (void)core::sub_n(o, P2, o, size_t(na));   // pi / 2 - the angle", "    if (swap) (void)0;"),
    ("x < 0: pi - theta as pi / 2 - theta", "        (void)core::add_n(o, o, P2, size_t(na));\n    }\n    return cut_angle", "        (void)0;\n    }\n    return cut_angle"),
    ("swap decided by a > b", "    const bool swap = !zb && (za || mag_gt(bv, av));", "    const bool swap = !zb && (za || mag_gt(av, bv));"),
    ("depth one limb too deep", "        const int64_t D0 = std::max<int64_t>(0, X.e - Y.e - 1);", "        const int64_t D0 = std::max<int64_t>(0, X.e - Y.e);"),
    ("the angle below a unit kept zero at D0 >= Wd - 1", "        if (D0 < Wd) {\n            const bool use_b", "        if (D0 < Wd - 1) {\n            const bool use_b"),
    ("asin: the sign dropped", "inverse_general(r, z, ax, cv, false, neg, L2, k, out);", "inverse_general(r, z, ax, cv, false, false, L2, k, out);"),
    ("acos: x < 0 not reflected", "inverse_general(r, z, cv, ax, neg, false, L2, k, out)", "inverse_general(r, z, cv, ax, false, false, L2, k, out)"),
    ("c: t = 1 - |x| off by the last limb", "    for (int64_t j = 0; j <= F; ++j) t[j] = __builtin_subcll(j == F ? 1 : 0, s[j], br, &br);",
     "    for (int64_t j = 0; j <= F; ++j) t[j] = __builtin_subcll(j == F ? 1 : 0, s[j] + (j == 0), br, &br);"),
    ("c: s = |x| (not 1 + |x|)", "    s[F] = 1;\n    val T{t, F + 1, -F}", "    s[F] = 0;\n    val T{t, F + 1, -F}"),
    ("c: the window one limb short (2 Wd + 3)", "F = std::min<int64_t>(2 * Wd + 4, nx - x.e);", "F = std::min<int64_t>(Wd, nx - x.e);"),
    ("c: the root's precision Wd - 1", "64 * (((g.e + 1) >> 1) - (Wd + 3)) + 2, *c.tu);\n    if (!st.ok()) return st;\n    std::memcpy(cb",
     "64 * (((g.e + 1) >> 1) - (Wd - 1)) + 2, *c.tu);\n    if (!st.ok()) return st;\n    std::memcpy(cb"),
    ("atan2: the tiny path's bound 4 z", "        if (5 * zb >= -64 * L2 + 8) {", "        if (4 * zb >= -64 * L2 + 8) {"),
    ("atan2: q's grid L2 (not L2 - 2)", "const int64_t kq = (V.v.e + V.v.n) - (Uc.e + Uc.n) + 1 - (L2 - 2);", "const int64_t kq = (V.v.e + V.v.n) - (Uc.e + Uc.n) + 1 - (L2 + 1);"),
    ("atan2: the tiny path's sign", "uint64_t(nq) | (yneg ? fp::sign_bit : 0)}, L2, k, 3, false);", "uint64_t(nq)}, L2, k, 3, false);"),
    ("asin: tiny x - x^3 / 6", "fn == int(fp_trig_fn::tan) || fn == int(fp_trig_fn::asin));", "fn == int(fp_trig_fn::tan));"),
    ("wide: X's sign dropped", "    U.neg = U.v.n && (X.ns & fp::sign_bit);", "    U.neg = false;"),
    ("wide: the units' terms as below 2", "rotate_by(r, U, V, val{&u1, 1, 0}, 32, terms_bits(-bitw(nf), Wd), true);", "rotate_by(r, U, V, val{&u1, 1, 0}, 32, terms_bits(-1, Wd), true);"),
    ("wide: the units not added to A", "        A[Wd] = nf;\n", "        A[Wd] = 0;\n"),
    ("wide: the low word not rotated", "        if (u2) rotate_by(r, U, V, val{&u2, 1, 0}, 64, terms_bits(32, Wd), true);", "        (void)u2;"),
    ("atan big: wide's angle subtracted from pi / 2", "    if (big && !wide) {   // o = pi / 2 - o", "    if (big) {   // o = pi / 2 - o"),
    ("hp: the basis's row ignored (speed only)", "    const bool hp = TRIG_WIDE != 2 && (Wd <= tb::pi_limbs || (r.bs && Wd + 1 <= r.bs->v.head->L));",
     "    const bool hp = TRIG_WIDE != 2 && Wd <= tb::pi_limbs;"),
]
for f in {F}:
    bk = f'{root}/{f}.mutate_orig'
    if os.path.exists(bk):
        os.replace(bk, f'{root}/{f}'); print('restored', f, 'from a killed run', flush=True)
sel = sys.argv[1:]
res = []
for i, (name, old, new) in enumerate(M):
    if sel and str(i) not in sel: continue
    p = f'{root}/{F}'
    src = open(p).read()
    if src.count(old) != 1:
        res.append((name, 'pattern not found')); print(res[-1], flush=True); continue
    open(p + '.mutate_orig', 'w').write(src)
    open(p, 'w').write(src.replace(old, new))
    try:
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', 'fp_trig_inverse_gate', '--only', 'fp_trig_large_gate',
                            '--locks-held', '--build-only'],
                           cwd=root, capture_output=True, text=True)
        if b.returncode:
            res.append((name, 'COMPILE ERROR')); print(res[-1], flush=True); continue
        r = subprocess.run(['sh', '-c', 'ulimit -v 25165824; timeout -s KILL 120 build/native/gates/fp_trig_inverse_gate && '
                            'timeout -s KILL 120 build/native/gates/fp_trig_large_gate'],
                           cwd=root, capture_output=True, text=True)
        fails = [l for l in r.stdout.split('\n') if l.startswith('FAIL')]
        tail = (fails[0][:170] if fails else (r.stdout + r.stderr)[-170:].replace('\n', ' | '))
        res.append((name, ('caught' if r.returncode else 'SURVIVED') + f' (exit {r.returncode}): ' + tail))
    finally:
        open(p, 'w').write(src)
        os.remove(p + '.mutate_orig')
    print(res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
