#!/usr/bin/env python3
# (README.md 4) mutations of the trig basis (src/plan/ftrig.cpp, src/series/trig_basis.cpp, 2026-11-06): each (file, old,
# new) patched in, the library and fp_trig_basis_gate built and run, the file restored. Run under both benchmark locks
# (taskset -c 2-5).
import subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
F = 'src/plan/ftrig.cpp'
S = 'src/series/trig_basis.cpp'
M = [
    ("fold: a not advanced", F, "            flip = true;\n            a = (a + 1) & 3;", "            flip = true;\n            a = a & 3;"),
    ("finish: sin's sign at a = 0 ignores the fold", F, "        neg = (a == 0 ? flip : a == 2 ? !flip : a == 3) != xneg;",
     "        neg = (a == 0 ? false : a == 2 ? !flip : a == 3) != xneg;"),
    ("finish: cos's sign at a = 1 ignores the fold", F, "        neg = a == 1 ? !flip : a == 3 ? flip : a == 2;", "        neg = a == 1 ? true : a == 3 ? flip : a == 2;"),
    ("finish: tan's sign ignores the fold", F, "xneg != (odd != flip), out);", "xneg != odd, out);"),
    ("finish: sin r's sign ignored", F, "pr.neg = pr.v.n && (Ur.neg != sneg);", "pr.neg = pr.v.n && Ur.neg;"),
    ("start: i^c_0 without the swap", F, "        if (q0 & 1) std::swap(Ur, Ui);", "        if (q0 & 0) std::swap(Ur, Ui);"),
    ("start: i^c_0's real sign at q0 3", F, "        if (q0 == 1 || q0 == 2) Ur.neg = Ur.v.n && !Ur.neg;", "        if (q0 == 1 || q0 == 3) Ur.neg = Ur.v.n && !Ur.neg;"),
    ("burst: r < 0 rotated forward", F, "    eit(r, acc, Wd, Ur, Ui, Dn, sr, cr, true, rneg);", "    eit(r, acc, Wd, Ur, Ui, Dn, sr, cr, true, false);"),
    ("N = Ar^2 - Ai^2", F, "    if (Nv) {\n        b2.neg = false;", "    if (Nv) {\n        b2.neg = b2.neg;"),
    ("A^2's imaginary part not doubled", F, "    sadd(c, Sr, a2, b2);\n    shift_up(ab.v, 1);", "    sadd(c, Sr, a2, b2);\n    shift_up(ab.v, 0);"),
    ("gauss power: the conjugate's b not negated", F, "b = cc[j] < 0 ? -int64_t(B.gb[j]) : int64_t(B.gb[j]);", "b = int64_t(B.gb[j]);"),
    ("gauss power: the word pair's imaginary part", F, "ni = __int128(fr) * b + __int128(fi) * a;", "ni = __int128(fr) * b - __int128(fi) * a;"),
    ("gauss power: no squaring", F, "        if (!one) {   // A <- A^2", "        if (false) {   // A <- A^2"),
    ("smul_word: the word's sign", F, "dst.neg = a.neg != (w < 0);", "dst.neg = a.neg;"),
    ("atan: the vector rotated by A^2 (not its conjugate)", F, "        gauss_square(r, Ar, Ai, Sr, Si, nullptr, true);", "        gauss_square(r, Ar, Ai, Sr, Si, nullptr, false);"),
    ("atan: i^-c_0 without the swap", F, "        if (q0 & 1) std::swap(Wr, Wi);", "        if (q0 & 0) std::swap(Wr, Wi);"),
    ("atan: sum c_j theta_j subtracted", F, "        for (int j = 0; j < int(B.v.head->n); ++j) nc[j] = -cc[j];", "        for (int j = 0; j < int(B.v.head->n); ++j) nc[j] = cc[j];"),
    ("atan: the depth one limb too deep", F, "    while (D < WTB - 3 && !rho[WTB - 1 - D]) ++D;", "    while (D < WTB - 3 && !rho[WTB - 1 - D]) ++D;\n    ++D;"),
    ("atan: no step up at 3/4", F, "    if (D > 0 && (rho[WTB - 1 - D] >> 62) == 3) --D;", ""),
    ("atan: the top word's sign", F, "        atan_top(r, U, V, A, Wd, 0, limb(w), rneg);", "        atan_top(r, U, V, A, Wd, 0, limb(w), !rneg);"),
    ("half_pi: the row past its limbs", F, "r.bs && WR + 1 <= r.bs->v.head->L) {", "r.bs && WR <= r.bs->v.head->L + 1) {"),
    ("half_pi: the row one limb low", F, "        std::memcpy(P2, r.bs->v.logs + (L - WR), size_t(WR + 1) * 8);", "        std::memcpy(P2, r.bs->v.logs + (L - WR - 1), size_t(WR + 1) * 8);"),
    ("angle: 2 atan's low bit", F, "    for (int64_t i = 0; i <= L; ++i) out[i] = (o[i + 1] << 1) | (o[i] >> 63);", "    for (int64_t i = 0; i <= L; ++i) out[i] = (o[i + 1] << 1);"),
    ("build: a and b swapped", S, "                S.N[m] = c, S.a[m] = uint32_t(s), S.b[m] = b;", "                S.N[m] = c, S.a[m] = b, S.b[m] = uint32_t(s);"),
    ("open: the norms' residue unchecked", F, "if (w[j] <= w[j - 1] || (w[j] & 3) != 1 || w[j] >= (uint64_t(1) << 20)) return bad;",
     "if (w[j] <= w[j - 1] || w[j] >= (uint64_t(1) << 20)) return bad;"),
    ("query: needed without the products past a failed division", F,
     "        if ((short_room || !r.ok()) && !needs(t, mul_limits{0, lim.threads}, tu, S, rule, bytes).ok()) bytes = 0;", ""),
    ("run: the basis below B^-1 (equivalent: a speed choice)", F, "    const bool use_b = bs && x.e >= 0 &&", "    const bool use_b = bs && x.e >= -1 &&"),
    ("fold off (no level accepted: r = v up to pi / 2, the units limb dropped)", F, "        if (cmp > 0) {\n            (void)core::sub_n(v, P2, v, size_t(Wd + 1));",
     "        if (cmp > 9) {\n            (void)core::sub_n(v, P2, v, size_t(Wd + 1));"),
]
import os
for f in {F, S}:   # (a run killed mid-mutation left its original here: restore it first)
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
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'lib', '--locks-held'], cwd=root, capture_output=True, text=True)
        if b.returncode:
            res.append((name, 'COMPILE ERROR')); print(res[-1], flush=True); continue
        b = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', 'fp_trig_basis_gate', '--locks-held', '--build-only'],
                           cwd=root, capture_output=True, text=True)
        # the gate itself under a hard limit (a mutant may loop or take memory): 120 s, 24 GB of address space
        r = subprocess.run(['sh', '-c', 'ulimit -v 25165824; exec timeout -s KILL 120 build/native/gates/fp_trig_basis_gate'],
                           cwd=root, capture_output=True, text=True)
        fails = [l for l in r.stdout.split('\n') if l.startswith('FAIL')]
        tail = (fails[0][:160] if fails else (r.stdout + r.stderr)[-160:].replace('\n', ' | '))
        res.append((name, ('caught' if r.returncode else 'SURVIVED') + f' (exit {r.returncode}): ' + tail))
    finally:
        open(p, 'w').write(src)
        os.remove(p + '.mutate_orig')
    print(res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
