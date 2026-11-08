#!/usr/bin/env python3
# (README.md 7) mutations of atan's table levels and the generic vectoring (2026-11-06): each (file, old, new) patched in,
# the library and fp_trig_gate built and run (native), the file restored. Run under both locks on CPUs 2-5.
import subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
F = 'src/core/fp/trig.cpp'
M = [
    ('level 1: mask one bit wide', F, '        Y[W - 1] &= (limb(1) << 54) - 1;', '        Y[W - 1] &= (limb(1) << 55) - 1;'),
    ('level 1: digit one low', F, '        const int d = int(Y[W - 1] >> 54);', '        const int d = int(Y[W - 1] >> 54) - int(Y[W - 1] >> 54 != 0);'),
    ('levels: no borrow correction', F, '        if (!rot(d, Xn, Yn)) [[unlikely]] {', '        if (false) {'),
    ('levels: estimate one high (corrected)', F, '        int d = e >= 255.0 ? 255 : int(e);', '        int d = e >= 254.0 ? 255 : int(e) + 1;'),
    ('levels: estimate one low (corrected)', F, '        int d = e >= 255.0 ? 255 : int(e);\n        limb Xn[W], Yn[W];', '        int d = e >= 1.0 ? (e >= 256.0 ? 254 : int(e) - 1) : 0;\n        limb Xn[W], Yn[W];'),
    ('levels: no upper check', F, '        while (d < 255 && above(Xn, Yn)) [[unlikely]] {', '        while (false) {'),
    ('levels: estimate one low, no upper check', F, [('        int d = e >= 255.0 ? 255 : int(e);\n        limb Xn[W], Yn[W];', '        int d = e >= 1.0 ? (e >= 256.0 ? 254 : int(e) - 1) : 0;\n        limb Xn[W], Yn[W];'), ('        while (d < 255 && above(Xn, Yn)) [[unlikely]] {', '        while (false && above(Xn, Yn)) {')], None),
    ('levels: rp not updated (corrected)', F, '        rp = l == 1 ? rp / (1.0 + cq) : rp * (1.0 - cq);', '        (void)cq;'),
    ('levels: table group order', F, '    return tab::atanlev[l - 1][tab::atanlev_limbs / 4 - 1 - (i >> 2)][d][i & 3];', '    return tab::atanlev[l - 1][i >> 2][d][i & 3];'),
    ('series: target 48 bits short', F, '    static constexpr int Ru = 2 * (R - 1), T = 64 * (W - 1) + 16;', '    static constexpr int Ru = 2 * (R - 1), T = 64 * (W - 1) - 32;'),
    ('series: steps one limb narrower', F, '        return v > W ? W : v;\n    }\n    template <int j>\n    static inline void step(limb *H, const limb *u)', '        return v > W ? W - 1 : (v > 1 ? v - 1 : 1);\n    }\n    template <int j>\n    static inline void step(limb *H, const limb *u)'),
    ('fixdiv: no normalization', F, '    const unsigned z = unsigned(__builtin_clzll(X[W - 1]));', '    const unsigned z = 0;'),
    ('fixdiv: no add-back', F, '            if (c2) [[unlikely]] {\n                n1 += d1', '            if (false) {\n                n1 += d1'),
    ('place: one bit high', F, '    const unsigned r = unsigned(off & 63);\n    for (int64_t j = 0; j < n; ++j) {\n        const uint64_t i = uint64_t(j - q), i1 = i - 1;', '    const unsigned r = unsigned((off + 1) & 63);\n    for (int64_t j = 0; j < n; ++j) {\n        const uint64_t i = uint64_t(j - q), i1 = i - 1;'),
    ('atan |x| >= 1: Y one bit low', F, '        if (sy >= 0) Y[sy >> 6] = limb(1) << (sy & 63);', '        if (sy >= 1) Y[(sy - 1) >> 6] = limb(1) << ((sy - 1) & 63);'),
    ('generic: comparison from one limb lower', F, '        int64_t j = ((bx - i) >> 6) + 1;', '        int64_t j = ((bx - i) >> 6);'),
    ('generic: accepted step adds Y >> (i + 1)', F, '        shr_n(sx, X, n, i), shr_n(sy, Y, n, i);', '        shr_n(sx, X, n, i), shr_n(sy, Y, n, i + 1);'),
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
        r = subprocess.run(['python3', '-B', 'tools/build.py', 'check', '--only', 'fp_trig_gate', '--locks-held'], cwd=root,
                           capture_output=True, text=True, timeout=600)
        line = [l for l in r.stdout.split('\n') if l.startswith('gate ')]
        res.append((name, ('caught: ' if r.returncode else 'SURVIVED: ') + (line[-1] if line else r.stdout[-200:])))
    finally:
        open(p, 'w').write(src)
    print(res[-1], flush=True)
print('\n'.join(f'{a}: {b}' for a, b in res))
