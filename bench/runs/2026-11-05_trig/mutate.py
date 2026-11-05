#!/usr/bin/env python3
# (README.md 5) mutations of the trig S kernel: each (file, old, new) patched in, the library and fp_trig_gate built and
# run (native), the file restored. Run under both locks on CPUs 2-5.
import subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
F = 'src/core/fp/trig.cpp'
P = 'src/core/fp/exp_parts.hpp'
M = [
    ('fold: quadrant not advanced', F, '        r.a = int((qlow + 1) & 3);', '        r.a = int(qlow & 3);'),
    ('sin quadrant sign at a = 0', F, '        neg = a == 0 ? s : a == 1 ? false : a == 2 ? !s : true;', '        neg = a == 0 ? !s : a == 1 ? false : a == 2 ? !s : true;'),
    ('generic: no half angle', F, '    shr1(th, v, W);   // (floor: the half\'s last bit dropped, < 1 unit)\n    uint64_t used[USED_WORDS] = {};', '    std::memcpy(th, v, size_t(W) * 8);\n    uint64_t used[USED_WORDS] = {};'),
    ('rotation cross-term sign', F, '        x[j] = __builtin_subcll(x[j], ys, bx, &bx);', '        x[j] = __builtin_addcll(x[j], ys, bx, &bx);'),
    ('1 - cos series ratio', F, '                           [](int j) { return limb(2 * j + 3) * limb(2 * j + 4); });', '                           [](int j) { return limb(2 * j + 2) * limb(2 * j + 3); });'),
    ('series_rect2 not alternating', P, '        d *= mu;\n        if constexpr (Alt) negate_window(T + lo, Wb + 2);\n        int64_t at = W;\n        u128 acc = d;', '        d *= mu;\n        int64_t at = W;\n        u128 acc = d;'),
    ('tan series one term short', F, '        while ((2 * n + 3) * (R - 1) < 64 * W + 4) ++n;\n        return n;\n    }();\n    static_assert(N <= tab::tanc_count', '        while ((2 * n + 3) * (R - 1) < 64 * W + 4) ++n;\n        return n > 1 ? n - 1 : n;\n    }();\n    static_assert(N <= tab::tanc_count'),
    ('atan series sign', F, '        (void)core::sub_n(H + (W - wj), tab::inv_odd[j] + (tab::loglev_limbs - wj), q, size_t(wj));', '        (void)core::add_n(H + (W - wj), tab::inv_odd[j] + (tab::loglev_limbs - wj), q, size_t(wj));'),
    ('angle: swap not undone', F, '    if (swap) {\n        limb *P2 = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));\n        pi_mul(P2, W, 2);\n        (void)core::sub_n(out, P2, out, size_t(W + 1));\n    }', '    (void)swap;'),
    ('atan2: x < 0 not mapped', F, '    if (fp::len(x.ns) && (x.ns & fp::sign_bit)) {\n        limb *P = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));\n        pi_mul(P, W, 4);', '    if (false) {\n        limb *P = static_cast<limb *>(__builtin_alloca(size_t(W + 1) * 8));\n        pi_mul(P, W, 4);'),
    ('1 - x^2 absolute instead of relative', F, '    const int64_t gtop = A.e + Bp.e, lg = 64 * (gtop - (W + 4)) + 2;', '    const int64_t gtop = A.e + Bp.e, lg = 64 * (0 - (W + 4)) + 2;'),
    ('tan near a pole: v short', F, '        W = (1 - L2) + 2 * lz + 2;', '        W = (1 - L2) + lz;'),
    ('fixed: no creep steps', F, '    for (int e = 0; e < 2; ++e) extra += int(step(arow(R, W)) & 1);   // (the floored entries\' creep)\n    SBN4_CHECKED', '    SBN4_CHECKED'),
    ('generic sin_cos: depth halved', F, 'void sin_cos_v(const limb *v, int64_t W, limb *sv, limb *cv) noexcept {\n    const int R = depth_of(W);', 'void sin_cos_v(const limb *v, int64_t W, limb *sv, limb *cv) noexcept {\n    const int R = depth_of(W) / 2;'),
    ('reduce: pi/2 one unit low', F, '    PI2[WR] = shl1(PI2, p4, WR);', '    PI2[WR] = shl1(PI2, p4, WR);\n    PI2[0] -= 4;'),
]
sel = sys.argv[1:]
res = []
for i, (name, f, old, new) in enumerate(M):
    if sel and str(i) not in sel: continue
    p = f'{root}/{f}'
    src = open(p).read()
    if src.count(old) != 1:
        res.append((name, 'pattern not found')); print(res[-1], flush=True); continue
    open(p, 'w').write(src.replace(old, new))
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
