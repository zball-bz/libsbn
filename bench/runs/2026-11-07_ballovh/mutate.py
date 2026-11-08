#!/usr/bin/env python3
# (README.md) mutations of the ball functions' fixed-cost paths (src/ball/elem.cpp, 2026-11-07)
# 2026-11-06:
# each (file, old, new, gate) patched in (the original kept as <file>.mutate_orig, restored at the next start if a run
# is killed), the library and the gate built, the gate run under 120 s / 24 GB, the file restored. Run under both
# benchmark locks (taskset -c 2-5); never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
E = 'src/ball/elem.cpp'
G = 'ball_elem_gate'
A = 'cxx_axioms_gate'
M = [
    ("|f(m)| read without cosh", E, "f == fn::sinh || f == fn::cosh;\n    const mag Fm", "f == fn::sinh;\n    const mag Fm", G),
    ("|f(m)| read without exp", E, "const bool reads_f = f == fn::exp || f == fn::expm1", "const bool reads_f = f == fn::expm1", G),
    # (equivalent: radius() divides by a zero lower bound there and gives +inf; survived 2026-11-07)
    ("the domain with a radius: log1p left out", E,
     "    case fn::log: case fn::log1p: case fn::asin: case fn::acos: case fn::atanh: case fn::acosh: return in_domain_r(f, m, r);",
     "    case fn::log: case fn::asin: case fn::acos: case fn::atanh: case fn::acosh: return in_domain_r(f, m, r);", G),
    ("the domain with a radius: acosh left out", E,
     "    case fn::log: case fn::log1p: case fn::asin: case fn::acos: case fn::atanh: case fn::acosh: return in_domain_r(f, m, r);",
     "    case fn::log: case fn::log1p: case fn::asin: case fn::acos: case fn::atanh: return in_domain_r(f, m, r);", G),
    ("the exact shortcut for every input", E, "    if (!x.r.m) return out = bxr{m, rnd}, ok_status();", "    if (true) return out = bxr{m, rnd}, ok_status();", G),
    ("the derivative estimate for exact inputs too (results unchanged: equivalent)", E,
     "    return estimate{tb, r.m ? rtop_of(f, md, am, fd, lt, r) : no_top};", "    return estimate{tb, rtop_of(f, md, am, fd, lt, r)};", G),
    # (ilogb one low, to_d doubled: within the estimate's slack (tb = ilogb + 2) or corrected by the retry: no result
    # changes beyond the contract; survived)
    ("ilogb one low", E, "    return e ? e - 1023 : std::ilogb(v);", "    return e ? e - 1024 : std::ilogb(v);", A),
    ("to_d's scale one bit high", E, "std::bit_cast<double>(uint64_t(1023 + k) << 52)", "std::bit_cast<double>(uint64_t(1024 + k) << 52)", A),
    ("the kmax shortcut at 2^30 limbs", E, "return k > (int64_t(1) << 20) && k > kmax_of(f);", "return k > (int64_t(1) << 30) && k > kmax_of(f);", G),
]
for f in {E}:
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
