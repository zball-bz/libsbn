#!/usr/bin/env python3
# (README.md 4) mutations of the ball functions' range checks (src/ball/elem.cpp) and the C++ layer's retries
# (src/cxx/scope.hpp), 2026-11-06 (the patterns as of cc6ce88f; the beyond checks were split into beyond_format /
# beyond_size with one estimate per call afterwards):
# each (file, old, new, gate) patched in (the original kept as <file>.mutate_orig, restored at the next start if a run
# is killed), the library and the gate built, the gate run under 120 s / 24 GB, the file restored. Run under both
# benchmark locks (taskset -c 2-5); never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
E = 'src/ball/elem.cpp'
L = 'src/cxx/scope.hpp'
M = [
    ("beyond: the format check dropped", E, "    if (fp_top(f, x.m) > fp::max_exponent) return true;\n    return fp_need", "    return fp_need",
     'ball_elem_gate'),
    ("beyond: exp without its k", E, "    case fn::exp: return plan::fp_exp_kmax(false);", "    case fn::exp: return INT64_MAX;", 'ball_elem_gate'),
    ("beyond: hyp without its k", E, "    default: return plan::fp_hyp_kmax();", "    default: return INT64_MAX;", 'ball_elem_gate'),
    ("beyond: sin, cos +inf", E, "bxr beyond_ball(fn f) { return f == fn::sin || f == fn::cos ?", "bxr beyond_ball(fn f) { return f == fn::tan || f == fn::cos ?",
     'ball_elem_gate'),
    # (equivalent, kept as the guard of fn_need's 0: the fp calls refuse past their k before writing; 2026-11-06 survived)
    ("beyond: fn_call does not check", E, "    if (beyond(f, x, p)) return out = beyond_ball(f), ok_status();\n", "", 'ball_elem_gate'),
    ("run: one retry only", L, "    for (int attempt = 0; attempt < 4; ++attempt) {", "    for (int attempt = 0; attempt < 1; ++attempt) {",
     'cxx_ball_gate'),
]
for f in {E, L}:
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
