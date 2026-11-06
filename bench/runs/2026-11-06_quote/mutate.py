#!/usr/bin/env python3
# (README.md) mutations of the exp / log queries' short-room quotes (src/plan/fexp.cpp, src/plan/flog.cpp, 2026-11-06):
# each (file, old, new, gate) patched in (the original kept as <file>.mutate_orig, restored at the next start if a run
# is killed), the library and the gate built, the gate run under 120 s / 24 GB, the file restored. Run under both
# benchmark locks (taskset -c 2-5); never edit the sources while it runs.
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
E = 'src/plan/fexp.cpp'
L = 'src/plan/flog.cpp'
M = [
    ("exp: a short part's quote left out", E,
     "        else if (st.c == code::insufficient) b = std::max(b, st.needed), short_st = st, st = ok_status();",
     "        else if (st.c == code::insufficient) short_st = st, st = ok_status();", 'fp_exp_large_gate'),
    ("exp: a short part returns at once (the old query)", E,
     "        else if (st.c == code::insufficient) b = std::max(b, st.needed), short_st = st, st = ok_status();\n", "",
     'fp_exp_large_gate'),
    ("exp: the first short geometry ends the loop", E,
     "    for (int i = 0; i < ng && (r.ok() || r.c == code::insufficient); ++i) {",
     "    for (int i = 0; i < ng && r.ok(); ++i) {", 'fp_exp_basis_gate'),
    ("log: a short division's quote left out", L,
     "        else if (st.c == code::insufficient) b = std::max(b, st.needed), short_st = st, st = ok_status();",
     "        else if (st.c == code::insufficient) short_st = st, st = ok_status();", 'fp_log_large_gate'),
    ("log: a short division returns at once (the old query)", L,
     "        else if (st.c == code::insufficient) b = std::max(b, st.needed), short_st = st, st = ok_status();\n", "",
     'fp_log_large_gate'),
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
