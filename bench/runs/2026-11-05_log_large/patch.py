#!/usr/bin/env python3
# (README.md 2) the variants of src/plan/flog.cpp for log_cost.cpp: each a list of (old, new) replacements (every old
# must occur once), compiled to build/scratch/logbig/v<i>.o with its strong globals renamed (fp_log_fresh ->
# logv<i>_fresh, the others suffixed _v<i>), linked with the probe against build/native/libsbn4.a (the library's own
# log = variant 0). Run under both locks on CPUs 2-5; the binary is deleted first (a failed build never reruns an old one).
# usage: patch.py OUT VARIANTS.py   (VARIANTS.py defines VARIANTS = [[(old, new), ...], ...])
import os, subprocess, sys
root = '/home/dev/bigint/libsbn_v4'
out = sys.argv[1]
ns = {}
exec(open(sys.argv[2]).read(), ns)
variants = ns['VARIANTS']
src = open(f'{root}/src/plan/flog.cpp').read()
fl = ['-O2', '-g', '-Wall', '-Wextra', '-Werror', '-Isrc', '-ffunction-sections', '-march=x86-64-v4', '-madx', '-mavx512ifma',
      '-mavx512vbmi', '-mavx512vbmi2', '-mavx512vpopcntdq', '-mpclmul', '-mvpclmulqdq', '-mtune=znver5', '-std=c++20',
      '-fno-exceptions', '-fno-rtti']
scr = f'{root}/build/scratch/logbig'
os.makedirs(scr, exist_ok=True)
if os.path.exists(out): os.remove(out)
objs = []
for i, reps in enumerate(variants, 1):
    s = src
    for old, new in reps:
        assert s.count(old) == 1, (i, old)
        s = s.replace(old, new)
    cpp = f'{root}/src/plan/flog_v{i}_tmp.cpp'   # (in src/plan: the includes resolve as the library's)
    open(cpp, 'w').write(s)
    o = f'{scr}/v{i}.o'
    try:
        subprocess.run(['clang++', *fl, '-c', cpp, '-o', o], check=True, cwd=root)
    finally:
        os.remove(cpp)
    syms = subprocess.run(['nm', '-g', '--defined-only', o], capture_output=True, text=True).stdout.split('\n')
    args = []
    for l in syms:
        f = l.split()
        if len(f) == 3 and f[1] == 'T':
            new = f'logv{i}_fresh' if 'fp_log_fresh' in f[2] else f[2] + f'_v{i}'
            args += ['--redefine-sym', f'{f[2]}={new}']
    subprocess.run(['objcopy', *args, o], check=True)
    objs.append(o)
subprocess.run(['clang++', *fl[:2], '-Isrc', '-Itests', '-march=x86-64-v4', '-std=c++20', '-fno-exceptions', '-fno-rtti',
                f'-DNVAR={len(variants)}', '-Wno-return-type-c-linkage', f'{root}/bench/runs/2026-11-05_log_large/log_cost.cpp', *objs,
                f'{root}/build/native/libsbn4.a', '-pthread', '-lm', '-fuse-ld=lld', '-o', out], check=True, cwd=root)
for o in objs: os.remove(o)
print('built', out, len(variants), 'variants')
