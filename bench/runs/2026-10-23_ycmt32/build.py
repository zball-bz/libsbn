#!/usr/bin/env python3
"""Build the y-cruncher product helper for any thread width (yc_mul.cpp of this directory) into build/yc_mul_mt/ of
the v4 checkout, as a bh perfrun YC driver (driver_cpus_env).

Unlike ../2026-10-21_yc_mul/build.py it links v4's harness (bench/perf/harness.cpp: SBN_PERF_CPUS, residue outputs,
no GMP; built without main, -DPERF_NO_MAIN) with the team runtime it references (src/team/team.cpp,
src/common/check.cpp; the helper sets adapter_threads(), so no team is built) and v4's allocation watch, all
position independent; launch.gdb is the 2026-10-17 yc_divrem driver's, launcher.py the same with widths 2/4/8 added.
Writes artifact.json (identities only; the binary is not kept after timing).

Run on CPUs 2-5 under both benchmark locks (L52, then LM): the compile must not overlap timing.
"""
import hashlib
import json
import os
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(V4, 'build', 'yc_mul_mt')
YC = '/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/Binaries/24-ZN5 ~ Komari'
YC_SHA = '828c5e5ac08b610eeb5f2aeaa9b939b96d2e44f2681a79f5bec7495cf28fbb23'
CXX = ['clang++', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-march=x86-64-v3', '-madx', '-fPIC', '-std=c++20',
       '-fno-exceptions', '-fno-rtti', '-I' + V4 + '/src', '-I' + V4 + '/bench/perf', '-I' + V4 + '/tests',
       '-DPERF_NO_MAIN']
WRAP = ['-Wl,--wrap=' + f for f in ('malloc', 'calloc', 'realloc', 'free', 'aligned_alloc', 'posix_memalign', 'mmap',
                                    'munmap', 'mprotect', 'mlock', 'madvise')]
SOURCES = [os.path.join(HERE, 'yc_mul.cpp'), V4 + '/bench/perf/harness.cpp', V4 + '/src/team/team.cpp',
           V4 + '/src/common/check.cpp', V4 + '/tests/support/allocation_watch.cpp']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    print(' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    if sha(YC) != YC_SHA:
        raise SystemExit('y-cruncher binary hash mismatch')
    old = os.path.join(V4, 'build', 'yc_mul', 'launch.gdb')
    if os.path.exists(old) and sha(old) != sha(os.path.join(HERE, 'launch.gdb')):
        raise SystemExit('launch.gdb differs from the 2026-10-21 driver copy')
    os.makedirs(OUT, exist_ok=True)
    objs = []
    for src in SOURCES:
        obj = os.path.join(OUT, os.path.basename(src) + '.o')
        run(CXX + ['-c', src, '-o', obj])
        objs.append(obj)
    so = os.path.join(OUT, 'perf_yc_mul.so')
    run(['clang++', '-fuse-ld=lld', '-shared', *objs, '-pthread', '-lm'] + WRAP + ['-o', so])
    for f in ('launcher.py', 'launch.gdb'):
        shutil.copyfile(os.path.join(HERE, f), os.path.join(OUT, f))
    art = {
        'adapter': 'yc_mul', 'transport': 'yc-gdb', 'executable': 'perf_yc_mul.so', 'binary_sha256': sha(so),
        'external': {'binary': YC, 'sha256': YC_SHA},
        'launcher_sha256': sha(os.path.join(OUT, 'launcher.py')), 'gdb_sha256': sha(os.path.join(OUT, 'launch.gdb')),
        'library_sha256': None,
        'built_from': {
            'sources': {os.path.relpath(s, V4): sha(s) for s in SOURCES},
            'compile': CXX, 'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'how': 'bench/runs/2026-10-22_ycmt/build.py: the helper with v4 bench/perf/harness.cpp (PERF_NO_MAIN), the '
                   'team runtime it references and allocation_watch, position independent, linked -shared'},
        'v2': True,
        'note': 'unstripped helper .so (gdb needs its debug types for yc_root_recipe); outputs checked by residues; '
                'any thread width y-cruncher is launched with (-TD:w, push pool), its threads pinned to the bh set'}
    with open(os.path.join(OUT, 'artifact.json'), 'w') as f:
        json.dump(art, f, indent=1)
        f.write('\n')
    print('artifact', os.path.join(OUT, 'artifact.json'))


if __name__ == '__main__':
    main()
