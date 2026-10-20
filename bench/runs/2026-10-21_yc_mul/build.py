#!/usr/bin/env python3
"""Build the y-cruncher product helper (yc_mul.cpp) into build/yc_mul/ of the v4 checkout, as a bh perfrun YC driver.

The helper links exactly like the 2026-10-17 perfrun-v2 YC driver (relink_gate.py yc_cmd): the frozen research
harness with the per-sample 70 -> 58 C gate (harness_gate_pic.o) and allocation_watch_pic.o of that campaign, read
only, plus this adapter compiled with the flags of LM tools/build.py's perf_yc_divrem.so. launcher.py and launch.gdb
are copied unchanged from that driver. Writes artifact.json (identities only; the binary is not kept after timing).

Run on CPUs 2-5 under both benchmark locks (L52, then LM): the compile must not overlap timing.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(V4, 'build', 'yc_mul')
LM = '/home/dev/bigint/libsbn_v3'
EX = LM + '/experiments'
N = '/home/dev/bigint/libsbn_v3-u52/experiments/results/libsbn_bench_2026-10-17/build/int'
H = N + '/harness'
YCDRV = N + '/drivers/yc_divrem'
YC = '/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/Binaries/24-ZN5 ~ Komari'
YC_SHA = '828c5e5ac08b610eeb5f2aeaa9b939b96d2e44f2681a79f5bec7495cf28fbb23'
CXX = ['clang++', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-I' + LM + '/include', '-march=x86-64-v3', '-madx',
       '-fPIC', '-std=c++20', '-fno-exceptions', '-fno-rtti', '-I' + EX + '/bench/common']
WRAP = ['-Wl,--wrap=' + f for f in ('malloc', 'calloc', 'realloc', 'aligned_alloc', 'posix_memalign', 'free', 'mmap',
                                    'mprotect', 'mlock', 'munlock', 'madvise')]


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
    ident = json.load(open(YCDRV + '/artifact.json'))
    if sha(H + '/harness_gate.cpp') != ident['harness_source']['sha256']:
        raise SystemExit('harness_gate.cpp changed since the 2026-10-17 driver')
    os.makedirs(OUT, exist_ok=True)
    src = os.path.join(HERE, 'yc_mul.cpp')
    obj = os.path.join(OUT, 'yc_mul.o')
    so = os.path.join(OUT, 'perf_yc_mul.so')
    run(CXX + ['-c', src, '-o', obj])
    h, a = H + '/harness_gate_pic.o', H + '/allocation_watch_pic.o'
    run(['clang++', '-fuse-ld=lld', '-shared', h, obj, a, '-pthread', '-lm', '-lgmp'] + WRAP + ['-o', so])
    for f in ('launcher.py', 'launch.gdb'):
        shutil.copyfile(os.path.join(YCDRV, f), os.path.join(OUT, f))
    if sha(os.path.join(OUT, 'launcher.py')) != ident['launcher_sha256'] or \
            sha(os.path.join(OUT, 'launch.gdb')) != ident['gdb_sha256']:
        raise SystemExit('launcher copy differs from the 2026-10-17 driver')
    art = {
        'adapter': 'yc_mul', 'transport': 'yc-gdb', 'executable': 'perf_yc_mul.so', 'binary_sha256': sha(so),
        'external': {'binary': YC, 'sha256': YC_SHA},
        'launcher_sha256': ident['launcher_sha256'], 'gdb_sha256': ident['gdb_sha256'], 'library_sha256': None,
        'built_from': {
            'source': {'path': os.path.relpath(src, V4), 'sha256': sha(src)},
            'objects': {h: sha(h), a: sha(a)},
            'perf_hpp': {'path': EX + '/bench/common/perf.hpp', 'sha256': sha(EX + '/bench/common/perf.hpp')},
            'compile': CXX, 'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'how': 'bench/runs/2026-10-21_yc_mul/build.py: adapter compiled with the perf_yc_divrem.so flags, linked '
                   'with the 2026-10-17 perfrun-v2 harness objects (relink_gate.py yc_cmd)'},
        'harness_source': ident['harness_source'], 'v2': True,
        'note': 'unstripped helper .so (gdb needs its debug types for yc_root_recipe); launcher/gdb script copied '
                'unchanged from the 2026-10-17 yc_divrem driver'}
    with open(os.path.join(OUT, 'artifact.json'), 'w') as f:
        json.dump(art, f, indent=1)
        f.write('\n')
    print(json.dumps({'so': so, 'sha256': art['binary_sha256'][:16]}))


if __name__ == '__main__':
    sys.exit(main())
