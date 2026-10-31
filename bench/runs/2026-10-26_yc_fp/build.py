#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build the y-cruncher fp helper (README.md) into OUT: fpbench (bench/ndjson/fpbench.cpp, its main renamed) and the
adapter yc_fp.cpp, position independent, linked with the library's PIC archive (tools/build.py lib --variant pic) into
one shared object that launch.gdb loads into y-cruncher's process. Writes OUT/identity.json (the helper's and the
archive's sha256); the binaries are not kept after timing.

usage: build.py OUT   (CPUs 2-5, both benchmark locks held: the compile must not overlap timing)
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4 = HERE.parents[2]
YC_SHA = '828c5e5ac08b610eeb5f2aeaa9b939b96d2e44f2681a79f5bec7495cf28fbb23'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    print(' '.join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, cwd=V4)


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tc = json.loads((V4 / 'config/toolchain.json').read_text())
    flags = [*tc['common_flags'], *tc['groups']['native']['flags'], *tc['cxx_flags'], '-fPIC']
    run(['python3', '-B', 'tools/build.py', 'lib', '--variant', 'pic', '--locks-held'])
    archive = V4 / 'build/pic/libsbn4.a'
    objs = []
    for src, extra in (('bench/ndjson/fpbench.cpp', ['-Dmain=fpbench_main']), (str(HERE / 'yc_fp.cpp'), [])):
        obj = out / (Path(src).stem + '.o')
        run(['clang++', *flags, '-Ibench', *extra, '-c', src, '-o', obj])
        objs.append(obj)
    so = out / 'yc_fp.so'
    run(['clang++', '-fuse-ld=lld', '-shared', '-Wl,-Bsymbolic', *objs, archive, '-pthread', '-lm', '-o', so])
    ident = {'helper': str(so), 'helper_sha256': sha(so), 'archive': str(archive), 'archive_sha256': sha(archive),
             'code': sha(archive)[:16], 'y_cruncher_sha256': YC_SHA}
    (out / 'identity.json').write_text(json.dumps(ident, indent=1) + '\n')
    print(json.dumps(ident, indent=1))


if __name__ == '__main__':
    main()
