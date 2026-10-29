#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
# The GMP sqrt competitor driver (gmp_sqrt.cpp) on the v4 perfrun harness: build/native/bench/perf_sqrt_gmp and its
# identity JSON (stripped binary, the linked libsbn4.a for the harness's team runtime, libgmp.a). Run from the tree's root
# under both benchmark locks on CPUs 2-5, after `tools/build.py lib`. The binary is deleted after its runs (identities only).
set -e
G=${GMP:-/home/dev/bigint/libsbn_v3/experiments/.work/gmp630_zen3_2026-10-07/install}
OUT=build/native/bench
mkdir -p $OUT/obj_gmp
F="-O2 -Wall -Wextra -Werror -Isrc -Ibench -std=c++20 -fno-exceptions -fno-rtti -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
clang++ $F -c bench/perf/harness.cpp -o $OUT/obj_gmp/harness.o
clang++ $F -Itests -c tests/support/allocation_watch.cpp -o $OUT/obj_gmp/allocation_watch.o
clang++ $F -I$G/include -c bench/runs/2026-10-29_sqrt/gmp_sqrt.cpp -o $OUT/obj_gmp/gmp_sqrt.o
W=""
for s in malloc calloc realloc free aligned_alloc posix_memalign mmap munmap mprotect mlock madvise; do W="$W -Wl,--wrap=$s"; done
clang++ -fuse-ld=lld $W $OUT/obj_gmp/harness.o $OUT/obj_gmp/allocation_watch.o $OUT/obj_gmp/gmp_sqrt.o build/native/libsbn4.a \
    $G/lib/libgmp.a -pthread -lm -o $OUT/perf_sqrt_gmp
llvm-strip $OUT/perf_sqrt_gmp
rm -rf $OUT/obj_gmp
python3 -B - "$G/lib/libgmp.a" <<'EOF'
import hashlib, json, sys
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
exe = 'build/native/bench/perf_sqrt_gmp'
ident = {'name': 'perf_sqrt_gmp', 'stripped_sha256': h(exe), 'library_sha256': h('build/native/libsbn4.a'),
         'gmp': sys.argv[1], 'gmp_sha256': h(sys.argv[1]),
         'sources': {p: h(p) for p in ('bench/perf/harness.cpp', 'tests/support/allocation_watch.cpp',
                                       'bench/runs/2026-10-29_sqrt/gmp_sqrt.cpp')}}
open(exe + '.json', 'w').write(json.dumps(ident, indent=1) + '\n')
print('driver %s gmp %s' % (exe, ident['gmp_sha256'][:16]))
EOF
