#!/bin/sh
# Build and run halfbit.cpp (from the libsbn_v4 root; the caller holds the benchmark locks). The timing build links
# build/native/libsbn4.a and bench/ops/factor_comp.cpp (EPR a1dfea9 with util 9163344 and modular_arithmetic cb5e74a
# from build/ext, bench/ops/fetch_factor_competitors.sh; FLINT 3.7.0-dev on GMP 6.3.0, the v3 campaigns' zen3 builds),
# the profile build includes src/nt/factor_word.cpp; both with the library's flags (config/toolchain.json, group
# native, without -Werror), as bh's perf_factor_v4. Each run pinned to CPU 3; the busy shares of CPU 3, its sibling 19
# and the server CPUs 6-7 over the run (/proc/stat) go to <out>.busy. Binaries in build/scratch, deleted after.
#   halfbit.sh time|profile <out.jsonl> [lo hi [impls]]
set -e
D=bench/runs/2026-11-03_factor_halfbit
E=build/ext
W=/home/dev/bigint/libsbn_v3/experiments/.work
O=build/scratch/halfbit
mode=$1 out=$2
shift 2
mkdir -p $O
F="-O2 -g -Wall -Wextra -Isrc -Ibench -ffunction-sections -std=c++20 -fno-exceptions -fno-rtti -march=x86-64-v4 -madx \
-mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
I="-I$E/hurchalla-factoring/include -I$E/hurchalla-modular_arithmetic/modular_arithmetic/include \
-I$E/hurchalla-modular_arithmetic/montgomery_arithmetic/include -I$E/hurchalla-util/include \
-I$W/flint37_gmpzen3_2026-10-07/install/include -I$W/gmp630_zen3_2026-10-07/install/include"
L="$W/flint37_gmpzen3_2026-10-07/install/lib/libflint.a /usr/lib/x86_64-linux-gnu/libmpfr.a \
$W/gmp630_zen3_2026-10-07/install/lib/libgmp.a"
if [ "$mode" = time ]; then
    taskset -c 2-5 clang++ $F $I -c bench/ops/factor_comp.cpp -o $O/factor_comp.o
    taskset -c 2-5 clang++ $F -DHALFBIT_TIME -c $D/halfbit.cpp -o $O/halfbit.o
    taskset -c 2-5 clang++ -fuse-ld=lld $O/halfbit.o $O/factor_comp.o build/native/libsbn4.a $L -lpthread -lm -o $O/run
else
    taskset -c 2-5 clang++ $F -DHALFBIT_PROFILE -c $D/halfbit.cpp -o $O/halfbit.o
    taskset -c 2-5 clang++ -fuse-ld=lld $O/halfbit.o build/native/libsbn4.a -lm -o $O/run
fi
grep '^cpu[0-9]' /proc/stat > $O/stat0
taskset -c 3 $O/run "$@" > $out || status=$?
grep '^cpu[0-9]' /proc/stat > $O/stat1
python3 -I - $O/stat0 $O/stat1 > $out.busy <<'PY'
import sys
def read(f):
    return {l.split()[0]: list(map(int, l.split()[1:])) for l in open(f)}
a, b = read(sys.argv[1]), read(sys.argv[2])
for c in ('cpu3', 'cpu19', 'cpu6', 'cpu7', 'cpu22', 'cpu23'):
    d = [y - x for x, y in zip(a[c], b[c])]
    idle = d[3] + d[4]
    print('%-6s busy %5.1f %%' % (c, 100.0 * (sum(d) - idle) / max(1, sum(d))))
PY
rm -rf $O
exit ${status:-0}
