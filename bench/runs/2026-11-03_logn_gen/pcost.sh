#!/bin/sh
# Build pcost.cpp against build/native/libsbn4.a (the library's flags) and run it pinned (from the libsbn_v4 root, the
# caller holding the benchmark locks): pcost.sh <out.jsonl> <digits> <threads> <x,...>; threads 1 on CPU 3, more on
# SBN_PERF_CPUS. The busy shares of CPU 3, 19 and the server CPUs 6-7 over the run go to <out>.busy.
set -e
O=build/scratch/pcost
out=$1
shift
mkdir -p $O
taskset -c 2-5 clang++ -O2 -g -Isrc -std=c++20 -fno-exceptions -fno-rtti -march=x86-64-v4 -madx -mavx512ifma \
  -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -fuse-ld=lld \
  bench/runs/2026-11-03_logn_gen/pcost.cpp build/native/libsbn4.a -pthread -lm -o $O/pcost
grep '^cpu[0-9]' /proc/stat > $O/stat0
if [ "$2" = 1 ]; then taskset -c 3 $O/pcost "$@" >> $out; else taskset -c ${SBN_PERF_CPUS} $O/pcost "$@" >> $out; fi
grep '^cpu[0-9]' /proc/stat > $O/stat1
python3 -I - $O/stat0 $O/stat1 >> $out.busy <<'PY'
import sys
def read(f):
    return {l.split()[0]: list(map(int, l.split()[1:])) for l in open(f)}
a, b = read(sys.argv[1]), read(sys.argv[2])
def busy(c):
    d = [y - x for x, y in zip(a[c], b[c])]
    return 100.0 * (sum(d) - d[3] - d[4]) / max(1, sum(d))
print(' '.join('%s %.1f%%' % (c, busy(c)) for c in ('cpu3', 'cpu19', 'cpu6', 'cpu7', 'cpu22', 'cpu23')))
PY
rm -rf $O
