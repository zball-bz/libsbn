#!/bin/sh
# Build pB.cpp against build/native/libsbn4.a (the library's flags) and run it on CPU 3 (from the libsbn_v4 root, the
# caller holding the benchmark locks): pB.sh <out.jsonl> <digits> <n,...>. The busy shares of CPU 3, 19 and the server
# CPUs 6-7 (with their siblings) over the run go to <out>.busy.
set -e
O=build/scratch/pB
out=$1
shift
mkdir -p $O
taskset -c 2-5 clang++ -O2 -g -Isrc -std=c++20 -fno-exceptions -fno-rtti -march=x86-64-v4 -madx -mavx512ifma \
  -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -fuse-ld=lld \
  bench/runs/2026-11-04_gamma_probe/pB.cpp build/native/libsbn4.a -pthread -lm -o $O/pB
grep '^cpu[0-9]' /proc/stat > $O/stat0
taskset -c 3 $O/pB "$@" >> $out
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
