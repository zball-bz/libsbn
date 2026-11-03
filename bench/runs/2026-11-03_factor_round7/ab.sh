#!/bin/sh
# Build ab.cpp (or the probe PROBE names, e.g. PROBE=tune_b1) against build/native/libsbn4.a with the library's flags
# (config/toolchain.json group native) and run it pinned to CPU 3, from the libsbn_v4 root, the caller holding the
# benchmark locks: ab.sh <out.jsonl> <probe arguments>. The busy shares of CPU 3, its sibling 19 and the server CPUs 6-7
# (22-23) over the run go to <out>.busy.
set -e
O=build/scratch/ab
out=$1
shift
mkdir -p $O
taskset -c 2-5 clang++ -O2 -g -Wall -Wextra -Isrc -std=c++20 -fno-exceptions -fno-rtti -march=x86-64-v4 -madx \
  -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mtune=znver5 -fuse-ld=lld \
  bench/runs/2026-11-03_factor_round7/${PROBE:-ab}.cpp build/native/libsbn4.a -lm -o $O/ab
grep '^cpu[0-9]' /proc/stat > $O/stat0
taskset -c 3 $O/ab "$@" >> $out || status=$?
grep '^cpu[0-9]' /proc/stat > $O/stat1
python3 -I - $O/stat0 $O/stat1 >> $out.busy <<'PY'
import sys
def read(f):
    return {l.split()[0]: list(map(int, l.split()[1:])) for l in open(f)}
a, b = read(sys.argv[1]), read(sys.argv[2])
print(' '.join('%s %.1f%%' % (c, 100.0 * (sum(y - x for x, y in zip(a[c], b[c])) - (b[c][3] + b[c][4] - a[c][3] - a[c][4])) /
                                max(1, sum(y - x for x, y in zip(a[c], b[c]))))
               for c in ('cpu3', 'cpu19', 'cpu6', 'cpu7', 'cpu22', 'cpu23')))
PY
rm -rf $O
exit ${status:-0}
