#!/bin/sh
# log(n) against y-cruncher (README): per n, ours (plog) then y-cruncher (ycl), at 10^6 and 10^7 digits on CPU 3 and
# 10^8 on CPUs 0-15; the busy shares over the whole run in cmp.busy. From the libsbn_v4 root, the caller holding the
# benchmark locks.
set -e
R=bench/runs/2026-11-03_logn_gen
N="2 7 11 97 65537 1000003 999999937 2147483647"
grep '^cpu[0-9]' /proc/stat > build/scratch/cmp_stat0
for D in 1000000 10000000; do for n in $N; do
  sh $R/plog.sh $R/cmp_v4.jsonl $D 1 $n
  sh $R/ycl.sh $R/cmp_yc.jsonl $n $D 1
done; done
export SBN_PERF_CPUS=0-15
for n in $N; do
  sh $R/plog.sh $R/cmp_v4.jsonl 100000000 16 $n
  sh $R/ycl.sh $R/cmp_yc.jsonl $n 100000000 16
done
grep '^cpu[0-9]' /proc/stat > build/scratch/cmp_stat1
python3 -I - build/scratch/cmp_stat0 build/scratch/cmp_stat1 > $R/cmp.busy <<'PY'
import sys
def read(f):
    return {l.split()[0]: list(map(int, l.split()[1:])) for l in open(f)}
a, b = read(sys.argv[1]), read(sys.argv[2])
def busy(c):
    d = [y - x for x, y in zip(a[c], b[c])]
    return 100.0 * (sum(d) - d[3] - d[4]) / max(1, sum(d))
print(' '.join('%s %.1f%%' % (c, busy(c)) for c in ('cpu3', 'cpu19', 'cpu16', 'cpu17', 'cpu22', 'cpu23', 'cpu28')))
PY
rm -f build/scratch/cmp_stat0 build/scratch/cmp_stat1 $R/cmp_v4.jsonl.busy
