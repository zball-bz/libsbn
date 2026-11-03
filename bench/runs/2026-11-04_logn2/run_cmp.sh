#!/bin/sh
# log(n) v2 against v1 and y-cruncher (README): per n, ours by the v2 generator, ours by v1's formula (the same
# library: acoth series as 6a3d5eca chose them), y-cruncher's Machin-type formula (ycl.sh) and, where it ships one,
# its Zuniga (2025) Custom Formula (yclc.sh); at 10^6 and 10^7 digits on CPU 3 and 10^8 on CPUs 0-15. The busy shares
# over the whole run in cmp.busy. From the libsbn_v4 root, the caller holding the benchmark locks.
set -e
R=bench/runs/2026-11-04_logn2
N="2 3 7 11 13 97 65537 1000003 999999937 2147483647"
v1() { awk -v n=$1 '$1 == n {print $2}' $R/v1_formulas.txt; }
zf() { case $1 in 3|5|7|10|11|13|17|19|23|29|31) echo "Log($1) - Zuniga (2025).cfg";; esac; }
one() {   # one() <digits> <threads> <n>
  sh $R/plog.sh $R/cmp_v4.jsonl $1 $2 "$3"
  sh $R/plog.sh $R/cmp_v4.jsonl $1 $2 "$(v1 $3)"
  sh $R/ycl.sh $R/cmp_yc.jsonl $3 $1 $2
  Z=$(zf $3); [ -n "$Z" ] && sh $R/yclc.sh $R/cmp_yc.jsonl $3 $1 $2 "$Z"
  return 0
}
grep '^cpu[0-9]' /proc/stat > build/scratch/cmp_stat0
for D in 1000000 10000000; do for n in $N; do one $D 1 $n; done; done
export SBN_PERF_CPUS=0-15
for n in $N; do one 100000000 16 $n; done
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
