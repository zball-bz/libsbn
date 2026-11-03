#!/bin/sh
# y-cruncher v0.8.7.9547 (dynamic) log(n) by its Machin-type formula ("machin-primary"; log 2 by Zuniga 2024-ii) on SBN_PERF_CPUS (pushpool on
# those cores) or one thread: the time from "Begin Computation" to "Processing Hexadecimal Digits" (the series, their
# divisions and sums; no radix conversion), its total, and its series. Run from the libsbn_v4 root, the caller holding
# the benchmark locks; scratch in build/scratch/ycl (deleted).   usage: ycl.sh <out.txt> <n> <digits> <threads>
set -e
OUT=$(pwd)/$1
D=build/scratch/ycl
mkdir -p $D
cd $D
YC="/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/y-cruncher"
ALG=machin-primary
[ "$2" = 2 ] && ALG=zuniga2024ii   # log 2: its own series (Zuniga 2024-ii, y-cruncher's default; ours too)
if [ "$4" = 1 ]; then PAR='TaskDecomposition : 1  Framework : "none"'; else
CORES=$(echo "$SBN_PERF_CPUS" | tr ',' '\n' | awk -F- '{ if (NF==2) for (i=$1;i<=$2;i++) print i; else print $1 }' | sort -n | awk 'NR==1{lo=$1} {hi=$1; n++} END{ if (hi-lo+1==n) printf "\"%d-%d\"", lo, hi; else print "bad" }')
PAR="TaskDecomposition : $4  Framework : \"pushpool\"  LogicalCores : [$CORES]  Randomization : true  MaxSequentialDispatch : 64"; fi
cat > run.cfg <<CFG
{
    Action : "CustomCompute"
    CustomCompute : {
        Constant : { Constant : "log"  Argument : $2  Algorithm : "$ALG" }
        ComputeSize : { DecimalDigits : $3  EnableHexDigits : false }
        Output : { Framework : "none"  Path : "" }
        OutputVerify : false
        Mode : "ram"
        Parallelism : { $PAR }
        Allocator : { Allocator : "mmap"  Threads : 4  LargePages : "attempt"  LockedPages : "attempt" }
    }
}
CFG
if [ "$4" = 1 ]; then taskset -c 3 "$YC" skip-warnings pause:-2 config run.cfg > out.txt 2>&1; else
taskset -c "$SBN_PERF_CPUS" "$YC" skip-warnings pause:-2 config run.cfg > out.txt 2>&1; fi
V=$(ls -t *" - "*.txt 2>/dev/null | head -1)
B=$(grep -a -E '^\S+ \S+ +[0-9]+ [0-9:]+ [0-9]+	[0-9.]+	Begin Computation' "$V" | tr -d '\r' | awk -F'\t' '{print $2}')
H=$(grep -a -E '^\S+ \S+ +[0-9]+ [0-9:]+ [0-9]+	[0-9.]+	Processing Hexadecimal Digits' "$V" | tr -d '\r' | awk -F'\t' '{print $2}')
T=$(grep -a -h -E 'Total Computation Time' "$V" | tr -s ' ' | tr -d '\r' | awk '{print $4}')
S=$(grep -a -c -E '	Series ' "$V")
F=$(grep -a -h -E 'Machin-like Formula' "$V" | head -1 | tr -d '\r')
printf '{"n":%s,"digits":%s,"threads":%s,"compute_s":%.4f,"total_s":%s,"series":%s,"formula":"%s"}\n' "$2" "$3" "$4" "$(echo "$H - $B" | bc -l)" "$T" "$S" "$F" >> "$OUT"
cd - > /dev/null
rm -rf $D
