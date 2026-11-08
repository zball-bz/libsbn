#!/bin/sh
# y-cruncher's gamma (brent-refined) on SBN_PERF_CPUS (as 2026-11-02_1e9/ycphase.sh): total and timeline
# usage: ycgam.sh digits threads
mkdir -p /home/dev/bigint/libsbn_v4/build/scratch/gw/yc && cd /home/dev/bigint/libsbn_v4/build/scratch/gw/yc
YC="/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/y-cruncher"
C='Constant : "gamma"  Algorithm : "brent-refined"'
if [ "$2" = 1 ]; then PAR='TaskDecomposition : 1  Framework : "none"'; else
CORES=$(echo "$SBN_PERF_CPUS" | tr ',' '\n' | awk -F- '{ if (NF==2) for (i=$1;i<=$2;i++) print i; else print $1 }' | sort -n | awk 'NR==1{lo=$1} {hi=$1; n++} END{ if (hi-lo+1==n) printf "\"%d-%d\"", lo, hi; else print "bad" }')
PAR="TaskDecomposition : $2  Framework : \"pushpool\"  LogicalCores : [$CORES]  Randomization : true  MaxSequentialDispatch : 64"; fi
cat > run.cfg <<CFG
{
    Action : "CustomCompute"
    CustomCompute : {
        Constant : { $C }
        ComputeSize : { DecimalDigits : $1  EnableHexDigits : false }
        Output : { Framework : "none"  Path : "" }
        OutputVerify : false
        Mode : "ram"
        Parallelism : { $PAR }
        Allocator : { Allocator : "mmap"  Threads : 4  LargePages : "attempt"  LockedPages : "attempt" }
    }
}
CFG
"$YC" skip-warnings pause:-2 config run.cfg > out.txt 2>&1
V=$(ls -t *" - "*.txt 2>/dev/null | head -1)
printf "yc gamma %s digits threads %s: " "$1" "$2"
grep -a -h -E 'Total Computation Time' "$V" | tr -s ' ' | tr -d '\r'
grep -a -E '^\S+ \S+ +[0-9]+ [0-9:]+ [0-9]+	[0-9.]+	' "$V" | tr -d '\r' | awk -F'\t' '{print "  " $2 "\t" $3}' | grep -v -E 'Series A and B: [A-Z] \(' | head -40
rm -f *.txt run.cfg
