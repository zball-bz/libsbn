#!/bin/sh
# y-cruncher 0.8.7.9547 (24-ZN5) on SBN_PERF_CPUS (its push pool on those cores by a config file), optionally under
# a wrapper (PERFOUT=file: perf record with context-switch records), its total and its timeline.
# usage: ycrun.sh pi|e|log2|zeta3|catalan digits threads [taskdecomposition]
cd /home/dev/bigint/libsbn_v4/build/scratch/ycbs/yc
YC="/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/y-cruncher"
case $1 in
  pi) C='Constant : "pi"  Algorithm : "chudnovsky"' ;;
  e) C='Constant : "e"  Algorithm : "exp(1)"' ;;
  log2) C='Constant : "log"  Argument : 2  Algorithm : "zuniga2024ii"' ;;
  zeta3) C='Constant : "zeta3"  Algorithm : "zuniga2023vi"' ;;
  catalan) C='Constant : "catalan"  Algorithm : "pilehrood-short"' ;;
esac
TD=${4:-$3}
if [ "$3" = 1 ]; then PAR='TaskDecomposition : 1  Framework : "none"'; else
CORES=$(echo "$SBN_PERF_CPUS" | tr ',' '\n' | awk -F- '{ if (NF==2) for (i=$1;i<=$2;i++) print i; else print $1 }' | sort -n | awk 'NR==1{lo=$1} {hi=$1; n++} END{ if (hi-lo+1==n) printf "\"%d-%d\"", lo, hi; else print "bad" }')
PAR="TaskDecomposition : $TD  Framework : \"pushpool\"  LogicalCores : [$CORES]  Randomization : true  MaxSequentialDispatch : 64"; fi
cat > run.cfg <<CFG
{
    Action : "CustomCompute"
    CustomCompute : {
        Constant : { $C }
        ComputeSize : { DecimalDigits : $2  EnableHexDigits : false }
        Output : { Framework : "none"  Path : "" }
        OutputVerify : false
        Mode : "ram"
        Parallelism : { $PAR }
        Allocator : { Allocator : "mmap"  Threads : 4  LargePages : "attempt"  LockedPages : "attempt" }
    }
}
CFG
if [ -n "$IPCOUT" ]; then
  sh /home/dev/bigint/libsbn_v4/bench/runs/2026-11-03_ycbs/ipc.sh "$IPCOUT" "$YC" skip-warnings pause:-2 config run.cfg > out.txt 2>&1
elif [ -n "$DRAMOUT" ]; then
  sh /home/dev/bigint/libsbn_v4/bench/runs/2026-11-03_ycbs/dram.sh "$DRAMOUT" "$YC" skip-warnings pause:-2 config run.cfg > out.txt 2>&1
elif [ -n "$PERFOUT" ]; then
  perf record -q -e ${PERFEV:-cpu-clock} -c ${PERFC:-1000000} --switch-events -k CLOCK_MONOTONIC -o "$PERFOUT" -- "$YC" skip-warnings pause:-2 config run.cfg > out.txt 2>&1
else
  "$YC" skip-warnings pause:-2 config run.cfg > out.txt 2>&1
fi
V=$(ls -t *" - "*.txt 2>/dev/null | head -1)
printf "yc %s %s digits threads %s td %s: " "$1" "$2" "$3" "$TD"
grep -a -h -E 'Total Computation Time' "$V" | tr -s ' ' | tr -d '\r'
grep -a -E '^\S+ \S+ +[0-9]+ [0-9:]+ [0-9]+	[0-9.]+	' "$V" | tr -d '\r' | awk -F'\t' '{print "  " $2 "\t" $3}' | grep -v -E 'Series: [A-Z] \(' | head -40
grep -a -h -E 'Peak Memory|Memory:' "$V" | head -3 | tr -d '\r'
[ -n "$KEEPLOG" ] && cp "$V" "$KEEPLOG"
rm -f *.txt run.cfg
