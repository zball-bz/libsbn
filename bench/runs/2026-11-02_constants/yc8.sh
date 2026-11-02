#!/bin/sh
# y-cruncher on a CPU set by a config file (pushpool on LogicalCores = SBN_PERF_CPUS); prints the total computation time
# usage: yc8.sh pi|e|log2|zeta3|catalan digits threads
cd /home/dev/bigint/libsbn_v4/build/scratch/s5/yc
YC="/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/y-cruncher"
case $1 in
  pi) C='Constant : "pi"  Algorithm : "chudnovsky"' ;;
  e) C='Constant : "e"  Algorithm : "exp(1)"' ;;
  log2) C='Constant : "log"  Argument : 2  Algorithm : "zuniga2024ii"' ;;
  zeta3) C='Constant : "zeta3"  Algorithm : "zuniga2023vi"' ;;
  catalan) C='Constant : "catalan"  Algorithm : "pilehrood-short"' ;;
esac
CORES=$(echo "$SBN_PERF_CPUS" | tr ',' '\n' | sort -n | awk 'NR==1{lo=$1} {hi=$1; n++} END{ if (hi-lo+1==n) printf "\"%d-%d\"", lo, hi; else print "bad" }')
cat > run.cfg <<CFG
{
    Action : "CustomCompute"
    CustomCompute : {
        Constant : { $C }
        ComputeSize : { DecimalDigits : $2  EnableHexDigits : false }
        Output : { Framework : "none"  Path : "" }
        OutputVerify : false
        Mode : "ram"
        Parallelism : { TaskDecomposition : $3  Framework : "pushpool"  LogicalCores : [$CORES]  Randomization : true  MaxSequentialDispatch : 64 }
        Allocator : { Allocator : "mmap"  Threads : 4  LargePages : "attempt"  LockedPages : "attempt" }
    }
}
CFG
taskset -c "$SBN_PERF_CPUS" "$YC" skip-warnings pause:-2 config run.cfg > out.txt 2>&1
printf "yc %s %s digits threads %s cores %s: " "$1" "$2" "$3" "$CORES"
sed "s/\x1b\[[0-9;]*m//g" out.txt | tr -d '\r' | grep -a -h -E 'Multi-Threading:|Total Computation Time' | tr -s ' ' | sort -u | tr '\n' ' '
echo
rm -f *.txt run.cfg
