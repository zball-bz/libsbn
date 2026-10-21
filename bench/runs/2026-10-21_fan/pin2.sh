#!/bin/sh
# usage: pin.sh KHZ|none TAG -- pin CPU 3 (min = max = KHZ), six back-to-back driver processes, restore
C=/sys/devices/system/cpu/cpu3/cpufreq; C2=/sys/devices/system/cpu/cpu19/cpufreq; T=/sys/class/hwmon/hwmon3/temp1_input; S=$(dirname $0)
if [ $1 != none ]; then for X in $C $C2; do echo 2000000 > $X/scaling_min_freq; echo $1 > $X/scaling_max_freq; echo $1 > $X/scaling_min_freq; done; fi
echo "$2 min $(cat $C/scaling_min_freq) max $(cat $C/scaling_max_freq)" > $S/$2.limits
i=0; while [ $(cat $T) -gt 50000 ] && [ $i -lt 120 ]; do sleep 0.5; i=$((i+1)); done
for i in 1 2 3 4 5 6; do a=$(cat $T); SBN_PERF_CPU=3 perf stat -x, -e cycles,task-clock -o $S/$2_$i.perf taskset -c 3 /home/dev/bigint/libsbn_v4/build/native/bench/perf_mul_v4.L1 --run $S/req_all.tsv 600 > $S/$2_$i.out 2>&1; echo "$i $((a/1000)) $(($(cat $T)/1000))" >> $S/$2.temps; done
for X in $C $C2; do echo 2000000 > $X/scaling_min_freq; echo 5187500 > $X/scaling_max_freq; done
