#!/bin/sh
# usage: cool.sh auto|max -- heat with three driver processes on CPU 3, then time the fall to 55 and 50 C
E=/sys/class/ec_su_axb35; T=/sys/class/hwmon/hwmon3/temp1_input; S=$(dirname $0)
for f in fan1 fan2; do if [ $1 = max ]; then echo fixed > $E/$f/mode; echo 5 > $E/$f/level; else echo auto > $E/$f/mode; fi; done
for i in 1 2 3; do SBN_PERF_CPU=3 taskset -c 3 /home/dev/bigint/libsbn_v4/build/native/bench/perf_mul_v4.L1 --run $S/req_all.tsv 600 > /dev/null 2>&1; done
t0=$(date +%s.%N); top=$(($(cat $T)/1000)); t55=""; t50=""
while :; do c=$(cat $T); n=$(echo "$(date +%s.%N) - $t0" | bc); if [ -z "$t55" ] && [ $c -le 55000 ]; then t55=$n; fi; if [ $c -le 50000 ]; then t50=$n; break; fi; if [ $(echo "$n > 90" | bc) = 1 ]; then break; fi; sleep 0.5; done
echo "fans $1: after heating $top C; to 55 C ${t55:-n/a} s; to 50 C ${t50:-'>90'} s; fan1 $(cat $E/fan1/rpm) rpm"
