#!/bin/sh
# usage: run.sh max|auto OUT  -- set fans, cool to <= 38 C, then 60 s spin on CPU 3 with GHz (perf) and Tctl per second
E=/sys/class/ec_su_axb35; S=$(dirname $0); T=/sys/class/hwmon/hwmon3/temp1_input
for f in fan1 fan2; do if [ $1 = max ]; then echo fixed > $E/$f/mode; echo 5 > $E/$f/level; else echo auto > $E/$f/mode; fi; done
i=0; while [ $(cat $T) -gt 38000 ] && [ $i -lt 180 ]; do sleep 1; i=$((i+1)); done
( for k in $(seq 1 62); do echo "$k $(($(cat $T)/1000)) $(cat $E/fan1/rpm) $(cat $E/fan2/rpm)"; sleep 1; done ) > $2.temp &
perf stat -I 1000 -x, -e cycles -o $2.perf taskset -c 3 $S/spin 60 > /dev/null
wait
