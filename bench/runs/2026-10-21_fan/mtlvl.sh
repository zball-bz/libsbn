#!/bin/sh
# usage: mtlvl.sh KHZ balanced|performance LEVEL|auto TAG SECONDS -- fans, power mode, pin all 32 CPUs, 16 AVX-512 loads 60 s
S=$(dirname $0); SP=$S/../fan/spin; T=/sys/class/hwmon/hwmon3/temp1_input; E=/sys/class/ec_su_axb35
for f in fan1 fan2; do if [ $3 != auto ]; then echo fixed > $E/$f/mode; echo $3 > $E/$f/level; else echo auto > $E/$f/mode; fi; done
echo $2 > $E/apu/power_mode
for c in $(seq 0 31); do X=/sys/devices/system/cpu/cpu$c/cpufreq; echo 2000000 > $X/scaling_min_freq; echo $1 > $X/scaling_max_freq; echo $1 > $X/scaling_min_freq; done
i=0; while [ $(cat $T) -gt 50000 ] && [ $i -lt 240 ]; do sleep 0.5; i=$((i+1)); done
for c in $(seq 0 15); do perf stat -I 10000 -x, -e cycles -o $S/$4_c$c.perf taskset -c $c $SP $5 > /dev/null & done
( for k in $(seq 1 $(($5 / 10))); do sleep 10; echo "$((k*10)) $(($(cat $T)/1000)) $(cat $E/fan1/rpm) $(cat $E/fan2/rpm)"; done ) > $S/$4.temps
wait
for c in $(seq 0 31); do X=/sys/devices/system/cpu/cpu$c/cpufreq; echo 2000000 > $X/scaling_min_freq; echo 5187500 > $X/scaling_max_freq; done
