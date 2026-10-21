#!/bin/sh
# usage: mt.sh KHZ|none balanced|performance TAG -- power mode, pin all 32 CPUs, 16 AVX-512 loads on CPUs 0-15 for 30 s
S=$(dirname $0); SP=$S/../fan/spin; T=/sys/class/hwmon/hwmon3/temp1_input
echo $2 > /sys/class/ec_su_axb35/apu/power_mode
for c in $(seq 0 31); do X=/sys/devices/system/cpu/cpu$c/cpufreq; echo 2000000 > $X/scaling_min_freq; echo 5187500 > $X/scaling_max_freq
  if [ $1 != none ]; then echo $1 > $X/scaling_max_freq; echo $1 > $X/scaling_min_freq; fi; done
i=0; while [ $(cat $T) -gt 50000 ] && [ $i -lt 240 ]; do sleep 0.5; i=$((i+1)); done
t0=$(($(cat $T)/1000))
for c in $(seq 0 15); do perf stat -x, -e cycles,task-clock -o $S/$3_c$c.perf taskset -c $c $SP 30 > /dev/null & done
sleep 15; mid=$(($(cat $T)/1000)); f1=$(cat /sys/class/ec_su_axb35/fan1/rpm); wait
echo "$3: Tctl $t0 -> $mid C at 15 s, fan1 $f1 rpm, power mode $(cat /sys/class/ec_su_axb35/apu/power_mode)" > $S/$3.mt
for c in $(seq 0 31); do X=/sys/devices/system/cpu/cpu$c/cpufreq; echo 2000000 > $X/scaling_min_freq; echo 5187500 > $X/scaling_max_freq; done
