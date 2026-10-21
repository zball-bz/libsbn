#!/bin/sh
# power.sh HOW CPUS: run the idle probe for 3 s and sample PPT (W) and Tctl every 0.1 s during the middle 2 s
P=/sys/class/hwmon/hwmon5/power1_input; T=/sys/class/hwmon/hwmon3/temp1_input
"$(dirname "$0")/mtprobe" idle "$2" "$1" 3 &
sleep 0.5; s=""; for i in $(seq 20); do s="$s $(cat $P)"; sleep 0.1; done; t=$(cat $T)
wait
echo "$1 $2: PPT samples (uW):$s Tctl $t"
