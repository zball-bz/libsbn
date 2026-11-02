#!/bin/sh
# mode.sh quiet|balanced|performance: the EC's APU power mode (ec_su_axb35), read back, then 3 s to settle
P=/sys/class/ec_su_axb35/apu/power_mode
echo "$1" > $P || exit 1
sleep 3
echo "power_mode $(cat $P)"
[ "$(cat $P)" = "$1" ]
