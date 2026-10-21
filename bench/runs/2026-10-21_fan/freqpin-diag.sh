#!/usr/bin/env bash
# Why does min = max = 3.0 GHz on CPU 3 still run at 5.1 GHz (amd-pstate-epp, active)? Read the CPPC request MSR the
# kernel wrote, then try the other ways to pin a frequency, each measured with a 4 s AVX-512 load on CPU 3 (perf
# cycles / time). Restores active mode, the limits and the group permissions at the end.
# Run as root:  sudo bash THIS_FILE
set -uo pipefail
[[ $EUID -eq 0 ]] || { echo "run as root: sudo bash $0"; exit 1; }
exec 8>>/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock; flock 8   # the benchmark locks, L52 then LM
exec 9>>/home/dev/bigint/libsbn_v3/build/benchmark.lock; flock 9
SPIN=/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/fan/spin
CPU=3
C=/sys/devices/system/cpu/cpu$CPU/cpufreq
P=/sys/devices/system/cpu/amd_pstate/status
modprobe msr

msr() { python3 -c "import os,struct,sys;f=os.open('/dev/cpu/$CPU/msr',os.O_RDONLY);print(hex(struct.unpack('<Q',os.pread(f,8,int(sys.argv[1],16)))[0]))" "$1"; }
req() { local v; v=$(msr 0xc00102b3); printf 'CPPC_REQ %s: max %d min %d des %d epp %d' "$v" $((v & 255)) $(((v >> 8) & 255)) $(((v >> 16) & 255)) $(((v >> 24) & 255)); }
ghz() { perf stat -x, -e cycles,task-clock -o /tmp/freqpin.$$ taskset -c $CPU "$SPIN" 4 > /dev/null
        awk -F, '$3 ~ /^cycles/ {c=$1} $3 ~ /^task-clock/ {t=$1} END {printf "%.3f GHz", c / (t * 1e6)}' /tmp/freqpin.$$; }
limits() { echo 2000000 > $C/scaling_min_freq; echo "$1" > $C/scaling_max_freq; echo "$1" > $C/scaling_min_freq; }
row() { printf '%-44s %s | %s\n' "$1" "$(ghz)" "$(req)"; }

echo "CPPC_CAP1 $(msr 0xc00102b0)  (lowest 7:0, lowest nonlinear 15:8, nominal 23:16, highest 31:24)"
echo "mode $(cat $P), governor $(cat $C/scaling_governor), EPP $(cat $C/energy_performance_preference), boost $(cat /sys/devices/system/cpu/cpufreq/boost)"
row "active, unpinned"
limits 3000000; row "active, min = max = 3.0 GHz"
limits 4600000; row "active, min = max = 4.6 GHz"
echo 2000000 > $C/scaling_min_freq; echo 5187500 > $C/scaling_max_freq

echo 0 > /sys/devices/system/cpu/cpufreq/boost; row "active, global boost off"
echo 1 > /sys/devices/system/cpu/cpufreq/boost

echo passive > $P; echo "mode $(cat $P), governors: $(cat $C/scaling_available_governors)"
echo performance > $C/scaling_governor
row "passive, performance, unpinned"
limits 4600000; row "passive, performance, min = max = 4.6 GHz"
limits 3000000; row "passive, performance, min = max = 3.0 GHz"
echo 2000000 > $C/scaling_min_freq; echo 5187500 > $C/scaling_max_freq
if grep -qw userspace $C/scaling_available_governors; then
    echo userspace > $C/scaling_governor
    echo 4600000 > $C/scaling_setspeed; row "passive, userspace, setspeed 4.6 GHz"
    echo 3000000 > $C/scaling_setspeed; row "passive, userspace, setspeed 3.0 GHz"
fi

echo guided > $P; echo performance > $C/scaling_governor
limits 4600000; row "guided, performance, min = max = 4.6 GHz"

echo active > $P
for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance > $c/scaling_governor 2>/dev/null; done
systemctl restart cpufreq-perms.service
echo "restored: mode $(cat $P), governor $(cat $C/scaling_governor), EPP $(cat $C/energy_performance_preference), min $(cat $C/scaling_min_freq), max $(cat $C/scaling_max_freq)"
ls -l $C/scaling_max_freq
rm -f /tmp/freqpin.$$
