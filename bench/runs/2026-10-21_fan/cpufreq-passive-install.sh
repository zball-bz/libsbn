#!/usr/bin/env bash
# Make frequency pinning work: amd-pstate in passive mode (the kernel sets the desired performance; in active mode this
# board's firmware ignores the max/min limits, freqpin-diag 2026-10-21), the performance governor on every CPU (unpinned:
# 5.10 GHz, the same as active), then group dev may write scaling_min_freq / scaling_max_freq (min = max pins a CPU).
# Replaces cpufreq-perms.service; applied now and at every boot.
# Run as root:  sudo bash THIS_FILE
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run as root: sudo bash $0"; exit 1; }
cat > /etc/systemd/system/cpufreq-perms.service <<'EOF'
[Unit]
Description=amd-pstate passive + performance governor; let group dev pin CPU frequencies (scaling_min/max_freq)
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'echo passive > /sys/devices/system/cpu/amd_pstate/status; for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance > $c/scaling_governor; done; for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_min_freq /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; do chgrp dev "$f" && chmod g+w "$f"; done'

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable cpufreq-perms.service
systemctl restart cpufreq-perms.service
C=/sys/devices/system/cpu/cpu12/cpufreq
echo "mode $(cat /sys/devices/system/cpu/amd_pstate/status), cpu12 governor $(cat $C/scaling_governor), min $(cat $C/scaling_min_freq), max $(cat $C/scaling_max_freq)"
ls -l $C/scaling_min_freq $C/scaling_max_freq
