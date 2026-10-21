#!/usr/bin/env bash
# Keep the timing CCD awake while pinned (2026-10-22, CCD.md): when every core of a CCD sits in C3 the whole CCD sleeps
# and the next load ramps from ~4.2 GHz at ~0.4 GHz/s. bh's freq_pin (bh/freqpin.py, host.json awake_states) disables C3
# on the timing set's CCD while pinned and enables it again afterwards; that needs group dev write on
# cpuidle/state*/disable. This rewrites cpufreq-perms.service with that one addition (the passive mode, the performance
# governor and the scaling_min/max_freq permissions are unchanged), applied now and at every boot.
# Run as root:  sudo bash THIS_FILE
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run as root: sudo bash $0"; exit 1; }
cat > /etc/systemd/system/cpufreq-perms.service <<'EOF'
[Unit]
Description=amd-pstate passive + performance governor; let group dev pin CPU frequencies (scaling_min/max_freq) and keep a CCD awake (cpuidle state disable)
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'echo passive > /sys/devices/system/cpu/amd_pstate/status; for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance > $c/scaling_governor; done; for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_min_freq /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq /sys/devices/system/cpu/cpu*/cpuidle/state*/disable; do chgrp dev "$f" && chmod g+w "$f"; done'

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable cpufreq-perms.service
systemctl restart cpufreq-perms.service
C=/sys/devices/system/cpu/cpu12
echo "mode $(cat /sys/devices/system/cpu/amd_pstate/status), cpu12 governor $(cat $C/cpufreq/scaling_governor), min $(cat $C/cpufreq/scaling_min_freq), max $(cat $C/cpufreq/scaling_max_freq)"
ls -l $C/cpufreq/scaling_min_freq $C/cpufreq/scaling_max_freq $C/cpuidle/state*/disable
