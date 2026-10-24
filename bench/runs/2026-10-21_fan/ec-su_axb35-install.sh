#!/usr/bin/env bash
# Install the ec_su_axb35 EC driver (github.com/cmetz/ec-su_axb35-linux, GPL-2.0, reviewed at commit f62c2c2)
# for the GMKtec EVO-X2 (Sixunited AXB35-02 board) through DKMS, unsigned (Secure Boot is disabled on this host),
# load it now and at boot, and let group dev write the fan mode / level and the APU power mode.
# Run as root:  sudo bash THIS_FILE
set -euo pipefail
SRC=/tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/dl/ec-su_axb35
NAME=ec_su_axb35
VER=1.0
DST=/usr/src/$NAME-$VER

[[ $EUID -eq 0 ]] || { echo "run as root: sudo bash $0"; exit 1; }
[[ "$(git -C "$SRC" rev-parse --short HEAD)" == f62c2c2 ]] || { echo "unexpected source revision in $SRC"; exit 1; }

apt-get install -y dkms

dkms status "$NAME" 2>/dev/null | grep -q "$NAME" && dkms remove "$NAME/$VER" --all || true
rm -rf "$DST"
mkdir -p "$DST"
cp -r "$SRC"/Kbuild "$SRC"/Makefile "$SRC"/src "$SRC"/LICENSE "$DST"/
cat > "$DST/dkms.conf" <<EOF
PACKAGE_NAME="$NAME"
PACKAGE_VERSION="$VER"
BUILT_MODULE_NAME[0]="$NAME"
DEST_MODULE_LOCATION[0]="/updates"
AUTOINSTALL="yes"
EOF
dkms add "$NAME/$VER"
dkms build "$NAME/$VER"
dkms install "$NAME/$VER"

echo "$NAME" > /etc/modules-load.d/$NAME.conf
modprobe "$NAME"

cat > /etc/systemd/system/ec-su-axb35-perms.service <<'EOF'
[Unit]
Description=Let group dev set the EVO-X2 EC fan mode, fan level and APU power mode
After=systemd-modules-load.service

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for f in /sys/class/ec_su_axb35/fan*/mode /sys/class/ec_su_axb35/fan*/level /sys/class/ec_su_axb35/apu/power_mode; do chgrp dev "$f" && chmod g+w "$f"; done'

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now ec-su-axb35-perms.service

dmesg | grep -i axb35 | tail -2
for f in fan1 fan2 fan3; do echo "$f: $(cat /sys/class/ec_su_axb35/$f/mode) level $(cat /sys/class/ec_su_axb35/$f/level) rpm $(cat /sys/class/ec_su_axb35/$f/rpm)"; done
echo "apu: $(cat /sys/class/ec_su_axb35/apu/power_mode), temp $(cat /sys/class/ec_su_axb35/temp1/temp) C"
ls -l /sys/class/ec_su_axb35/fan1/mode /sys/class/ec_su_axb35/apu/power_mode
