#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""One probe command under ab.py's timing conditions for a CPU set (BRIEF §6).

usage: pinrun.py --cpus 12,13 [--cool 50] -- CMD ...
Both benchmark locks (L52, then LM), bh's host.json freq_pin on the set and its SMT siblings, Tctl <= --cool before
the start, restored afterwards. CMD is not wrapped in taskset: the probe pins each of its threads itself."""
import argparse
import subprocess
import sys

sys.path.insert(0, '/home/dev/bigint/libsbn_v4/bench/ab')
sys.path.insert(0, '/home/dev/bigint/bh')
import ab  # noqa: E402  locks(), cool()
from bh import freqpin, hostinfo, runner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpus', required=True)
    ap.add_argument('--cool', type=float, default=50)
    ap.add_argument('--khz', type=int, help='pin this clock instead of host.json w1_khz / mt_khz')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd
    cpus = hostinfo.cpulist(a.cpus)
    conf = dict(runner.load_config()['freq_pin'])
    if a.khz:
        conf['w1_khz'] = conf['mt_khz'] = a.khz
    pin = freqpin.Pin(conf, cpus)
    held = ab.locks()
    try:
        pin.apply()
        print(f'clock {pin.label()} on cpus {pin.info()["cpus"]}', file=sys.stderr, flush=True)
        ab.cool(a.cool)
        rc = subprocess.run(cmd).returncode
    finally:
        pin.restore()
        for f in held:
            f.close()
    sys.exit(rc)


if __name__ == '__main__':
    main()
