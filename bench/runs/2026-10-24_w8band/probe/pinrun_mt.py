#!/usr/bin/env python3
"""Run one probe command on a bh CPU set under bh's timing conditions (2026-10-24): both benchmark locks (L52, then
LM), the set and its SMT siblings at the host's pinned MT clock (bh freqpin.Pin, which also holds the fans and keeps
the set's CCDs out of C3), SBN_PERF_CPU / SBN_PERF_CPUS set to the set in rank order, the command under taskset on
the set. ab.py's group mode needs a housekeeping CPU outside the set and its siblings, which w16 and w32 do not leave.
Prints the busy share of every CPU outside the set during the command (foreign load that the probe shares cores
with), and restores the clocks.

    pinrun_mt.py w16|w32|w8|...|CPULIST -- CMD ...
"""
import json
import os
import subprocess
import sys
import fcntl

sys.path.insert(0, '/home/dev/bigint/bh')
from bh import freqpin, hostinfo  # noqa: E402

LOCKS = ['/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock', '/home/dev/bigint/libsbn_v3/build/benchmark.lock']


def stat():
    out = {}
    with open('/proc/stat') as f:
        for line in f:
            if line.startswith('cpu') and line[3].isdigit():
                p = line.split()
                v = list(map(int, p[1:]))
                out[int(p[0][3:])] = (sum(v) - v[3] - v[4], sum(v))
    return out


def main():
    argv = sys.argv[1:]
    sep = argv.index('--')
    which, cmd = argv[0], argv[sep + 1:]
    conf = json.load(open(os.path.expanduser('~/.config/bh/host.json')))
    cpus = hostinfo.cpulist(conf['cpu_sets'].get(which, which))
    fds = []
    for path in LOCKS:
        fd = os.open(path, os.O_RDONLY)
        fcntl.flock(fd, fcntl.LOCK_EX)
        fds.append(fd)
    pin = freqpin.Pin(conf['freq_pin'], cpus)
    try:
        pin.apply()
        env = dict(os.environ, SBN_PERF_CPU=str(cpus[0]), SBN_PERF_CPUS=','.join(map(str, cpus)))
        s0 = stat()
        r = subprocess.run(['taskset', '-c', ','.join(map(str, cpus))] + cmd, env=env)
        s1 = stat()
        busy = {c: (s1[c][0] - s0[c][0]) / max(1, s1[c][1] - s0[c][1]) for c in s1}
        foreign = {c: round(100 * b, 1) for c, b in busy.items() if c not in cpus and b > 0.05}
        sib = {c: round(100 * b, 1) for c, b in busy.items() if c in cpus and b < 0.5}
        print('# pinned %s; outside the set >5%% busy: %s; set CPUs <50%% busy: %s' % (pin.label(), foreign, sib),
              flush=True)
        return r.returncode
    finally:
        pin.restore()
        for fd in fds:
            os.close(fd)


if __name__ == '__main__':
    sys.exit(main())
