"""Clock pinning while timing (host.json `freq_pin`; the owner, 2026-10-21: a stable frequency is what makes records
comparable). Measured in libsbn_v4 bench/runs/2026-10-21_fan.

    "freq_pin": {"w1_khz": 5000000, "mt_khz": 4550000, "fan_level": 2,
                 "free_min_khz": 2000000, "free_max_khz": 5187500, "fans": "/sys/class/ec_su_axb35"}

A timing set runs pinned: every CPU of the set and its SMT siblings get scaling_min_freq = scaling_max_freq = w1_khz
(one thread) or mt_khz (more). That needs amd-pstate in passive mode (in active mode this firmware ignores the limits)
and both threads of a core (a core follows the higher request of its two threads); the delivered clock is about
0.99 x the request. `fans` (optional): the EC fans are held at fan_level (0-5) meanwhile. restore() sets the free
limits and the fans' auto mode again: the configured free values, not the ones found, so a pin left behind by a killed
run is cleared too. Group write on the files comes from the host's cpufreq-perms / ec-su-axb35-perms services."""
import os
import time

from . import hostinfo


def _rd(path):
    with open(path) as f:
        return f.read().strip()


def _wr(path, value):
    try:
        with open(path, 'w') as f:
            f.write(str(value))
    except OSError as e:
        raise RuntimeError('freq_pin: cannot write %s (%s); group write comes from the cpufreq-perms and '
                           'ec-su-axb35-perms services' % (path, e.strerror)) from None


class Pin:
    def __init__(self, conf, cpus, sysfs='/sys'):
        self.conf = conf
        self.cpu = os.path.join(conf.get('sysfs', sysfs), 'devices/system/cpu')
        self.khz = int(conf['w1_khz'] if len(cpus) == 1 else conf['mt_khz'])
        sib = set()
        for c in cpus:
            sib |= set(hostinfo.cpulist(_rd('%s/cpu%d/topology/thread_siblings_list' % (self.cpu, c))))
        self.cpus = sorted(set(cpus) | sib)
        self.fans = conf.get('fans')
        self.level = conf.get('fan_level')
        self.applied = False

    def label(self):
        """the measurement condition (a part of bh's condition id): the pinned clock"""
        return 'pin %.2f GHz' % (self.khz / 1e6)

    def apply(self):
        mode = _rd(os.path.join(self.cpu, 'amd_pstate/status'))
        if mode != 'passive':
            raise RuntimeError('freq_pin: amd-pstate is %s; pinning works in passive mode only' % mode)
        self.applied = True  # from here on restore() undoes whatever got written
        free_min = int(self.conf.get('free_min_khz', 2000000))
        for c in self.cpus:
            d = '%s/cpu%d/cpufreq' % (self.cpu, c)
            _wr(d + '/scaling_min_freq', free_min)  # the minimum first: the maximum may go below the old minimum
            _wr(d + '/scaling_max_freq', self.khz)
            _wr(d + '/scaling_min_freq', self.khz)
            # the policy follows a write asynchronously (a QoS request, refreshed from a work queue): a read right
            # after it can still show the old limit (measured 0.2-1.1 ms)
            t = time.monotonic()
            while True:
                got = (int(_rd(d + '/scaling_min_freq')), int(_rd(d + '/scaling_max_freq')))
                if got == (self.khz, self.khz):
                    break
                if time.monotonic() - t > 1.0:
                    raise RuntimeError('freq_pin: cpu%d limits read back %s, not %d' % (c, got, self.khz))
                time.sleep(0.002)
        if self.fans and self.level is not None:
            for f in ('fan1', 'fan2'):
                _wr('%s/%s/mode' % (self.fans, f), 'fixed')
                _wr('%s/%s/level' % (self.fans, f), int(self.level))
        return self.info()

    def info(self):
        return {'khz': self.khz, 'cpus': hostinfo.fmt(self.cpus), 'fan_level': self.level if self.fans else None,
                'mode': 'amd-pstate passive, min = max'}

    def restore(self):
        if not self.applied:
            return
        self.applied = False
        errors = []
        free_min, free_max = int(self.conf.get('free_min_khz', 2000000)), int(self.conf.get('free_max_khz', 5187500))
        for c in self.cpus:
            d = '%s/cpu%d/cpufreq' % (self.cpu, c)
            for name, v in (('scaling_min_freq', free_min), ('scaling_max_freq', free_max)):
                try:
                    _wr('%s/%s' % (d, name), v)
                except RuntimeError as e:
                    errors.append(str(e))
        if self.fans and self.level is not None:
            for f in ('fan1', 'fan2'):
                try:
                    _wr('%s/%s/mode' % (self.fans, f), 'auto')
                except RuntimeError as e:
                    errors.append(str(e))
        if errors:
            raise RuntimeError('; '.join(errors))
