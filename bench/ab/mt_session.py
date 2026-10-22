#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fail-closed multi-CPU timing session; the caller already holds both locks.

Importing this module does not pin clocks, read sensors, or launch processes.
MultiSession is deliberately separate from the read-only topology/--plan path.
The caller supplies bh.runner, bh.freqpin and ab.cool; no bh upload is performed.

run_process returns a receipt on ordinary child completion. A failed condition
or monitor first terminates the child's process group and persists an invalid
receipt, then raises SessionError(receipt=...). Signals propagate after the same
cleanup. SIGKILL cannot be caught. stdout/stderr accept paths, open streams or
subprocess constants. The supplied env is the complete child environment.
"""
import contextlib
import importlib
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import threading
import time
from mt_observe import busy_frequency, l3_cpus, neighbour_activity


class SessionError(RuntimeError):
    def __init__(self, message, receipt=None):
        super().__init__(message)
        self.receipt = receipt


class SessionInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        super().__init__('multi-CPU session interrupted by signal %d' % signum)
        self.signum = signum


def _number(value, label, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SessionError('%s is not a readable finite number' % label)
    if positive and value <= 0:
        raise SessionError('%s must be positive' % label)
    return value


def _read_text(path):
    return Path(path).read_text().strip()


def _read_int(path):
    return int(_read_text(path))


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp-%d' % os.getpid())
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


@contextlib.contextmanager
def _blocked_signals(signals):
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


class MultiSession:
    """One externally locked session, with bh-compatible sibling observations.

    plan carries topology()'s fields plus housekeeping, cool_limit,
    cool_timeout_s and optionally telemetry_hz. runner.Telemetry uses shared
    CPU Tctl and socket/package PPT, not fictitious per-core temperatures/power.
    """
    SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    PRE_IDLE_S = 0.2
    POLL_S = 0.1
    SMT_BUSY_PCT = 10.0
    PRE_BUSY_PCT = 50.0

    def __init__(self, plan, cfg, runner, freqpin, cool_fn):
        self.plan, self.cfg = dict(plan), dict(cfg)
        self.runner, self.freqpin, self.cool_fn = runner, freqpin, cool_fn
        self.cpus = list(self.plan['cpus'])
        self.siblings = list(self.plan['idle_siblings'])
        self.all_siblings = list(self.plan['all_siblings'])
        self.housekeeping = list(self.plan['housekeeping'])
        self.cpu_list = ','.join(str(c) for c in self.cpus)
        self.launch_cpu_list = self.plan.get('launch_cpu_list', self.cpu_list)
        for label, cpus in (('selected', self.cpus), ('siblings', self.siblings),
                            ('all_siblings', self.all_siblings), ('housekeeping', self.housekeeping)):
            if len(cpus) != len(set(cpus)) or any(type(c) is not int or c < 0 for c in cpus):
                raise SessionError('%s CPUs must be unique nonnegative integers' % label)
        if not self.cpus or not self.housekeeping:
            raise SessionError('selected and housekeeping CPU sets must be nonempty')
        if self.plan.get('cpu_list', self.cpu_list) != self.cpu_list:
            raise SessionError('plan cpu_list must preserve the selected CPU order')
        if set(self.siblings) & set(self.cpus):
            raise SessionError('idle siblings overlap selected CPUs')
        if set(self.housekeeping) & (set(self.cpus) | set(self.all_siblings) | set(self.siblings)):
            raise SessionError('housekeeping overlaps selected CPUs or their SMT siblings')
        self.limit = _number(self.plan.get('cool_limit', self.cfg.get('temp_limit', 50)), 'cool limit', True)
        self.cool_timeout = _number(self.plan.get('cool_timeout_s', self.cfg.get('cool_timeout_s', 60)),
                                    'cool timeout', True)
        self.hz = _number(self.plan.get('telemetry_hz', self.cfg.get('telemetry_hz', 5)), 'telemetry Hz', True)
        self.max_seconds = _number(self.plan.get('max_seconds', 120), 'session time limit', True)
        if self.max_seconds > 120:
            raise SessionError('session time limit may not exceed 120 seconds')
        if not isinstance(self.cfg.get('freq_pin'), dict):
            raise SessionError('multi-CPU timing requires configured freq_pin')
        if not self.cfg.get('sensor') or not self.cfg.get('power_sensor'):
            raise SessionError('configured Tctl and package power sensors are required')
        self.conditions = bool(self.plan.get('m0_conditions', False))
        self.awake_cpus = l3_cpus(self.plan) if self.conditions else []
        self.neighbours = [c for c in self.awake_cpus if c in self.plan['online_cpus'] and c not in self.cpus]
        self.timing_limit = _number(self.plan.get('max_timing_seconds', 5), 'timing batch limit', True)
        if self.timing_limit > 5:
            raise SessionError('timing batch limit may not exceed 5 seconds')
        self._timed_s = 0.0
        if self.conditions:
            if self.cfg['freq_pin'].get('awake_latency_us') != 100:
                raise SessionError('M0 requires PM QoS resume latency 100 us')
            if self.cfg['freq_pin'].get('awake_settle_s') != 1.5:
                raise SessionError('M0 requires explicit awake_settle_s = 1.5')
        self.topology = importlib.import_module('mt_topology')
        launch_cpus = self.topology.parse_cpu_list(self.launch_cpu_list) if hasattr(self.topology, 'parse_cpu_list') else self.cpus
        if not set(launch_cpus) <= set(self.cpus):
            raise SessionError('launch CPUs must be a subset of the selected timing CPUs')
        self.pin = None
        self.tele = None
        self._child = None
        self._affinity = None
        self._handlers = {}
        self._records = []
        self._active = False
        self._closed = False
        self._broken = False
        self._received_signal = None
        self._launching = False
        self._started = self._deadline = None
        self._current_receipt = None
        self._sensor = self._power = None
        self.info = {'cpus': self.cpus, 'cpu_list': self.cpu_list, 'housekeeping': self.housekeeping,
                     'idle_siblings': self.siblings, 'all_siblings': self.all_siblings,
                     'locks': 'held externally by caller', 'pin_attempted': False,
                     'max_seconds': self.max_seconds}

    def _signal(self, signum, _frame):
        self._received_signal = signum
        if self._current_receipt is not None:
            self._current_receipt['valid'] = False
            self._current_receipt['signal'] = signum
            self._current_receipt['reasons'].append('interrupted by signal %d' % signum)
        # Popen can have forked a child before returning its handle. Delay the
        # exception until self._child has captured it; no preexec_fn is used
        # while the telemetry thread exists.
        if self._launching:
            return
        raise SessionInterrupted(signum)

    def _remaining(self, stage):
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise SessionError('whole-session %.3fs deadline exceeded during %s' % (self.max_seconds, stage))
        return remaining

    def _limits(self, require_pin=False):
        root = Path(self.cfg['freq_pin'].get('sysfs', '/sys')) / 'devices/system/cpu'
        expected = int(self.cfg['freq_pin']['w1_khz' if len(self.cpus) == 1 else 'mt_khz'])
        result = {}
        for cpu in sorted(set(self.cpus) | set(self.all_siblings) | set(self.siblings)):
            directory = root / ('cpu%d' % cpu) / 'cpufreq'
            lo = _read_int(directory / 'scaling_min_freq')
            hi = _read_int(directory / 'scaling_max_freq')
            if lo <= 0 or hi < lo:
                raise SessionError('invalid frequency limits for CPU %d' % cpu)
            result[str(cpu)] = {'min_khz': lo, 'max_khz': hi}
            if require_pin and (lo != expected or hi != expected):
                raise SessionError('CPU %d pin changed: %d..%d, expected %d' % (cpu, lo, hi, expected))
        return result

    def _temperature(self):
        return _number(self.runner.read_temp(self._sensor), 'Tctl')

    def _qos(self, expected=None):
        root = Path(self.cfg['freq_pin'].get('sysfs', '/sys')) / 'devices/system/cpu'
        values = {str(cpu): _read_int(root / ('cpu%d/power/pm_qos_resume_latency_us' % cpu))
                  for cpu in self.awake_cpus}
        if expected is not None and any(value != expected for value in values.values()):
            raise SessionError('PM QoS readback does not match %d us on the complete L3 domain' % expected)
        return values

    def _power_conditions(self):
        path = Path(self.runner.real(self._power))
        prefix = path.name.removesuffix('_input')
        values, unavailable = {}, []
        for suffix in ('_cap', '_cap_min', '_cap_max', '_max', '_crit'):
            name = prefix + suffix
            try:
                values[name] = {'raw_uw': _read_int(path.with_name(name)),
                                'path': str(path.with_name(name))}
            except (OSError, ValueError):
                unavailable.append(name)
        return {'scope': 'shared socket/package PPT, not per-core power',
                'sensor': self.cfg['power_sensor'], 'input_path': str(path),
                'constraints': values, 'unavailable': unavailable,
                'constraints_status': 'readable' if values else 'unavailable'}

    def _fans(self):
        conf = self.cfg['freq_pin']
        result = {'configured_path': conf.get('fans'), 'requested_level': conf.get('fan_level'), 'readback': {}}
        if conf.get('fans'):
            for fan in ('fan1', 'fan2'):
                try:
                    result['readback'][fan] = {'mode': _read_text(Path(conf['fans']) / fan / 'mode'),
                                               'level': _read_int(Path(conf['fans']) / fan / 'level')}
                except (OSError, ValueError):
                    result['readback'][fan] = {'status': 'unavailable'}
        return result

    def __enter__(self):
        if self._active or self._closed:
            raise SessionError('MultiSession cannot be entered twice')
        if threading.current_thread() is not threading.main_thread():
            raise SessionError('MultiSession must run in the main thread for signal-safe cleanup')
        self._started = time.monotonic()
        self._deadline = self._started + self.max_seconds
        self._affinity = set(os.sched_getaffinity(0))
        if not set(self.cpus + self.housekeeping) <= self._affinity:
            raise SessionError('selected/housekeeping CPUs lie outside the harness initial affinity')
        try:
            for sig in self.SIGNALS:
                self._handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._signal)
            os.sched_setaffinity(0, self.housekeeping)
            if set(os.sched_getaffinity(0)) != set(self.housekeeping):
                raise SessionError('could not move harness to housekeeping CPUs')
            self.info['topology_at_enter'] = self.topology.verify_topology(self.plan)
            self._sensor = self.runner.sensor_path(self.cfg['sensor'])
            self._power = self.runner.hwmon_path(self.cfg['power_sensor'], 'power')
            if not self._sensor or not self._power:
                raise SessionError('configured Tctl/package-power sensor is missing')
            self._temperature()
            _number(_read_int(self.runner.real(self._power)) / 1e6, 'package power')
            self.info['frequency_limits_before_pin'] = self._limits()
            if self.conditions:
                self.info['qos_before_pin'] = self._qos()
            self.pin = self.freqpin.Pin(self.cfg['freq_pin'], self.cpus)
            if self.conditions:
                if (sorted(getattr(self.pin, 'awake_cpus', [])) != self.awake_cpus or
                        getattr(self.pin, 'awake_us', None) != 100):
                    raise SessionError('Pin PM QoS targets do not cover exactly the validated L3 domains')
                self.info['awake_settle_requested_s'] = 1.5
            self.info['pin_attempted'] = True
            self._remaining('pin setup')
            pin_started = time.monotonic()
            self.pin.apply()
            self.info['pin_apply_elapsed_s'] = time.monotonic() - pin_started
            if self.conditions:
                self.info['qos_after_pin'] = self._qos(100)
                if self.info['pin_apply_elapsed_s'] < 1.499:
                    raise SessionError('Pin did not provide the required 1.5 s settle interval')
            self.info['pin'] = self.pin.info()
            self.info['frequency_limits_after_pin'] = self._limits(require_pin=True)
            self.info['fans'] = self._fans()
            self._remaining('session setup')
            self._active = True
            return self
        except BaseException as exc:
            errors = self._close()
            if errors and hasattr(exc, 'add_note'):
                exc.add_note('session cleanup: ' + '; '.join(errors))
            raise

    def _stop_child(self):
        child = self._child
        if child is None:
            return
        # start_new_session makes pid the process-group ID. Kill the group,
        # not just perf/taskset, so benchmark grandchildren cannot survive.
        with _blocked_signals(self.SIGNALS):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=2.0)
            # A wrapper may exit on TERM before its child does. KILL any
            # remaining member of the original group before returning.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            deadline = time.monotonic() + 0.5
            while self._group_exists(child.pid):
                if time.monotonic() >= deadline:
                    raise SessionError('child process group survived SIGKILL cleanup')
                time.sleep(0.01)

    @staticmethod
    def _group_exists(pid):
        try:
            os.killpg(pid, 0)
            return True
        except ProcessLookupError:
            return False

    def _close(self):
        if self._closed:
            return []
        errors = []
        cleanup = {}
        with _blocked_signals(self.SIGNALS):
            if self._active and self._deadline is not None and time.monotonic() >= self._deadline:
                errors.append('whole-session deadline exhausted; remaining rounds must not continue')
            if self._child is not None:
                try:
                    self._stop_child()
                except Exception as exc:
                    errors.append('child cleanup: %s' % exc)
                else:
                    self._child = None
            if self.tele is not None:
                try:
                    self.tele.stop()
                    if self.tele._thread and self.tele._thread.is_alive():
                        errors.append('telemetry thread did not stop')
                except Exception as exc:
                    errors.append('telemetry cleanup: %s' % exc)
            # restore must be called even if apply raised after partial writes.
            if self.pin is not None:
                try:
                    self.pin.restore()
                    cleanup['pin_restore'] = 'returned'
                except Exception as exc:
                    errors.append('pin restore: %s' % exc)
                try:
                    cleanup['frequency_limits_after_restore'] = self._limits()
                    free = self.cfg['freq_pin']
                    expected = {'min_khz': int(free.get('free_min_khz', 2000000)),
                                'max_khz': int(free.get('free_max_khz', 5187500))}
                    if any(value != expected for value in cleanup['frequency_limits_after_restore'].values()):
                        errors.append('frequency restore readback differs from configured free limits')
                except Exception as exc:
                    cleanup['frequency_limits_after_restore'] = {'unavailable': str(exc)}
                    errors.append('frequency restore readback: %s' % exc)
                if self.conditions:
                    try:
                        cleanup['qos_after_restore'] = self._qos(0)
                    except Exception as exc:
                        errors.append('PM QoS restore readback: %s' % exc)
            if self._affinity is not None:
                try:
                    os.sched_setaffinity(0, self._affinity)
                    cleanup['affinity_restored'] = set(os.sched_getaffinity(0)) == self._affinity
                    if not cleanup['affinity_restored']:
                        errors.append('affinity restore readback differs')
                except Exception as exc:
                    errors.append('affinity restore: %s' % exc)
            for sig, handler in self._handlers.items():
                try:
                    signal.signal(sig, handler)
                except Exception as exc:
                    errors.append('signal handler restore: %s' % exc)
            self._handlers.clear()
            self._active, self._closed = False, True
            cleanup['errors'] = list(errors)
            cleanup['elapsed_s'] = time.monotonic() - self._started if self._started is not None else None
            self.info['cleanup'] = cleanup
            for path, receipt in self._records:
                receipt['session_cleanup'] = cleanup
                if errors:
                    receipt['valid'] = False
                    receipt['reasons'].extend('session cleanup: ' + e for e in errors)
                try:
                    _atomic_json(path, receipt)
                except Exception as exc:
                    errors.append('receipt cleanup update: %s' % exc)
        return errors

    def __exit__(self, _kind, exc, _tb):
        errors = self._close()
        if errors:
            if exc is not None and hasattr(exc, 'add_note'):
                exc.add_note('session cleanup: ' + '; '.join(errors))
            elif exc is None:
                raise SessionError('session cleanup failed: ' + '; '.join(errors))
        return False

    def _activity(self, before, after, cpus):
        """Keep primary raw ticks; match bh's all-field sum for busy_pct.

        bh.runner.busy_pct returns None below five total ticks, otherwise a
        one-decimal percentage. Its cpu_times sums guest fields too, whereas
        mt_topology's primary totals correctly avoid counting guest twice.
        Both totals are exposed so the compatibility rule is unambiguous.
        """
        delta = self.topology.idle_delta(before, after)
        per_cpu = delta['per_cpu']
        if set(per_cpu) != {str(c) for c in cpus}:
            raise SessionError('CPU activity monitor returned a missing/unexpected CPU')
        for cpu, values in per_cpu.items():
            if type(values.get('busy_ticks')) is not int or type(values.get('total_ticks')) is not int:
                raise SessionError('CPU %s activity counters are incomplete' % cpu)
            if not 0 <= values['busy_ticks'] <= values['total_ticks']:
                raise SessionError('CPU %s activity counters regressed or are invalid' % cpu)
            first, last = before['counters'][cpu], after['counters'][cpu]
            ticks = [end - start for start, end in zip(first, last)]
            if len(first) != len(last) or len(ticks) < 8 or any(tick < 0 for tick in ticks):
                raise SessionError('CPU %s activity counters regressed or are incomplete' % cpu)
            total = sum(ticks)
            busy = total - ticks[3] - ticks[4]
            values.update(bh_busy_ticks=busy, bh_total_ticks=total,
                          busy_pct=round(100 * (1 - (total - busy) / total), 1) if total >= 5 else None)
        delta['all_observed'] = all(v['busy_pct'] is not None for v in per_cpu.values())
        return delta

    def _sibling_result(self, delta, receipt):
        monitor = receipt['sibling_monitor']
        monitor['zero_busy_ticks'] = all(v['busy_ticks'] == 0 for v in delta['per_cpu'].values())
        monitor['under_5_ticks'] = not delta['all_observed']
        receipt['sib_busy'] = {cpu: values['busy_pct'] for cpu, values in delta['per_cpu'].items()}
        if not monitor['zero_busy_ticks']:
            receipt['hygiene_flags'].append('smt_nonzero_busy_ticks')
        if monitor['under_5_ticks']:
            receipt['hygiene_flags'].append('smt_under_5_ticks')
        hot = {cpu: pct for cpu, pct in receipt['sib_busy'].items()
               if pct is not None and pct > self.SMT_BUSY_PCT}
        if hot:
            raise SessionError('SMT whole-process busy exceeds 10%: ' + ', '.join(
                'CPU %s %.1f%%' % (cpu, pct) for cpu, pct in hot.items()))

    def _telemetry_check(self, start_index=0, running=True):
        tele = self.tele
        if tele is None or tele.error:
            raise SessionError('telemetry failed: %s' % (getattr(tele, 'error', None) or 'missing sampler'))
        samples = list(tele.samples)
        if not samples:
            raise SessionError('telemetry did not produce an initial sample')
        for row in samples[start_index:]:
            if len(row) != 4 + len(self.cpus):
                raise SessionError('telemetry sample has missing CPU columns')
            _number(row[0], 'telemetry monotonic timestamp', True)
            _number(row[1], 'telemetry raw timestamp', True)
            _number(row[2], 'Tctl sample')
            _number(row[3], 'package power sample')
            if row[3] < 0:
                raise SessionError('package power sample is negative')
            for cpu, ghz in zip(self.cpus, row[4:]):
                _number(ghz, 'CPU %d GHz sample' % cpu, True)
        if running:
            if tele._thread is None or not tele._thread.is_alive():
                raise SessionError('telemetry sampler exited during the process')
            age = (time.monotonic_ns() - samples[-1][0]) / 1e9
            if age < -0.01 or age > max(0.75, 3.0 / self.hz):
                raise SessionError('telemetry sample stream is stale')
            if tele.tid is None or set(os.sched_getaffinity(tele.tid)) != set(self.housekeeping):
                raise SessionError('telemetry thread is not on housekeeping CPUs')
        return samples

    @staticmethod
    def _stream(stream, stack):
        if isinstance(stream, (str, os.PathLike)):
            return stack.enter_context(open(stream, 'w'))
        if stream == subprocess.PIPE:
            raise SessionError('PIPE output is unsupported: use a file to avoid monitor deadlock')
        return stream

    def run_process(self, command, env, stdout, stderr, receipt_path, telemetry_path):
        if not self._active or self._broken:
            raise SessionError('MultiSession is not active or a previous monitored process failed')
        receipt_path, telemetry_path = Path(receipt_path), Path(telemetry_path)
        receipt = {'schema': 1, 'kind': 'mt_process', 'valid': False, 'reasons': [],
                   'command': list(command), 'cpus': self.cpus, 'cpu_list': self.cpu_list,
                   'idle_siblings': self.siblings, 'all_siblings': self.all_siblings,
                   'housekeeping': self.housekeeping, 'threads': len(self.cpus),
                   'metric': self.plan.get('metric', 'wall_ns'), 'mode': self.plan.get('mode', 'cpu_set'),
                   'worker_cpus': self.plan.get('worker_cpus', self.cpus),
                   'measurement_role': self.plan.get('measurement_role', 'cpu_set'),
                   'driver_env': dict(self.plan.get('driver_env', {})), 'telemetry_hz': self.hz,
                   'pin': self.info.get('pin'), 'frequency_limits_before_pin': self.info.get('frequency_limits_before_pin'),
                   'cool_limit_c': self.limit, 'cool_timeout_s': self.cool_timeout,
                   'temperature_scope': 'shared CPU Tctl, not per-core temperature',
                   'power_scope': 'shared socket/package PPT, not per-core power',
                   'telemetry_raw_path': str(telemetry_path.resolve()), 'telemetry': None,
                   'hygiene_flags': [],
                   'sibling_monitor': {'policy': 'bh_whole_process_gt10', 'strict_zero_busy_ticks': False,
                                       'reject_above_pct': self.SMT_BUSY_PCT, 'minimum_total_ticks': 5,
                                       'percentage_accounting': 'bh: sum all proc/stat fields, idle+iowait excluded',
                                       'zero_busy_accounting': 'primary ticks excluding duplicate guest fields',
                                       'poll_seconds': self.POLL_S, 'intervals': []},
                   'exit_monitor': {'method': 'poll_fallback', 'pidfd_closed': None},
                   'rc': None, 'returncode': None, 'time_start': time.time(),
                   'session_max_seconds': self.max_seconds, 'session_deadline_monotonic': self._deadline}
        self._records.append((receipt_path, receipt))
        self._current_receipt = receipt
        failure = None
        process_idle = last_idle = None
        neighbour_before = None
        terminal_idle = terminal_neighbours = None
        pidfd = None
        perf_path = None
        checked_samples = 0
        start_ns = finish_ns = None
        self.tele = None

        def freeze_terminal(reason):
            nonlocal finish_ns, terminal_idle, terminal_neighbours
            if finish_ns is not None:
                return
            finish_ns = time.monotonic_ns()
            receipt['exit_monitor']['terminal_reason'] = reason
            receipt['exit_monitor']['terminal_monotonic_ns'] = finish_ns
            if process_idle is not None:
                terminal_idle = self.topology.idle_snapshot(self.siblings)
            if neighbour_before is not None:
                terminal_neighbours = self.topology.idle_snapshot(self.neighbours)

        try:
            self._remaining('process precheck')
            if receipt_path.resolve() == telemetry_path.resolve():
                raise SessionError('receipt and raw telemetry paths must differ')
            if not command or any(not isinstance(x, (str, os.PathLike)) for x in command):
                raise SessionError('command must be a nonempty argument list')
            child_env = dict(env)
            if self.conditions:
                command = list(map(str, command))
                if command[:2] == ['perf', 'stat'] and '-o' in command:
                    perf_path = Path(command[command.index('-o') + 1])
                else:
                    perf_path = receipt_path.with_suffix('.perf')
                    command = ['perf', 'stat', '-x,', '-e', 'cycles,task-clock', '-o', str(perf_path), '--', *command]
                child_env['LC_ALL'] = 'C'
                receipt['perf_command'] = command
                receipt['qos_before'] = self._qos(100)
                receipt['awake_settle_requested_s'] = self.info['awake_settle_requested_s']
                receipt['pin_apply_elapsed_s'] = self.info['pin_apply_elapsed_s']
            receipt['topology_before'] = self.topology.verify_topology(self.plan)
            receipt['frequency_limits_before'] = self._limits(require_pin=True)
            receipt['power_conditions_before'] = self._power_conditions()
            receipt['fans_before'] = self._fans()
            t_cool = time.monotonic()
            remaining = self._remaining('cool-down')
            self.cool_fn(self.limit, timeout_s=min(self.cool_timeout, remaining))
            receipt['cool_wait_s'] = time.monotonic() - t_cool
            self._remaining('cool-down')
            receipt['temperature_after_cool_c'] = self._temperature()
            if receipt['temperature_after_cool_c'] > self.limit:
                raise SessionError('cool-down failed or timed out: Tctl %.3f > %.3f C' %
                                   (receipt['temperature_after_cool_c'], self.limit))
            telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            self.tele = self.runner.Telemetry(self._sensor, self._power, self.cpus, self.hz,
                                              self.housekeeping, str(telemetry_path))
            self.tele.start()
            samples = self._telemetry_check()
            checked_samples = len(samples)
            receipt['telemetry_files'] = list(self.tele.files)
            receipt['sample_before'] = samples[-1]
            receipt['set_busy_pre'] = None
            if len(self.cpus) > 1:
                pre = self.topology.idle_snapshot(self.cpus)
                if self._remaining('pre-process activity observation') <= self.PRE_IDLE_S:
                    raise SessionError('insufficient session time for the required pre-process idle window')
                time.sleep(self.PRE_IDLE_S)
                selected = self._activity(pre, self.topology.idle_snapshot(self.cpus), self.cpus)
                receipt['selected_monitor_pre'] = selected
                receipt['set_busy_pre'] = {cpu: v['busy_pct'] for cpu, v in selected['per_cpu'].items()}
                if any(pct is not None and pct > self.PRE_BUSY_PCT for pct in receipt['set_busy_pre'].values()):
                    receipt['hygiene_flags'].append('timing_cpu_busy_before_start_gt50pct')
            receipt['topology_before_launch'] = self.topology.verify_topology(self.plan)
            receipt['temperature_before_c'] = self._temperature()
            if receipt['temperature_before_c'] > self.limit:
                raise SessionError('Tctl rose above the cold-start limit before launch')
            samples = self._telemetry_check(checked_samples)
            checked_samples = len(samples)
            receipt['frequency_limits_at_launch'] = self._limits(require_pin=True)
            if self.conditions:
                receipt['qos_at_launch'] = self._qos(100)
                neighbour_before = self.topology.idle_snapshot(self.neighbours)
            argv = ['taskset', '-c', self.launch_cpu_list, *map(str, command)]
            receipt['launched_command'] = argv
            self._remaining('child launch')
            with contextlib.ExitStack() as files:
                out, err = self._stream(stdout, files), self._stream(stderr, files)
                process_idle = last_idle = self.topology.idle_snapshot(self.siblings)
                start_ns = time.monotonic_ns()
                timing_deadline = time.monotonic() + self.timing_limit - self._timed_s
                if timing_deadline <= time.monotonic():
                    raise SessionError('timing batch budget exhausted before child launch')
                self._launching = True
                try:
                    self._child = subprocess.Popen(argv, env=child_env, stdout=out, stderr=err,
                                                   start_new_session=True)
                finally:
                    self._launching = False
                receipt['pid'] = self._child.pid
                if self._received_signal is not None:
                    raise SessionInterrupted(self._received_signal)
                try:
                    # Capture the fd before unblocking a pending signal, just
                    # as _launching protects the Popen handle handoff.
                    with _blocked_signals(self.SIGNALS):
                        opener = getattr(os, 'pidfd_open', None)
                        if opener is None:
                            raise OSError('pidfd_open unavailable')
                        pidfd = opener(self._child.pid, 0)
                    receipt['exit_monitor']['method'] = 'pidfd'
                except OSError as exc:
                    receipt['exit_monitor']['fallback_reason'] = str(exc)
                self.tele.watch(self._child.pid)
                while True:
                    if self._child.poll() is not None:
                        freeze_terminal('observed_exit')
                        break
                    remaining_timing = timing_deadline - time.monotonic()
                    if remaining_timing <= 0:
                        raise SessionError('timing batch %.3fs deadline exceeded' % self.timing_limit)
                    wait = min(self.POLL_S, self._remaining('child process'), remaining_timing)
                    if pidfd is not None:
                        select.select([pidfd], [], [], wait)
                    else:
                        time.sleep(wait)  # older/denied kernels retain a conservative polling endpoint
                    if self._child.poll() is not None:
                        freeze_terminal('observed_exit')
                        break
                    self._remaining('child process')
                    current_idle = self.topology.idle_snapshot(self.siblings)
                    delta = self._activity(last_idle, current_idle, self.siblings)
                    receipt['sibling_monitor']['intervals'].append(delta)
                    last_idle = current_idle
                    self.topology.verify_topology(self.plan)
                    self._limits(require_pin=True)
                    if self.conditions:
                        self._qos(100)
                    samples = self._telemetry_check(checked_samples)
                    checked_samples = len(samples)
                receipt['rc'] = receipt['returncode'] = self._child.wait()
                if self._group_exists(self._child.pid):
                    raise SessionError('child wrapper exited but its process group still has members')
                self._child = None
                self._remaining('child completion')
            if receipt['rc'] != 0:
                receipt['reasons'].append('child exited with status %s' % receipt['rc'])
        except BaseException as exc:
            failure = exc
            receipt['reasons'].append('%s: %s' % (type(exc).__name__, exc))
            self._broken = True
        finally:
            with _blocked_signals(self.SIGNALS):
                if pidfd is not None:
                    try:
                        os.close(pidfd)
                        receipt['exit_monitor']['pidfd_closed'] = True
                    except OSError as exc:
                        receipt['reasons'].append('pidfd close: %s' % exc)
                        if failure is None:
                            failure = exc
                    pidfd = None
                if self._child is not None:
                    try:
                        self._stop_child()
                        receipt['rc'] = receipt['returncode'] = self._child.returncode
                        receipt['process_group_terminated'] = True
                    except Exception as exc:
                        receipt['reasons'].append('process group cleanup failed: %s' % exc)
                        if failure is None:
                            failure = SessionError(str(exc))
                    else:
                        self._child = None
                if start_ns is not None and finish_ns is None:
                    try:
                        freeze_terminal('cleanup')
                    except Exception as exc:
                        receipt['reasons'].append('terminal monitor snapshot: %s' % exc)
                        if failure is None:
                            failure = exc
                if process_idle is not None and start_ns is not None:
                    try:
                        if terminal_idle is None:
                            raise SessionError('missing frozen terminal SMT snapshot')
                        receipt['sibling_monitor']['terminal_interval'] = self._activity(last_idle, terminal_idle, self.siblings)
                        delta = self._activity(process_idle, terminal_idle, self.siblings)
                        receipt['sibling_monitor']['whole_process'] = delta
                        self._sibling_result(delta, receipt)
                    except Exception as exc:
                        receipt['reasons'].append('final idle monitor: %s' % exc)
                        if failure is None:
                            failure = exc
                if neighbour_before is not None:
                    try:
                        if terminal_neighbours is None:
                            raise SessionError('missing frozen terminal L3 snapshot')
                        delta = self.topology.idle_delta(neighbour_before, terminal_neighbours)
                        receipt['l3_neighbours'] = neighbour_activity(delta, self.housekeeping)
                        if not delta['all_idle']:
                            receipt['hygiene_flags'].append('l3_neighbours_busy')
                        if self.plan.get('strict_l3_idle') and not delta['all_idle']:
                            raise SessionError('L3 neighbour activity violates strict idle policy')
                    except Exception as exc:
                        receipt['reasons'].append('L3 neighbour monitor: %s' % exc)
                        if failure is None:
                            failure = exc
                if perf_path is not None and receipt['rc'] == 0:
                    try:
                        receipt['busy_frequency'] = busy_frequency(perf_path)
                    except Exception as exc:
                        receipt['reasons'].append('busy-frequency counters: %s' % exc)
                        if failure is None:
                            failure = exc
                if self.tele is not None:
                    try:
                        self.tele.pid = None
                        self.tele.stop()
                        if self.tele._thread and self.tele._thread.is_alive():
                            raise SessionError('telemetry thread failed to stop')
                        samples = self._telemetry_check(0, running=False)
                        receipt['sample_after'] = samples[-1]
                        if start_ns is not None and samples[0][0] > start_ns:
                            raise SessionError('telemetry lacks a pre-process sample')
                        if finish_ns is not None and samples[-1][0] < finish_ns:
                            raise SessionError('telemetry lacks a post-process sample')
                        receipt['telemetry'] = self.tele.summary()
                        if not telemetry_path.is_file() or telemetry_path.stat().st_size == 0:
                            raise SessionError('raw telemetry file was not persisted')
                    except Exception as exc:
                        receipt['reasons'].append('final telemetry: %s' % exc)
                        if failure is None:
                            failure = exc
                try:
                    receipt['temperature_after_c'] = self._temperature()
                    receipt['frequency_limits_after'] = self._limits(require_pin=True)
                    if self.conditions:
                        receipt['qos_after'] = self._qos(100)
                    receipt['power_conditions_after'] = self._power_conditions()
                    receipt['fans_after'] = self._fans()
                    receipt['topology_after'] = self.topology.verify_topology(self.plan)
                    before = receipt.get('power_conditions_before', {}).get('constraints')
                    if before is not None and before != receipt['power_conditions_after']['constraints']:
                        raise SessionError('readable package power constraints changed during the process')
                except Exception as exc:
                    receipt['reasons'].append('post-process conditions: %s' % exc)
                    if failure is None:
                        failure = exc
                receipt['time_end'] = time.time()
                receipt['monotonic_start_ns'], receipt['monotonic_end_ns'] = start_ns, finish_ns
                receipt['wall_s'] = (finish_ns - start_ns) / 1e9 if start_ns is not None and finish_ns is not None else None
                if receipt['wall_s'] is not None:
                    self._timed_s += receipt['wall_s']
                receipt['timing_batch_used_s'] = self._timed_s
                receipt['timing_batch_limit_s'] = self.timing_limit
                if self._timed_s > self.timing_limit:
                    receipt['reasons'].append('timing batch budget exceeded')
                receipt['signal'] = self._received_signal
                receipt['valid'] = failure is None and receipt['rc'] == 0 and not receipt['reasons']
                if failure is not None:
                    self._broken = True
                try:
                    _atomic_json(receipt_path, receipt)
                except Exception as exc:
                    receipt['valid'] = False
                    receipt['reasons'].append('receipt persistence failed: %s' % exc)
                    self._broken = True
                    if failure is None:
                        failure = exc
        if failure is not None:
            if isinstance(failure, (KeyboardInterrupt, SystemExit)):
                raise failure
            raise SessionError('; '.join(receipt['reasons']), receipt=receipt) from failure
        self._current_receipt = None
        return receipt
