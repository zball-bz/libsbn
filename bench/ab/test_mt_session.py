#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mock-only session tests: taskset -c 0,1 python3 -B bench/ab/test_mt_session.py.

No real affinity change, clock pin, sensor access, child process, sleep, signal,
or receipt file is used. The fakes exercise real session control flow.
"""
import contextlib
import copy
import signal
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mt_session as session_module


def exercise(kind, m0=False):
    m = session_module
    state = SimpleNamespace(now=10.0, affinity=set(range(8)), pinned=False,
                            restores=0, child=None, telemetry=None, busy=0,
                            temperature=40.0, writes={}, launches=[], handlers={},
                            kills=[], topology_changed=False, group_exists=False,
                            cool_timeouts=[], failure=None, result=None)

    class Topology:
        def verify_topology(self, plan):
            if state.topology_changed:
                raise ValueError('topology changed')
            return {'signature': 'same', 'cpus': list(plan['cpus'])}

        def idle_snapshot(self, cpus):
            return {'cpus': list(cpus), 'tick': round(state.now * 100), 'busy': state.busy}

        def idle_delta(self, before, after):
            busy = after['busy'] - before['busy']
            total = after['tick'] - before['tick']
            return {'cpus': before['cpus'], 'all_idle': busy == 0,
                    'per_cpu': {str(c): {'busy_ticks': busy, 'total_ticks': total, 'idle': busy == 0}
                                for c in before['cpus']}}

    class Pin:
        def __init__(self, _conf, _cpus):
            self.applied = False
            self.awake_us = 100
            self.awake_cpus = [2, 3, 4, 5, 6] if kind == 'qos_coverage' else [2, 3, 4, 5, 6, 7]

        def apply(self):
            self.applied = state.pinned = True
            if m0 and kind != 'settle_missing':
                state.now += 1.5
            if kind == 'partial_pin':
                raise RuntimeError('partial pin failure')

        def restore(self):
            state.restores += 1
            self.applied = state.pinned = False
            if kind == 'restore_error':
                raise RuntimeError('restore failed')

        def info(self):
            return {'khz': 4550000, 'cpus': '2,3,4,5'}

    class Telemetry:
        def __init__(self, temp, power, cpus, _hz, _affinity, _path):
            self.samples, self.error, self.pid = [], None, None
            self.files = [temp, power, *['frequency-%d' % c for c in cpus]]
            self.tid, self.alive = 999, False
            self._thread = SimpleNamespace(is_alive=lambda: self.alive)
            state.telemetry = self

        def sample(self):
            row = [int(state.now * 1e9), int(state.now * 1e9), state.temperature, 30.0, 4.5, 4.5]
            if kind == 'missing_frequency':
                row[-1] = None
            self.samples.append(row)

        def start(self):
            self.alive = True
            self.sample()
            return self

        def stop(self):
            if self.alive:
                self.sample()
            self.alive = False
            return self

        def watch(self, pid):
            self.pid = pid

        def summary(self):
            return {'n': len(self.samples), 'ghz_cpu': {'2': 4.5, '4': 4.5}, 'ppt_mean': 30.0}

    class Child:
        def __init__(self, argv, **kwargs):
            assert argv[:3] == ['taskset', '-c', '2,4']
            assert kwargs['start_new_session'] is True
            assert 'preexec_fn' not in kwargs
            state.launches.append((argv, kwargs))
            self.pid, self.returncode, self.polls = 888, None, 0
            state.child, state.group_exists = self, True
            if kind == 'spawn_signal':
                # The handle has not yet been assigned to session._child.
                assert state.session._child is None
                state.session._signal(signal.SIGTERM, None)

        def poll(self):
            self.polls += 1
            if kind in ('signal', 'stop_once', 'group_survives') and self.polls == 1:
                state.session._signal(signal.SIGTERM, None)
            if kind == 'zero_ticks' or (kind != 'timeout' and self.polls >= 3):
                if self.returncode is None:
                    self.returncode = 7 if kind == 'nonzero' else 0
                    state.group_exists = kind == 'wrapper_leak'
            return self.returncode

        def wait(self, timeout=None):
            del timeout
            if self.returncode is None:
                self.returncode = -15
            return self.returncode

    def sleep(duration):
        state.now += duration
        if kind == 'pre_busy' and state.child is None:
            state.busy = 1
        if state.child and state.child.returncode is None:
            if kind == 'busy':
                state.busy = 1
            if kind == 'topology':
                state.topology_changed = True
            if kind == 'tele_error':
                state.telemetry.error = 'sampler failure'
        if state.telemetry and state.telemetry.alive:
            state.telemetry.sample()

    def read_int(path):
        name = str(path)
        if 'pm_qos_resume_latency_us' in name:
            if kind == 'qos_restore' and state.restores:
                return 100
            return 99 if kind == 'qos_readback' and state.pinned else 100 if state.pinned else 0
        if 'scaling_min_freq' in name:
            return 4550000 if state.pinned else 2000000
        if 'scaling_max_freq' in name:
            return 4550000 if state.pinned else 5187500
        if name.endswith('power1_input'):
            return 30000000
        raise FileNotFoundError(name)

    def killpg(pid, sig):
        state.kills.append((pid, sig))
        if kind == 'stop_once' and sig == signal.SIGTERM and sum(s == signal.SIGTERM for _, s in state.kills) == 1:
            raise OSError('injected first cleanup failure')
        if sig == 0:
            if not state.group_exists:
                raise ProcessLookupError(pid)
            return
        if not state.group_exists:
            raise ProcessLookupError(pid)
        if state.child.returncode is None:
            state.child.returncode = -int(sig)
        if kind != 'group_survives' and (kind != 'wrapper_leak' or sig == signal.SIGKILL):
            state.group_exists = False

    def cool(_limit, timeout_s):
        assert 0 < timeout_s <= 60
        state.cool_timeouts.append(timeout_s)
        if kind == 'hot':
            state.temperature = 80

    runner = SimpleNamespace(sensor_path=lambda _: '/fake/temp1_input',
                             hwmon_path=lambda *_: '/fake/power1_input', real=lambda p: p,
                             read_temp=lambda _: state.temperature, Telemetry=Telemetry)
    plan = {'cpus': [2, 4], 'cpu_list': '2,4', 'idle_siblings': [3, 5],
            'all_siblings': [2, 3, 4, 5], 'housekeeping': [0, 1], 'signature': 'same',
            'cool_limit': 50, 'max_seconds': 0.5 if kind == 'timeout' else 120}
    cfg = {'freq_pin': {'mt_khz': 4550000, 'w1_khz': 4550000},
           'sensor': 'k10temp/Tctl', 'power_sensor': 'amdgpu/PPT', 'telemetry_hz': 5}
    if m0:
        plan.update(m0_conditions=True, online_cpus=list(range(8)),
                    l3_domains=[{'cpus': [2, 3, 4, 5, 6, 7]}])
        cfg['freq_pin'].update(awake_latency_us=100, awake_settle_s=1.5)
    mocks = [
        patch.object(m.importlib, 'import_module', return_value=Topology()),
        patch.object(m.os, 'sched_getaffinity', side_effect=lambda pid: set(state.affinity) if pid == 0 else {0, 1}),
        patch.object(m.os, 'sched_setaffinity', side_effect=lambda _pid, cpus: setattr(state, 'affinity', set(cpus))),
        patch.object(m.os, 'killpg', side_effect=killpg),
        patch.object(m.signal, 'getsignal', return_value=signal.SIG_DFL),
        patch.object(m.signal, 'signal', side_effect=lambda sig, h: state.handlers.update({sig: h})),
        patch.object(m.signal, 'pthread_sigmask', return_value=set()),
        patch.object(m.time, 'monotonic', side_effect=lambda: state.now),
        patch.object(m.time, 'monotonic_ns', side_effect=lambda: int(state.now * 1e9)),
        patch.object(m.time, 'time', side_effect=lambda: state.now + 1000),
        patch.object(m.time, 'sleep', side_effect=sleep),
        patch.object(m, '_read_int', side_effect=read_int),
        patch.object(m, 'busy_frequency', side_effect=ValueError('missing perf') if kind == 'perf_missing' else None,
                     return_value={'ghz': 4.5, 'scope': 'scheduled process'}),
        patch.object(m, '_atomic_json', side_effect=lambda p, r: state.writes.update({str(p): copy.deepcopy(r)})),
        patch.object(m.Path, 'mkdir'),
        patch.object(m.Path, 'is_file', return_value=kind != 'raw_missing'),
        patch.object(m.Path, 'stat', return_value=SimpleNamespace(st_size=100)),
        patch.object(m.subprocess, 'Popen', side_effect=Child),
    ]
    with contextlib.ExitStack() as stack:
        for mock in mocks:
            stack.enter_context(mock)
        try:
            with m.MultiSession(plan, cfg, runner, SimpleNamespace(Pin=Pin), cool) as session:
                state.session = session
                state.result = session.run_process(['fake-benchmark'], {'TEST': '1'}, None, None,
                                                  '/virtual/receipt.json', '/virtual/telemetry.ndjson')
        except BaseException as exc:
            state.failure = exc
    return state


class MultiSessionTests(unittest.TestCase):
    def assert_restored(self, state):
        self.assertEqual(state.affinity, set(range(8)))
        self.assertEqual(state.restores, 1)
        self.assertFalse(state.pinned)
        self.assertTrue(all(h == signal.SIG_DFL for h in state.handlers.values()))

    def invalid(self, kind, child=False):
        state = exercise(kind)
        self.assert_restored(state)
        self.assertIsNotNone(state.failure)
        self.assertFalse(state.writes['/virtual/receipt.json']['valid'])
        if child:
            self.assertTrue(any(sig in (signal.SIGTERM, signal.SIGKILL) for _, sig in state.kills))
            self.assertFalse(state.group_exists)
        return state

    def test_normal_receipt_and_conditions(self):
        state = exercise('ok')
        self.assert_restored(state)
        self.assertIsNone(state.failure)
        self.assertTrue(state.result['valid'])
        self.assertEqual(state.result['cpus'], [2, 4])
        self.assertEqual(state.result['telemetry']['ghz_cpu'], {'2': 4.5, '4': 4.5})
        self.assertEqual(state.result['power_conditions_before']['constraints_status'], 'unavailable')
        self.assertTrue(state.writes['/virtual/receipt.json']['session_cleanup']['affinity_restored'])

    def test_child_nonzero_is_invalid_return(self):
        state = exercise('nonzero')
        self.assert_restored(state)
        self.assertIsNone(state.failure)
        self.assertFalse(state.result['valid'])
        self.assertEqual(state.result['rc'], 7)

    def test_partial_apply_restored(self):
        state = exercise('partial_pin')
        self.assert_restored(state)
        self.assertIsInstance(state.failure, RuntimeError)
        self.assertFalse(state.launches)

    def test_cool_returning_still_hot_cannot_launch(self):
        self.assertFalse(self.invalid('hot').launches)

    def test_missing_cpu_frequency_cannot_launch(self):
        self.assertFalse(self.invalid('missing_frequency').launches)

    def test_busy_precheck_cannot_launch(self):
        self.assertFalse(self.invalid('pre_busy').launches)

    def test_busy_sibling_kills_group(self):
        self.invalid('busy', child=True)

    def test_topology_change_kills_group(self):
        self.invalid('topology', child=True)

    def test_telemetry_failure_kills_group(self):
        self.invalid('tele_error', child=True)

    def test_context_deadline_bounds_cool_and_kills_group(self):
        state = self.invalid('timeout', child=True)
        self.assertLessEqual(state.cool_timeouts[0], 0.5)
        self.assertIn('deadline', str(state.failure))

    def test_signal_kills_group_and_propagates(self):
        state = self.invalid('signal', child=True)
        self.assertIsInstance(state.failure, session_module.SessionInterrupted)

    def test_signal_during_popen_waits_for_handle_then_kills(self):
        state = self.invalid('spawn_signal', child=True)
        self.assertIsInstance(state.failure, session_module.SessionInterrupted)
        self.assertEqual(state.child.polls, 0)
        self.assertEqual(state.writes['/virtual/receipt.json']['pid'], 888)

    def test_wrapper_exit_with_group_members_is_invalid_and_killed(self):
        state = self.invalid('wrapper_leak', child=True)
        self.assertIn('process group still has members', str(state.failure))

    def test_failed_child_cleanup_is_retried_by_outer_close(self):
        state = exercise('stop_once')
        self.assert_restored(state)
        self.assertFalse(state.group_exists)
        self.assertIsNone(state.session._child)
        self.assertGreaterEqual(sum(sig == signal.SIGTERM for _, sig in state.kills), 2)
        self.assertFalse(state.writes['/virtual/receipt.json']['valid'])

    def test_surviving_group_keeps_handle_and_fails_cleanup(self):
        state = exercise('group_survives')
        self.assert_restored(state)
        self.assertIsNotNone(state.session._child)
        self.assertTrue(state.writes['/virtual/receipt.json']['session_cleanup']['errors'])
        self.assertFalse(state.writes['/virtual/receipt.json']['valid'])

    def test_zero_total_ticks_is_not_certified_idle(self):
        state = self.invalid('zero_ticks')
        self.assertIn('no observed ticks', str(state.failure))

    def test_raw_telemetry_must_be_persisted(self):
        self.invalid('raw_missing')

    def test_restore_failure_invalidates_completed_receipt(self):
        state = self.invalid('restore_error')
        self.assertIn('restore', str(state.failure))

    def test_m0_qos_and_neighbour_receipts(self):
        state = exercise('ok', m0=True)
        self.assert_restored(state)
        self.assertIsNone(state.failure)
        receipt = state.writes['/virtual/receipt.json']
        self.assertEqual(set(receipt['qos_at_launch']), {'2', '3', '4', '5', '6', '7'})
        self.assertEqual(set(receipt['qos_at_launch'].values()), {100})
        self.assertEqual(set(receipt['session_cleanup']['qos_after_restore'].values()), {0})
        self.assertGreaterEqual(receipt['pin_apply_elapsed_s'], 1.5)
        self.assertEqual(receipt['l3_neighbours']['cpus'], [3, 5, 6, 7])
        self.assertEqual(receipt['busy_frequency']['ghz'], 4.5)

    def test_m0_rejects_qos_coverage_readback_and_missing_settle(self):
        for kind in ('qos_coverage', 'qos_readback', 'settle_missing'):
            with self.subTest(kind=kind):
                state = exercise(kind, m0=True)
                self.assert_restored(state)
                self.assertIsNotNone(state.failure)
                self.assertFalse(state.launches)

    def test_m0_rejects_missing_perf_or_restore_readback(self):
        for kind in ('perf_missing', 'qos_restore'):
            with self.subTest(kind=kind):
                state = exercise(kind, m0=True)
                self.assert_restored(state)
                self.assertIsNotNone(state.failure)
                self.assertFalse(state.writes['/virtual/receipt.json']['valid'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
