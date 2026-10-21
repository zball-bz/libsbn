# SPDX-License-Identifier: LGPL-3.0-or-later
"""Topology-only fixtures; no real sysfs, affinity, locks, clocks, or children.

Run from this worktree with:
  taskset -c 0,1 python3 -B -m unittest discover -s bench/ab -p test_mt_topology.py
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import mt_topology as mt


TMP_ROOT = Path(__file__).resolve().parents[2] / 'build' / 'tmp'


class Fixture(unittest.TestCase):
    def setUp(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='mt-topology-', dir=TMP_ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.write('online', '0-7\n')
        for cpu in range(8):
            core = cpu % 4
            self.write(f'cpu{cpu}/topology/physical_package_id', '0')
            self.write(f'cpu{cpu}/topology/die_id', '0')
            self.write(f'cpu{cpu}/topology/core_id', str(core))
            self.write(f'cpu{cpu}/topology/thread_siblings_list', f'{core},{core + 4}')
            # cpu0 may legitimately have no per-CPU online attribute.
            if cpu:
                self.write(f'cpu{cpu}/online', '1')
            self.write(f'cpu{cpu}/cache/index0/level', '1')
            self.write(f'cpu{cpu}/cache/index3/level', '3')
            self.write(f'cpu{cpu}/cache/index3/type', 'Unified')
            self.write(f'cpu{cpu}/cache/index3/shared_cpu_list',
                       '0-1,4-5' if core < 2 else '2-3,6-7')

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='ascii')

    def plan(self, cpus=(1, 0)):
        return mt.topology(cpus, cpu_root=self.root)

    def stat(self, text, cpus=(1,)):
        self.write('stat', text)
        return mt.idle_snapshot(cpus, stat_path=self.root / 'stat')


class ParseTests(unittest.TestCase):
    def test_rank_order_and_whitespace(self):
        self.assertEqual(mt.parse_cpu_list(' 3, 1-2, 0 '), [3, 1, 2, 0])
        self.assertEqual(mt.parse_cpu_list('4'), [4])
        self.assertEqual(mt.parse_cpu_list('02-03'), [2, 3])

    def test_invalid_lists(self):
        for text in ('', ' ', ',', '1,', ',1', '1,,2', '-1', '+1', '1 -2',
                     '1- 2', '2-1', '1-2-3', '1:2', '1.0', 'one', '1,1',
                     '1-3,3-4', '01,1', None):
            with self.subTest(text=text), self.assertRaises(ValueError):
                mt.parse_cpu_list(text)


class TopologyTests(Fixture):
    def test_rank_fields_and_json(self):
        plan = self.plan()
        self.assertEqual(plan['cpus'], [1, 0])
        self.assertEqual(plan['cpu_list'], '1,0')
        self.assertEqual([c['cpu'] for c in plan['cores']], [1, 0])
        self.assertEqual(plan['idle_siblings'], [4, 5])
        self.assertEqual(plan['all_siblings'], [0, 1, 4, 5])
        self.assertEqual(plan['offline_siblings'], [])
        self.assertEqual(plan['l3_domains'][0]['selected_cpus'], [1, 0])
        self.assertFalse(plan['cross_l3'])
        self.assertEqual(json.loads(json.dumps(plan)), plan)

    def test_single_worker_is_valid(self):
        self.assertEqual(self.plan([0])['cpus'], [0])

    def test_cross_l3_does_not_require_cross_die(self):
        plan = self.plan([2, 0])
        self.assertTrue(plan['cross_l3'])
        self.assertEqual(plan['dies'], [{'package_id': 0, 'die_id': 0}])
        self.assertEqual([d['cpus'] for d in plan['l3_domains']],
                         [[2, 3, 6, 7], [0, 1, 4, 5]])

    def test_package_and_die_are_identity_components(self):
        for cpu in (2, 3, 6, 7):
            self.write(f'cpu{cpu}/topology/physical_package_id', '1')
            self.write(f'cpu{cpu}/topology/die_id', '3')
            self.write(f'cpu{cpu}/topology/core_id', str(cpu % 2))
        plan = self.plan([0, 2])
        self.assertEqual(plan['packages'], [0, 1])
        self.assertEqual(plan['dies'], [{'package_id': 0, 'die_id': 0},
                                       {'package_id': 1, 'die_id': 3}])

    def test_offline_sibling_is_recorded(self):
        self.write('online', '0-3,5-7')
        self.write('cpu4/online', '0')
        # Offline per-CPU controls/topology need not remain readable.
        (self.root / 'cpu4/topology/die_id').unlink()
        plan = self.plan()
        self.assertEqual(plan['all_siblings'], [0, 1, 4, 5])
        self.assertEqual(plan['idle_siblings'], [5])
        self.assertEqual(plan['offline_siblings'], [4])
        self.assertEqual(plan['l3_domains'][0]['online_cpus'], [0, 1, 5])
        with self.assertRaises(ValueError):
            self.plan([4])

    def test_reject_same_core(self):
        with self.assertRaises(ValueError):
            self.plan([0, 4])

    def test_reject_duplicate_identity_with_disjoint_siblings(self):
        for cpu in (1, 5):
            self.write(f'cpu{cpu}/topology/core_id', '0')
        with self.assertRaises(ValueError):
            self.plan()

    def test_reject_sibling_identity_disagreement(self):
        self.write('cpu4/topology/core_id', '7')
        with self.assertRaises(ValueError):
            self.plan([0])

    def test_reject_asymmetric_siblings(self):
        self.write('cpu4/topology/thread_siblings_list', '4')
        with self.assertRaises(ValueError):
            self.plan([0])

    def test_reject_missing_cpu_or_topology(self):
        with self.assertRaises(ValueError):
            self.plan([9])
        (self.root / 'cpu0/topology/die_id').unlink()
        with self.assertRaises(ValueError):
            self.plan([0])

    def test_reject_unknown_identity_or_per_cpu_offline(self):
        self.write('cpu1/topology/die_id', '-1')
        with self.assertRaises(ValueError):
            self.plan()
        self.write('cpu1/topology/die_id', '0')
        self.write('cpu1/online', '0')
        with self.assertRaises(ValueError):
            self.plan()

    def test_reject_bad_cpu_argument(self):
        for cpus in ([], [0, 0], [True], [-1], ['0'], '0', {0}):
            with self.subTest(cpus=cpus), self.assertRaises(ValueError):
                self.plan(cpus)

    def test_reject_absent_l3(self):
        self.write('cpu0/cache/index3/type', 'Instruction')
        with self.assertRaises(ValueError):
            self.plan([0])

    def test_accept_data_l3_and_identical_duplicate(self):
        self.write('cpu0/cache/index3/type', 'Data')
        self.write('cpu0/cache/index4/level', '3')
        self.write('cpu0/cache/index4/type', 'Unified')
        self.write('cpu0/cache/index4/shared_cpu_list', '0-1,4-5')
        self.assertFalse(self.plan([0])['cross_l3'])

    def test_reject_ambiguous_l3(self):
        self.write('cpu0/cache/index4/level', '3')
        self.write('cpu0/cache/index4/type', 'Data')
        self.write('cpu0/cache/index4/shared_cpu_list', '0-7')
        with self.assertRaises(ValueError):
            self.plan([0])

    def test_reject_asymmetric_l3(self):
        self.write('cpu4/cache/index3/shared_cpu_list', '0,4')
        with self.assertRaises(ValueError):
            self.plan([0])

    def test_reject_l3_overlap_at_offline_member(self):
        for cpu in (0, 1, 4, 5):
            self.write(f'cpu{cpu}/cache/index3/shared_cpu_list', '0-1,4-5,9')
        for cpu in (2, 3, 6, 7):
            self.write(f'cpu{cpu}/cache/index3/shared_cpu_list', '2-3,6-7,9')
        with self.assertRaises(ValueError):
            self.plan([0, 2])

    def test_verify_allows_extra_plan_fields(self):
        plan = self.plan()
        plan.update(housekeeping=7, cool_limit=50, metric='wall', driver_env={'x': 'y'})
        self.assertEqual(mt.verify_topology(plan, self.root)['signature'], plan['signature'])

    def test_verify_rejects_mutated_record(self):
        plan = self.plan()
        plan['idle_siblings'] = []
        with self.assertRaises(ValueError):
            mt.verify_topology(plan, self.root)

    def test_verify_rejects_unrelated_online_change(self):
        plan = self.plan()
        self.write('online', '0-6')
        with self.assertRaises(ValueError):
            mt.verify_topology(plan, self.root)

    def test_verify_rejects_topology_change(self):
        plan = self.plan()
        for cpu in (0, 1, 4, 5):
            self.write(f'cpu{cpu}/topology/die_id', '2')
        with self.assertRaises(ValueError):
            mt.verify_topology(plan, self.root)


class ActivityTests(Fixture):
    def test_idle_and_iowait_only(self):
        before = self.stat('cpu1 10 20 30 40 50 60 70 80 2 3\n')
        after = self.stat('cpu1 10 20 30 47 53 60 70 80 2 3\n')
        self.assertEqual(mt.idle_delta(before, after), {
            'cpus': [1], 'per_cpu': {'1': {'busy_ticks': 0, 'total_ticks': 10, 'idle': True}},
            'all_idle': True})

    def test_guest_not_double_counted(self):
        before = self.stat('cpu1 10 20 30 40 50 60 70 80 2 3\n')
        after = self.stat('cpu1 15 23 32 44 51 61 71 81 7 6\n')
        delta = mt.idle_delta(before, after)
        self.assertEqual(delta['per_cpu']['1'], {'busy_ticks': 13, 'total_ticks': 18, 'idle': False})
        self.assertFalse(delta['all_idle'])

    def test_rank_order_and_optional_guest_fields(self):
        snapshot = self.stat('cpu 0 0 0 0 0 0 0 0\ncpu0 1 2 3 4 5 6 7 8\n'
                             'cpu1 2 3 4 5 6 7 8 9 1\n', cpus=(1, 0))
        self.assertEqual(snapshot['cpus'], [1, 0])
        self.assertEqual(list(snapshot['counters']), ['1', '0'])
        self.assertEqual(snapshot['counters']['0'][-2:], [0, 0])
        self.assertEqual(snapshot['counters']['1'][-2:], [1, 0])

    def test_zero_total_is_observation_only(self):
        snapshot = self.stat('cpu1 0 0 0 0 0 0 0 0\n')
        self.assertEqual(mt.idle_delta(snapshot, snapshot)['per_cpu']['1'],
                         {'busy_ticks': 0, 'total_ticks': 0, 'idle': True})

    def test_empty_cpus_need_no_stat_file(self):
        snapshot = mt.idle_snapshot([], stat_path=self.root / 'missing')
        self.assertEqual(snapshot, {'cpus': [], 'counters': {}})
        self.assertEqual(mt.idle_delta(snapshot, snapshot),
                         {'cpus': [], 'per_cpu': {}, 'all_idle': True})

    def test_missing_malformed_negative_duplicate_counters(self):
        for stat in ('cpu0 1 2 3 4 5 6 7 8\n', 'cpu1 1 2 3 4\n',
                     'cpu1 1 2 3 -4 5 6 7 8\n', 'cpu1 1 2 3 x 5 6 7 8\n',
                     'cpu1 1 2 3 4 5 6 7 8\ncpu1 1 2 3 4 5 6 7 8\n'):
            with self.subTest(stat=stat), self.assertRaises(ValueError):
                self.stat(stat)
        with self.assertRaises(ValueError):
            mt.idle_snapshot([1], stat_path=self.root / 'missing')

    def test_regression_is_per_counter_not_aggregate(self):
        before = self.stat('cpu1 10 20 30 40 50 60 70 80 2 3\n')
        for index in range(10):
            after = copy.deepcopy(before)
            after['counters']['1'][index] -= 1
            after['counters']['1'][(index + 1) % 10] += 100
            with self.subTest(index=index), self.assertRaises(ValueError):
                mt.idle_delta(before, after)

    def test_incompatible_or_tampered_snapshots(self):
        before = self.stat('cpu1 1 2 3 4 5 6 7 8\n')
        candidates = [None, {}, {'cpus': [1], 'counters': {}},
                      {'cpus': [1], 'counters': {'1': [0] * 8}},
                      {'cpus': [1], 'counters': {'1': [False] * 10}},
                      {'cpus': [2], 'counters': {'2': [0] * 10}}]
        for after in candidates:
            with self.subTest(after=after), self.assertRaises(ValueError):
                mt.idle_delta(before, after)


if __name__ == '__main__':
    unittest.main()
