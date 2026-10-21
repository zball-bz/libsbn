# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from unittest.mock import patch
from pathlib import Path
from mt_observe import busy_frequency, l3_cpus, neighbour_activity


class ObserveTests(unittest.TestCase):
    def parse(self, text):
        with patch.object(Path, 'read_text', return_value=text):
            return busy_frequency('/fixture.perf')

    def test_scheduled_frequency_excludes_idle_telemetry(self):
        record = self.parse('# perf stat\n4500000,,cycles,1000000,100.00,,\n1.0,msec,task-clock,1000000,100.00,,\n')
        self.assertEqual(record['ghz'], 4.5)
        self.assertFalse(record['normalizes_wall_time'])
        self.assertIn('runtime waits', record['scope'])

    def test_bad_or_multiplexed_counters_fail(self):
        for bad in ('<not supported>', 'nan', '-1', '0'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse(f'{bad},,cycles,1,100\n1,msec,task-clock,1,100\n')
        for text in ('1,,cycles,1,90\n1,msec,task-clock,1,100\n',
                     '1,,cycles,1,100\n1,seconds,task-clock,1,100\n',
                     '1,,cycles,1,100\n', '1,,cycles\n2,,cycles\n1,msec,task-clock\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text)

    def test_l3_union_and_activity_keep_housekeeping_visible(self):
        self.assertEqual(l3_cpus({'cpus': [3, 2], 'l3_domains': [{'cpus': [0, 1, 2, 3]}]}), [0, 1, 2, 3])
        delta = {'cpus': [0, 1], 'all_idle': False,
                 'per_cpu': {'0': {'busy_ticks': 2, 'total_ticks': 3, 'idle': False},
                             '1': {'busy_ticks': 0, 'total_ticks': 3, 'idle': True}}}
        report = neighbour_activity(delta, [0])
        self.assertEqual(report['busy_cpus'], [0])
        self.assertEqual(report['housekeeping_overlap'], [0])


if __name__ == '__main__':
    unittest.main()
