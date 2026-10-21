# SPDX-License-Identifier: LGPL-3.0-or-later
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from mt_process_plan import process_specs
from mt_records import parse_requests, validate_output
from test_mt_records import request_line, records

ROOT = Path(__file__).resolve().parents[2]


class ProcessPlanTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / 'build/tmp'
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='m1-process-plan-', dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'plan.json'
        self.args = argparse.Namespace(process_plan=str(self.path), cmd=[], requests=None, repeat=1, serial_driver=False)
        self.item = dict(name='continuous', command=['DRIVER', '--run', 'requests.tsv', '4'],
                         requests='requests.tsv', multi_impl=True, env={'SBN_PERF_IDLE_MODE': 'continuous'})

    def spec(self, items):
        self.path.write_text(json.dumps({'schema': 1, 'processes': items}))
        return process_specs(self.args)

    def test_resolves_requests_and_keeps_independent_environments(self):
        items = self.spec([self.item, dict(self.item, name='park', env={'SBN_PERF_IDLE_MODE': 'park'})])
        self.assertEqual([x['name'] for x in items], ['continuous', 'park'])
        self.assertEqual(items[0]['requests'], str(self.root / 'requests.tsv'))
        self.assertEqual(items[1]['command'][2], str(self.root / 'requests.tsv'))
        self.assertNotEqual(items[0]['env'], items[1]['env'])

    def test_rejects_name_collisions_cpu_env_and_request_mismatch(self):
        for changed in ({'name': '../escape'}, {'name': 'run'}, {'env': {'SBN_PERF_CPU': '3'}},
                        {'env': {'SBN_PERF_IDLE_MODE': 'unknown'}}, {'requests': 'other.tsv'}, {'multi_impl': 1}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.spec([dict(self.item, **changed)])
        with self.assertRaises(ValueError):
            self.spec([self.item, self.item])

    def test_multi_impl_requires_opt_in_and_validates_each_triplet(self):
        request = self.root / 'requests.tsv'
        request.write_text(request_line(selection='v4.service:0,2;v4.service.team.w2:0,2'))
        with self.assertRaises(ValueError):
            parse_requests(request, 2)
        expected = parse_requests(request, 2, allow_multiple=True)
        data = records()[:-1]
        other = records()[:-1]
        for row in other:
            row['implementation'] = 'v4.service.team.w2'
        output = self.root / 'out'
        rows = data + other + [{'kind': 'end', 'status': 'done'}]
        output.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        self.assertEqual(validate_output(output, expected, controller_cpu=12)['samples'], 4)
        output.write_text(''.join(json.dumps(row) + '\n' for row in data + [{'kind': 'end', 'status': 'done'}]))
        with self.assertRaises(ValueError):
            validate_output(output, expected)


if __name__ == '__main__':
    unittest.main()
