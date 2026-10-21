#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Receipt validation only. Run on CPU0,1; no library/child/lock execution."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import mt_records

ROOT = Path(__file__).resolve().parents[2]
CID = '0123456789abcdef01234567'


def request_line(workers=2, selection='v4.service:0,2', cid=CID):
    return (f'{cid} mul 128 128 10 0 0 {workers} 16 20261017 normalized_random '
            f'fresh_operation 1 34359738368 1000000 2000000 {selection}\n')


def records(cid=CID, reps=(0, 2)):
    common = {'case_id': cid, 'implementation': 'v4.service'}
    result = [dict(common, kind='query', status='ok')]
    for rep in reps:
        result += [dict(common, kind='result', rep=rep),
                   dict(common, kind='output_check', rep=rep, oracle='residue', output_fingerprint='0000000000000000'),
                   dict(common, kind='sample', rep=rep, status='ok', verified=True, ns_per_call=123.5,
                        cpu_before=12, cpu_after=12)]
    return result + [{'kind': 'end', 'status': 'done'}]


class RecordTests(unittest.TestCase):
    def setUp(self):
        temp = ROOT / 'build/tmp'
        temp.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='mt-records-tests-', dir=temp)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.request = self.root / 'requests.tsv'
        self.request.write_text(request_line())
        self.schema = mt_records.parse_requests(self.request, 2)
        self.output = self.root / 'a_01.out'

    def write_output(self, rows, path=None):
        path = path or self.output
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return path

    def test_exact_nonconsecutive_repetitions_are_preserved(self):
        self.assertEqual(self.schema[CID]['reps'], (0, 2))
        self.assertEqual(self.schema[CID]['implementation'], 'v4.service')
        before = self.request.read_bytes()
        result = mt_records.validate_output(self.write_output(records()), self.schema)
        self.assertEqual(result['samples'], 2)
        self.assertEqual(result['queries'], 1)
        self.assertEqual(self.request.read_bytes(), before)

    def test_ordered_controller_cpu_must_match_every_sample(self):
        rows = records()
        for row in rows:
            if row['kind'] == 'sample':
                row.update(cpu_before=13, cpu_after=13)
        mt_records.validate_output(self.write_output(rows), self.schema, controller_cpu=13)
        with self.assertRaisesRegex(ValueError, 'controller CPU'):
            mt_records.validate_output(self.output, self.schema, controller_cpu=12)

    def test_request_rejects_duplicate_ids_reps_or_multiple_implementations(self):
        invalid = [request_line() * 2, request_line(selection='v4.service:0,0'),
                   request_line(selection='v4.service:0;v4.service.alt:0'),
                   request_line(selection='v4.service:'), request_line(selection='v4.service:0,,2'),
                   request_line(selection='v4.service:1024'), request_line(selection=':0')]
        for text in invalid:
            with self.subTest(text=text):
                self.request.write_text(text)
                with self.assertRaises(ValueError):
                    mt_records.parse_requests(self.request, 2)
                self.assertEqual(self.request.read_text(), text)

    def test_request_rejects_worker_mismatch_and_trailing_fields(self):
        for text in (request_line(workers=1), request_line().rstrip() + ' gmp junk\n', '',
                     request_line(cid='not-a-driver-case-id')):
            with self.subTest(text=text):
                self.request.write_text(text)
                with self.assertRaises(ValueError):
                    mt_records.parse_requests(self.request, 2)

    def test_exit_zero_style_unsupported_query_cannot_pass_with_end_done(self):
        for status in ('unsupported', 'resource_refused', 'failed'):
            with self.subTest(status=status):
                rows = [dict(records()[0], status=status), {'kind': 'end', 'status': 'done'}]
                with self.assertRaisesRegex(ValueError, 'query refused'):
                    mt_records.validate_output(self.write_output(rows), self.schema)

    def test_missing_any_required_record_is_not_silently_intersected(self):
        for kind in ('query', 'result', 'output_check', 'sample'):
            with self.subTest(kind=kind):
                rows = records()
                rows.pop(next(i for i, row in enumerate(rows) if row['kind'] == kind))
                with self.assertRaisesRegex(ValueError, 'coverage'):
                    mt_records.validate_output(self.write_output(rows), self.schema)

    def test_duplicate_any_required_record_is_rejected(self):
        for kind in ('query', 'result', 'output_check', 'sample'):
            with self.subTest(kind=kind):
                rows = records()
                rows.insert(-1, next(row.copy() for row in rows if row['kind'] == kind))
                with self.assertRaisesRegex(ValueError, 'duplicate'):
                    mt_records.validate_output(self.write_output(rows), self.schema)

    def test_sample_requires_exact_implementation_and_verified_true(self):
        for changes in ({'implementation': 'v4.service.alt'}, {'verified': False}, {'verified': 1},
                        {'verified': None}, {'status': 'wrong'}, {'status': None}):
            with self.subTest(changes=changes):
                rows = records(); rows[3].update(changes)
                with self.assertRaises(ValueError):
                    mt_records.validate_output(self.write_output(rows), self.schema)

    def test_sample_time_rejects_bool_nonfinite_zero_and_negative(self):
        for ns in (True, False, float('nan'), float('inf'), 0, -1, '100'):
            with self.subTest(ns=ns):
                rows = records(); rows[3]['ns_per_call'] = ns
                with self.assertRaises(ValueError):
                    mt_records.validate_output(self.write_output(rows), self.schema)

    def test_repetition_must_be_an_exact_requested_integer(self):
        for rep in (True, 0.0, '0', 1, 3):
            with self.subTest(rep=rep):
                rows = records(); rows[3]['rep'] = rep
                with self.assertRaises(ValueError):
                    mt_records.validate_output(self.write_output(rows), self.schema)

    def test_unknown_case_fatal_and_unknown_kind_are_rejected(self):
        for row in ({'kind': 'fatal', 'message': 'bad'},
                    {'kind': 'mystery'}, dict(records()[0], case_id='f' * 24)):
            with self.subTest(row=row):
                rows = records(); rows.insert(-1, row)
                with self.assertRaises(ValueError):
                    mt_records.validate_output(self.write_output(rows), self.schema)

    def test_final_end_is_required_unique_done_and_terminal(self):
        variants = [records()[:-1], records() + [{'kind': 'end', 'status': 'done'}],
                    records()[:-1] + [{'kind': 'end', 'status': 'failed'}],
                    records() + [{'kind': 'fatal'}]]
        for rows in variants:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                mt_records.validate_output(self.write_output(rows), self.schema)

    def test_malformed_json_or_diagnostic_text_is_not_ignored(self):
        for text in ('not JSON\n', '{"kind":"query",\n', '{"kind":"query","kind":"sample"}\n'):
            with self.subTest(text=text):
                self.output.write_text(text)
                with self.assertRaises(ValueError):
                    mt_records.validate_output(self.output, self.schema)

    def make_run(self, cpus=None):
        cpus = [12, 13] if cpus is None else cpus
        self.request.write_text(request_line(workers=len(cpus)))
        names = []
        for r in (1, 2):
            for arm in 'ab':
                prefix = f'{arm}_{r:02d}'
                self.write_output(records(), self.root / (prefix + '.out'))
                name = prefix + '.process.json'; names.append(name)
                (self.root / name).write_text(json.dumps({'valid': True, 'cpus': cpus, 'rc': 0, 'returncode': 0,
                    'command': ['perf', '-o', str(self.root / (prefix + '.perf')), 'never-executed']}))
                (self.root / (prefix + '.perf')).write_text('deliberately unusable diagnostic cycles\n')
        return {'mode': 'cpu_set', 'metric': 'wall_ns', 'status': 'complete',
                'cpus': cpus, 'rounds': 2, 'processes': names}

    def test_complete_run_validates_all_samples_without_reading_cycles(self):
        for cpus in ([12, 13], [12]):
            with self.subTest(cpus=cpus):
                result = mt_records.validate_run(self.root, self.make_run(cpus))
                self.assertEqual(result['samples'], 8)
                self.assertEqual(result['samples_per_process'], 2)
                self.assertEqual(result['processes'], 4)
                self.assertEqual(result['metric'], 'wall_ns')

    def test_run_requires_rounds_and_exact_process_mapping(self):
        original = self.make_run()
        variants = []
        missing = original.copy(); missing.pop('rounds'); variants.append(missing)
        for rounds in (True, 0, 1, 3, 2.0): variants.append(dict(original, rounds=rounds))
        variants += [dict(original, processes=original['processes'][:-1]),
                     dict(original, processes=original['processes'][:-1] + [original['processes'][0]]),
                     dict(original, processes=['../escape.json'] + original['processes'][1:])]
        for metadata in variants:
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                mt_records.validate_run(self.root, metadata)

    def test_reversed_cpu_order_rejects_the_wrong_controller_in_samples(self):
        metadata = self.make_run([13, 12])
        with self.assertRaisesRegex(ValueError, 'controller CPU'):
            mt_records.validate_run(self.root, metadata)

    def test_run_missing_output_or_receipt_and_extra_round_are_rejected(self):
        metadata = self.make_run()
        for name in ('b_02.out', 'b_02.process.json'):
            path = self.root / name; before = path.read_bytes(); path.unlink()
            with self.subTest(name=name), self.assertRaises(ValueError):
                mt_records.validate_run(self.root, metadata)
            path.write_bytes(before)
        self.write_output(records(), self.root / 'a_03.out')
        with self.assertRaises(ValueError): mt_records.validate_run(self.root, metadata)

    def test_complete_run_cannot_hide_a_refused_or_missing_case(self):
        metadata = self.make_run()
        self.write_output([dict(records()[0], status='resource_refused'), {'kind': 'end', 'status': 'done'}],
                          self.root / 'b_02.out')
        with self.assertRaises(ValueError): mt_records.validate_run(self.root, metadata)

    def test_process_valid_cpu_exit_and_command_mapping_are_required(self):
        metadata = self.make_run(); path = self.root / 'a_01.process.json'
        original = json.loads(path.read_text())
        changes = [{'valid': False}, {'valid': 1}, {'rc': True}, {'rc': 1}, {'returncode': None},
                   {'cpus': [13, 12]}, {'cpus': [12.0, 13.0]},
                   {'command': ['perf', '-o', 'b_01.perf', 'not-executed']}]
        for change in changes:
            with self.subTest(change=change):
                path.write_text(json.dumps(dict(original, **change)))
                with self.assertRaises(ValueError): mt_records.validate_run(self.root, metadata)


if __name__ == '__main__':
    os.sched_setaffinity(0, {0, 1})
    unittest.main()
