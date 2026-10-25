# SPDX-License-Identifier: LGPL-3.0-or-later
"""Strict, read-only library A/B receipts for explicit CPU-set runs.

A successful child exit is insufficient: the driver can skip an unsupported
query and still print end/done. Require every requested repetition and verify
the complete run before the report's legacy median loader sees any records.
No clocks, processes, locks, frequency changes, or result writes occur here.
"""

import hashlib
import json
import math
from pathlib import Path
import re

_UINT = re.compile(r'[0-9]+\Z')
_IMPLEMENTATION = re.compile(r'[A-Za-z0-9_.-]+\Z')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(text, label):
    _require(bool(_UINT.fullmatch(text)), f'{label}: expected an unsigned decimal integer')
    return int(text)


def parse_requests(path, workers, allow_multiple=False):
    """Return case_id -> schema; reject rather than rewrite IDs or W1 requests.

The library A/B driver is perf_mul_v4 (mul/sqr) or perf_mulmid_v4 (mulmid), 17 standard TSV fields,
optionally the oracle field. Multiple implementations require explicit opt-in
for same-process pairing; the legacy A/B report remains single-implementation.
Repetition IDs need not be consecutive; their exact requested set is retained.
"""
    path = Path(path)
    _require(type(workers) is int and 1 <= workers <= 32, 'workers must be an integer in [1,32]')
    result = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        label = f'{path}:{line_number}'
        fields = line.split()
        _require(len(fields) in (17, 18), f'{label}: expected 17 request fields and an optional oracle')
        cid, operation = fields[:2]
        _require(len(cid) == 24, f'{label}: case_id must have the driver-required 24 characters')
        _require(cid not in result, f'{label}: duplicate case_id {cid}')
        _require(operation in ('mul', 'sqr', 'mulmid'), f'{label}: library A/B requires mul, sqr or mulmid')
        nums = {i: _integer(fields[i], f'{label} field {i}') for i in (2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15)}
        _require(0 < nums[2] <= 1 << 40 and 0 < nums[3] <= 1 << 40, f'{label}: invalid operand length')
        _require(operation != 'sqr' or nums[2] == nums[3], f'{label}: square operand lengths differ')
        _require(nums[5] <= 1 << 40 and nums[6] <= 1 << 46, f'{label}: request dimensions outside driver range')
        _require(nums[7] == workers, f'{label}: request workers must equal the CPU count ({workers})')
        _require(nums[8] in (1, 2, 4, 8, 16), f'{label}: invalid input count')
        _require(nums[12] > 0 and nums[13] > 0 and nums[14] > 0, f'{label}: reuse, budget and target must be positive')
        _require(nums[9] <= (1 << 64) - 1 and nums[13] <= (1 << 64) - 1,
                 f'{label}: integer field exceeds uint64')
        selection = fields[16]
        _require(allow_multiple or ';' not in selection,
                 f'{label}: exactly one implementation selection per case is required')
        implementations = {}
        for item in selection.split(';'):
            _require(item.count(':') == 1, f'{label}: malformed implementation selection')
            implementation, repeat_text = item.split(':')
            _require(bool(_IMPLEMENTATION.fullmatch(implementation)) and implementation not in implementations,
                     f'{label}: invalid or duplicate implementation name')
            reps = tuple(_integer(x, f'{label} repetition') for x in repeat_text.split(','))
            _require(reps and len(set(reps)) == len(reps) and max(reps) <= 1023,
                     f'{label}: duplicate or out-of-range repetitions')
            implementations[implementation] = reps
        implementation = next(iter(implementations))
        reps = implementations[implementation]
        _require(operation != 'mulmid' or nums[2] >= nums[3], f'{label}: middle product with an < bn')
        oracle = fields[17] if len(fields) == 18 else 'residue'
        # perf_mulmid_v4 checks the middle product's window against the full product's (oracle "window")
        _require(oracle == ('window' if operation == 'mulmid' else 'residue'),
                 f'{label}: unsupported oracle (mul/sqr: residue, mulmid: window)')
        result[cid] = {'implementation': implementation, 'reps': reps, 'workers': workers,
                       'implementations': implementations,
                       'operation': operation, 'an': nums[2], 'bn': nums[3], 'oracle': oracle,
                       'fields': tuple(fields)}
    _require(result, f'{path}: empty request set')
    return result


def _pairs_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f'duplicate JSON member {key!r}')
        result[key] = value
    return result


def _invalid_constant(text):
    raise ValueError(f'non-finite JSON number {text}')


def _json(text, label):
    try:
        return json.loads(text, object_pairs_hook=_pairs_object, parse_constant=_invalid_constant)
    except ValueError as exc:
        raise ValueError(f'{label}: invalid JSON: {exc}') from exc


def validate_output(path, requests, controller_cpu=None):
    """Require a successful query and result/check/verified sample for every pair."""
    path = Path(path)
    _require(isinstance(requests, dict) and requests, 'nonempty parsed requests are required')
    text = path.read_text()
    selections = {cid: entry.get('implementations', {entry['implementation']: entry['reps']})
                  for cid, entry in requests.items()}
    expected = {(cid, impl, rep) for cid, impls in selections.items()
                for impl, reps in impls.items() for rep in reps}
    expected_queries = {(cid, impl) for cid, impls in selections.items() for impl in impls}
    seen = {kind: set() for kind in ('query', 'result', 'output_check', 'sample')}
    ended = False
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        label = f'{path}:{number}'
        _require(not ended, f'{label}: records follow the final end/done')
        row = _json(line, label)
        _require(isinstance(row, dict), f'{label}: record must be an object')
        kind = row.get('kind')
        if kind == 'end':
            _require(row.get('status') == 'done', f'{label}: final status is not done')
            ended = True
            continue
        _require(kind != 'fatal', f'{label}: fatal driver record')
        _require(kind in seen, f'{label}: unexpected record kind {kind!r}')
        cid = row.get('case_id')
        _require(isinstance(cid, str) and cid in requests, f'{label}: extra or unknown case {cid!r}')
        entry = requests[cid]
        implementation = row.get('implementation')
        _require(isinstance(implementation, str) and implementation in selections[cid],
                 f'{label}: implementation mismatch for {cid}')
        if kind == 'query':
            _require(row.get('status') == 'ok', f'{label}: query refused/not ok for {cid}: {row.get("status")}')
            key = (cid, implementation)
        else:
            rep = row.get('rep')
            _require(type(rep) is int and (cid, implementation, rep) in expected,
                     f'{label}: unexpected repetition {cid}/{implementation}/{rep!r}')
            key = (cid, implementation, rep)
            if 'status' in row:
                _require(row['status'] == 'ok', f'{label}: failed {kind} status')
            if kind == 'sample':
                ns = row.get('ns_per_call')
                _require(row.get('status') == 'ok' and row.get('verified') is True,
                         f'{label}: sample is not ok and independently verified')
                _require(type(ns) in (int, float) and math.isfinite(ns) and ns > 0,
                         f'{label}: ns_per_call must be finite and positive, not bool')
                if controller_cpu is not None:
                    _require(type(row.get('cpu_before')) is int and type(row.get('cpu_after')) is int and
                             row['cpu_before'] == controller_cpu and row['cpu_after'] == controller_cpu,
                             f'{label}: controller CPU does not match the ordered CPU list')
            elif kind == 'output_check':
                _require(row.get('oracle') == entry['oracle'], f'{label}: output oracle mismatch')
                _require(isinstance(row.get('output_fingerprint'), str) and row['output_fingerprint'],
                         f'{label}: missing output fingerprint')
        _require(key not in seen[kind], f'{label}: duplicate {kind} for {key}')
        seen[kind].add(key)
    _require(ended, f'{path}: missing final unique end/done')
    _require(seen['query'] == expected_queries, f'{path}: query coverage is incomplete')
    for kind in ('result', 'output_check', 'sample'):
        _require(seen[kind] == expected, f'{path}: {kind} coverage is incomplete; expected {len(expected)}, got {len(seen[kind])}')
    return {'cases': len(requests), 'queries': len(seen['query']), 'samples': len(expected),
            'results': len(seen['result']), 'output_checks': len(seen['output_check']),
            'sha256': hashlib.sha256(text.encode()).hexdigest()}


def validate_run(directory, metadata):
    """Validate every A/B round, with exact output/process-receipt correspondence.

Perf files are diagnostic only: no cycle counts or GHz enter this validator.
The exact .out set and companion .process.json set must agree with `rounds` and
the metadata's unique `processes` list. Reports may never silently intersect
whatever samples happened to survive an incomplete run.
"""
    directory = Path(directory)
    _require(isinstance(metadata, dict) and metadata.get('mode') == 'cpu_set'
             and metadata.get('metric') == 'wall_ns' and metadata.get('status') == 'complete',
             'CPU-set report requires complete wall_ns run metadata')
    cpus, rounds = metadata.get('cpus'), metadata.get('rounds')
    _require(isinstance(cpus, list) and cpus and all(type(c) is int and c >= 0 for c in cpus)
             and len(set(cpus)) == len(cpus) and len(cpus) <= 32, 'invalid CPU set in run metadata')
    _require(type(rounds) is int and rounds > 0, 'run metadata requires a positive integer rounds count')
    requests = parse_requests(directory / 'requests.tsv', len(cpus))
    prefixes = [f'{arm}_{r:02d}' for r in range(1, rounds + 1) for arm in ('a', 'b')]
    outputs = {prefix + '.out' for prefix in prefixes}
    receipts = {prefix + '.process.json' for prefix in prefixes}
    names = metadata.get('processes')
    _require(isinstance(names, list) and all(isinstance(x, str) for x in names)
             and len(names) == len(set(names)) and set(names) == receipts,
             'run processes must map exactly once to every A/B round receipt')
    _require({p.name for p in directory.glob('[ab]_*.out')} == outputs, 'A/B output files missing or extra')
    _require({p.name for p in directory.glob('[ab]_*.process.json')} == receipts, 'A/B process receipts missing or extra')
    summaries = {}
    for prefix in prefixes:
        path = directory / (prefix + '.process.json')
        receipt = _json(path.read_text(), str(path))
        _require(isinstance(receipt, dict) and receipt.get('valid') is True,
                 f'{path}: process is not valid')
        process_cpus = receipt.get('cpus')
        _require(isinstance(process_cpus, list) and all(type(c) is int for c in process_cpus)
                 and process_cpus == cpus, f'{path}: process CPU set does not match run')
        _require(type(receipt.get('rc')) is int and receipt['rc'] == 0, f'{path}: process did not exit zero')
        if 'returncode' in receipt:
            _require(type(receipt['returncode']) is int and receipt['returncode'] == 0, f'{path}: bad returncode')
        if 'command' in receipt:
            command = receipt['command']
            _require(isinstance(command, list) and all(isinstance(x, str) for x in command)
                     and '-o' in command and command.index('-o') + 1 < len(command),
                     f'{path}: missing perf-output command mapping')
            _require(Path(command[command.index('-o') + 1]).name == prefix + '.perf',
                     f'{path}: command belongs to a different round')
        summaries[prefix] = validate_output(directory / (prefix + '.out'), requests, controller_cpu=cpus[0])
    samples = sum(summary['samples'] for summary in summaries.values())
    return {'cases': len(requests), 'rounds': rounds, 'processes': len(prefixes), 'samples': samples,
            'samples_per_process': sum(len(entry['reps']) for entry in requests.values()),
            'metric': 'wall_ns', 'outputs': summaries}
