# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read-only Linux topology and observed SMT-sibling activity for group runs.

CPU selection order is worker rank order. A physical core is identified by
(package_id, die_id, core_id), with the kernel's SMT sibling lists checked as
well. An L3 sharing domain is only a CCD proxy; neither it nor die_id is a
guaranteed hardware CCD identifier. No function writes sysfs or reserves CPUs.

Topology and /proc/stat are observations, not atomic reservations. In particular,
zero observed busy ticks cannot guarantee that a sibling stays idle. Callers
should reject zero-total-tick intervals if they require a meaningful observation
window. Offline siblings are retained in all_siblings/offline_siblings; a later
frequency-pin preflight must decide whether their required controls exist.
"""

import hashlib
import json
import re
from pathlib import Path


CPU_ROOT = Path('/sys/devices/system/cpu')
STAT_PATH = Path('/proc/stat')
_CPU_TOKEN = re.compile(r'([0-9]+)(?:-([0-9]+))?\Z')
_UINT = re.compile(r'[0-9]+\Z')
_STAT_CPU = re.compile(r'cpu([0-9]+)\Z')
_COUNTER_COUNT = 10


def parse_cpu_list(text):
    """Expand an explicit nonempty Linux-style list, preserving its rank order.

    Decimal numbers and ascending inclusive ranges are accepted. Whitespace
    around comma-separated tokens is ignored; duplicates, overlaps, empty
    tokens, and reversed ranges raise ValueError.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError('CPU list must be a nonempty string')
    result, seen = [], set()
    for token in text.strip().split(','):
        match = _CPU_TOKEN.fullmatch(token.strip())
        if match is None:
            raise ValueError(f'malformed CPU token: {token!r}')
        first = int(match.group(1))
        last = int(match.group(2)) if match.group(2) is not None else first
        if last < first:
            raise ValueError(f'reversed CPU range: {token!r}')
        for cpu in range(first, last + 1):
            if cpu in seen:
                raise ValueError(f'duplicate CPU: {cpu}')
            seen.add(cpu)
            result.append(cpu)
    return result


def _cpus(cpus, *, allow_empty=False):
    if isinstance(cpus, (str, bytes, dict, set, frozenset)):
        raise ValueError('cpus must be an ordered sequence of CPU integers')
    try:
        result = list(cpus)
    except TypeError as exc:
        raise ValueError('cpus must be an ordered sequence of CPU integers') from exc
    if not result and not allow_empty:
        raise ValueError('at least one CPU is required')
    if any(type(cpu) is not int or cpu < 0 for cpu in result):
        raise ValueError('CPU identifiers must be nonnegative integers')
    if len(set(result)) != len(result):
        raise ValueError('duplicate CPU identifiers')
    return result


def _read(path):
    try:
        return path.read_text(encoding='ascii').strip()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f'cannot read {path}: {exc}') from exc


def _uint(path):
    value = _read(path)
    if not _UINT.fullmatch(value):
        raise ValueError(f'invalid nonnegative integer in {path}: {value!r}')
    return int(value)


def _cpu_file(path):
    try:
        return sorted(parse_cpu_list(_read(path)))
    except ValueError as exc:
        raise ValueError(f'invalid CPU list in {path}: {exc}') from exc


def _identity(record):
    return record['package_id'], record['die_id'], record['core_id']


def _signature(snapshot):
    # Only this module's stable topology fields participate. A run plan can add
    # housekeeping, metrics, cool limits, etc. without changing this signature.
    fields = ('cpus', 'cpu_list', 'online_cpus', 'cores', 'idle_siblings',
              'all_siblings', 'offline_siblings', 'l3_domains', 'packages',
              'dies', 'cross_l3')
    payload = {field: snapshot[field] for field in fields}
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(',', ':')).encode('ascii')).hexdigest()


def topology(cpus, cpu_root=CPU_ROOT):
    """Return a JSON-compatible validated topology snapshot for selected CPUs.

    Required sysfs data: root online; package/die/core IDs and
    thread_siblings_list for each relevant online CPU; an unambiguous level-3
    Unified/Data cache shared_cpu_list. Optional per-CPU online files, when
    present, must agree with root online. Missing/invalid or inconsistent data
    raises ValueError, as does choosing two SMT threads of one physical core.

    cores follows selected rank order. All other CPU sets are sorted, except
    l3_domains follows first-selected-domain order and each selected_cpus keeps
    rank order. dies contains {package_id, die_id} pairs, not CCD identifiers.
    """
    cpus = _cpus(cpus)
    cpu_root = Path(cpu_root)
    online_list = _cpu_file(cpu_root / 'online')
    online = set(online_list)
    for cpu in cpus:
        if cpu not in online:
            raise ValueError(f'selected CPU {cpu} is offline or missing')

    records = {}

    def read_cpu(cpu):
        if cpu in records:
            return records[cpu]
        base = cpu_root / f'cpu{cpu}'
        if not base.is_dir():
            raise ValueError(f'missing online CPU directory: {base}')
        online_path = base / 'online'
        if online_path.exists() and _read(online_path) != '1':
            raise ValueError(f'inconsistent online status for CPU {cpu}')
        top = base / 'topology'
        record = {
            'cpu': cpu,
            'package_id': _uint(top / 'physical_package_id'),
            'die_id': _uint(top / 'die_id'),
            'core_id': _uint(top / 'core_id'),
            'thread_siblings': _cpu_file(top / 'thread_siblings_list'),
        }
        if cpu not in record['thread_siblings']:
            raise ValueError(f'CPU {cpu} is absent from its SMT sibling list')
        record['online_siblings'] = [s for s in record['thread_siblings'] if s in online]
        domains = set()
        cache = base / 'cache'
        try:
            indexes = sorted(cache.iterdir())
        except OSError as exc:
            raise ValueError(f'cannot read cache topology for CPU {cpu}: {exc}') from exc
        for index in indexes:
            if not re.fullmatch(r'index[0-9]+', index.name):
                continue
            if _uint(index / 'level') != 3:
                continue
            if _read(index / 'type') not in ('Unified', 'Data'):
                continue
            members = tuple(_cpu_file(index / 'shared_cpu_list'))
            if cpu not in members:
                raise ValueError(f'CPU {cpu} is absent from its L3 sharing list')
            domains.add(members)
        if len(domains) != 1:
            raise ValueError(f'CPU {cpu} requires one unambiguous L3 sharing domain')
        record['l3_cpus'] = list(next(iter(domains)))
        records[cpu] = record
        return record

    # Include online SMT and L3 peers so contradictory/asymmetric sysfs data is
    # rejected. Offline peers remain recorded, without assuming readable knobs.
    pending = set(cpus)
    while pending:
        cpu = min(pending)
        pending.remove(cpu)
        record = read_cpu(cpu)
        peers = set(record['thread_siblings']) | set(record['l3_cpus'])
        pending.update((peers & online) - records.keys())

    identities, sibling_members, l3_members = {}, {}, {}
    for cpu, record in records.items():
        identity = _identity(record)
        previous = identities.setdefault(identity, record['thread_siblings'])
        if previous != record['thread_siblings']:
            raise ValueError(f'inconsistent SMT lists for physical core {identity}')
        for sibling in record['thread_siblings']:
            owner = (identity, tuple(record['thread_siblings']))
            if sibling_members.setdefault(sibling, owner) != owner:
                raise ValueError(f'inconsistent SMT membership for CPU {sibling}')
        for sibling in record['online_siblings']:
            peer = records[sibling]
            if (_identity(peer) != identity or
                    peer['thread_siblings'] != record['thread_siblings'] or
                    peer['l3_cpus'] != record['l3_cpus']):
                raise ValueError(f'inconsistent SMT topology for CPUs {cpu} and {sibling}')
        for member in record['l3_cpus']:
            domain = tuple(record['l3_cpus'])
            if l3_members.setdefault(member, domain) != domain:
                raise ValueError(f'inconsistent L3 membership for CPU {member}')
            if member in online and records[member]['l3_cpus'] != record['l3_cpus']:
                raise ValueError(f'inconsistent L3 sharing for CPUs {cpu} and {member}')

    selected = [records[cpu] for cpu in cpus]
    for rank, record in enumerate(selected):
        for other in selected[:rank]:
            if (_identity(record) == _identity(other) or
                    record['cpu'] in other['thread_siblings'] or
                    other['cpu'] in record['thread_siblings']):
                raise ValueError(f'selected CPUs {other["cpu"]} and {record["cpu"]} share a physical core')

    all_siblings = sorted({s for record in selected for s in record['thread_siblings']})
    domains = []
    for record in selected:
        if any(domain['cpus'] == record['l3_cpus'] for domain in domains):
            continue
        members = record['l3_cpus']
        peers = [records[cpu] for cpu in members if cpu in online]
        domains.append({
            'cpus': members,
            'online_cpus': [cpu for cpu in members if cpu in online],
            'selected_cpus': [cpu for cpu in cpus if cpu in members],
            'packages': sorted({peer['package_id'] for peer in peers}),
            'dies': [{'package_id': package, 'die_id': die}
                     for package, die in sorted({(peer['package_id'], peer['die_id'])
                                                 for peer in peers})],
        })
    result = {
        'cpus': cpus,
        'cpu_list': ','.join(map(str, cpus)),
        'online_cpus': online_list,
        'cores': selected,
        'idle_siblings': [cpu for cpu in all_siblings if cpu in online and cpu not in cpus],
        'all_siblings': all_siblings,
        'offline_siblings': [cpu for cpu in all_siblings if cpu not in online],
        'l3_domains': domains,
        'packages': sorted({record['package_id'] for record in selected}),
        'dies': [{'package_id': package, 'die_id': die}
                 for package, die in sorted({(record['package_id'], record['die_id'])
                                             for record in selected})],
        'cross_l3': len(domains) > 1,
    }
    if _cpu_file(cpu_root / 'online') != online_list:
        raise ValueError('online CPUs changed while reading topology')
    result['signature'] = _signature(result)
    return result


def verify_topology(before, cpu_root=CPU_ROOT):
    """Re-read a plan's selected topology and reject changed topology/online set.

    Extra run-plan fields are ignored; the recorded stable fields must themselves
    still match the recorded signature. Return the fresh snapshot on success.
    """
    try:
        if not isinstance(before['signature'], str) or _signature(before) != before['signature']:
            raise ValueError('recorded topology signature is invalid')
        current = topology(before['cpus'], cpu_root=cpu_root)
        if current['signature'] != before['signature']:
            raise ValueError('CPU online set or selected topology changed')
    except (KeyError, TypeError) as exc:
        raise ValueError('incomplete recorded topology snapshot') from exc
    return current


def idle_snapshot(cpus, stat_path=STAT_PATH):
    """Read requested logical CPU counters, without waiting or changing affinity.

    Returns {cpus: [...], counters: {'CPU': [user, nice, system, idle, iowait,
    irq, softirq, steal, guest, guest_nice]}}. At least eight primary counters
    are required; missing guest fields become zero. Empty cpus is valid.
    """
    cpus = _cpus(cpus, allow_empty=True)
    if not cpus:
        return {'cpus': [], 'counters': {}}
    wanted = set(cpus)
    counters = {}
    for line in _read(Path(stat_path)).splitlines():
        fields = line.split()
        if not fields:
            continue
        match = _STAT_CPU.fullmatch(fields[0])
        if match is None or int(match.group(1)) not in wanted:
            continue
        cpu = int(match.group(1))
        if str(cpu) in counters:
            raise ValueError(f'duplicate /proc/stat entry for CPU {cpu}')
        values = fields[1:]
        if len(values) < 8 or any(not _UINT.fullmatch(value) for value in values):
            raise ValueError(f'invalid /proc/stat counters for CPU {cpu}')
        counts = [int(value) for value in values[:_COUNTER_COUNT]]
        counts.extend([0] * (_COUNTER_COUNT - len(counts)))
        counters[str(cpu)] = counts
    missing = wanted - {int(cpu) for cpu in counters}
    if missing:
        raise ValueError(f'missing /proc/stat CPUs: {sorted(missing)}')
    return {'cpus': cpus, 'counters': {str(cpu): counters[str(cpu)] for cpu in cpus}}


def _snapshot_counters(snapshot):
    try:
        cpus = _cpus(snapshot['cpus'], allow_empty=True)
        counters = snapshot['counters']
        if not isinstance(counters, dict) or set(counters) != {str(cpu) for cpu in cpus}:
            raise ValueError('snapshot CPU counters do not match its CPU list')
        for cpu in cpus:
            counts = counters[str(cpu)]
            if (not isinstance(counts, list) or len(counts) != _COUNTER_COUNT or
                    any(type(count) is not int or count < 0 for count in counts)):
                raise ValueError(f'invalid snapshot counters for CPU {cpu}')
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid CPU activity snapshot') from exc
    return cpus, counters


def idle_delta(before, after):
    """Report strict zero-observed-busy-tick idleness for matching snapshots.

    Returns {cpus, per_cpu: {'CPU': {busy_ticks, total_ticks, idle}}, all_idle}.
    Total sums user through steal only: guest time is already included in
    user/nice. Idle and iowait are excluded from busy. Every individual counter
    must be nondecreasing, including guest counters. No observed busy ticks is
    an accounting observation and does not reserve CPUs or promise future idle.
    """
    cpus, first = _snapshot_counters(before)
    after_cpus, last = _snapshot_counters(after)
    if cpus != after_cpus:
        raise ValueError('CPU activity snapshots have different CPU rank lists')
    per_cpu = {}
    for cpu in cpus:
        key = str(cpu)
        delta = [end - start for start, end in zip(first[key], last[key])]
        if any(value < 0 for value in delta):
            raise ValueError(f'CPU {cpu} activity counter regressed')
        total = sum(delta[:8])
        busy = total - delta[3] - delta[4]
        per_cpu[key] = {'busy_ticks': busy, 'total_ticks': total, 'idle': busy == 0}
    return {'cpus': cpus, 'per_cpu': per_cpu,
            'all_idle': all(record['idle'] for record in per_cpu.values())}
