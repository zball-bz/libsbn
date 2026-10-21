# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read-only observations; frequency is diagnostic, never a time normalizer."""
import math
from pathlib import Path


def l3_cpus(plan):
    domains = plan.get('l3_domains')
    if not isinstance(domains, list) or not domains:
        raise ValueError('validated L3 domains are required')
    cpus = sorted({cpu for domain in domains for cpu in domain['cpus']})
    if any(type(cpu) is not int or cpu < 0 for cpu in cpus):
        raise ValueError('invalid L3 CPU identifier')
    if not set(plan['cpus']) <= set(cpus):
        raise ValueError('L3 domains do not cover the selected CPUs')
    return cpus


def busy_frequency(path):
    """Parse aggregate child perf stat -x, cycles/task-clock.

    These are scheduled process/thread counters, excluding the harness's
    pre/post idle period. They include scheduled runtime waits (e.g. MWAITX),
    and are not a per-core clock or arithmetic-only frequency measurement.
    """
    values, coverage = {}, {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split(',')
        if len(fields) < 3:
            continue
        event = fields[2].strip().split(':')[0]
        if event not in ('cycles', 'task-clock'):
            continue
        if event in values:
            raise ValueError(f'duplicate perf event: {event}')
        try:
            value = float(fields[0].strip())
            percent = float(fields[4].strip().rstrip('%')) if len(fields) > 4 and fields[4].strip() else 100.0
        except ValueError as exc:
            raise ValueError(f'unavailable perf counter: {event}') from exc
        if not math.isfinite(value) or value <= 0 or not math.isfinite(percent) or not 99 <= percent <= 100.01:
            raise ValueError(f'invalid or multiplexed perf counter: {event}')
        if event == 'task-clock':
            unit = fields[1].strip()
            if unit not in ('msec', 'ms'):
                raise ValueError(f'unexpected task-clock unit: {unit}')
        values[event], coverage[event] = value, percent
    if set(values) != {'cycles', 'task-clock'}:
        raise ValueError('both cycles and task-clock are required')
    return {'ghz': values['cycles'] / (values['task-clock'] * 1e6),
            'cycles': values['cycles'], 'task_clock_ms': values['task-clock'],
            'counter_running_percent': coverage, 'raw_path': str(Path(path).resolve()),
            'scope': 'scheduled child process and inherited threads; includes scheduled runtime waits',
            'excludes': 'harness pre/post idle sampling', 'normalizes_wall_time': False}


def neighbour_activity(delta, housekeeping):
    rows = delta['per_cpu']
    return {'cpus': delta['cpus'], 'per_cpu': rows,
            'busy_cpus': [int(cpu) for cpu, row in rows.items() if row['busy_ticks']],
            'housekeeping_overlap': [cpu for cpu in delta['cpus'] if cpu in housekeeping],
            'all_idle': delta['all_idle'],
            'scope': 'online L3 peers outside the selected CPU set; includes SMT siblings and housekeeping',
            'policy': 'record and flag; SMT siblings separately use bh whole-process >10% rejection and raw zero-busy quality flags'}
