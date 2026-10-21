# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read-only pinned process specifications; no launch, Pin or file writes."""
import json
from pathlib import Path
import re


def process_specs(args):
    source = getattr(args, 'process_plan', None)
    if not source:
        command = list(args.cmd[1:] if args.cmd[:1] == ['--'] else args.cmd)
        repeats = getattr(args, 'repeat', 1)
        names = ['process'] if repeats == 1 else [f'process_{i:02d}' for i in range(1, repeats + 1)]
        return [{'name': name, 'command': command, 'requests': getattr(args, 'requests', None),
                 'multi_impl': bool(getattr(args, 'multi_impl', False)), 'env': {}} for name in names]
    if getattr(args, 'requests', None) or args.cmd or getattr(args, 'repeat', 1) != 1 or getattr(args, 'serial_driver', False):
        raise ValueError('--process-plan cannot be combined with a command, --requests, --repeat or --serial-driver')
    path = Path(source).resolve()
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or type(data.get('schema')) is not int or data['schema'] != 1:
        raise ValueError('process plan requires schema 1')
    items = data.get('processes')
    if not isinstance(items, list) or not items:
        raise ValueError('process plan requires a nonempty processes list')
    specs, seen = [], set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('process item must be an object')
        name = item.get('name')
        if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or
                name in seen or name in ('run', 'clock', 'process-plan')):
            raise ValueError('unsafe, duplicate or reserved process name')
        seen.add(name)
        command = item.get('command')
        if not isinstance(command, list) or not command or any(not isinstance(x, str) for x in command) or not command[0]:
            raise ValueError('process command must be a nonempty argv list')
        request = item.get('requests')
        if not isinstance(request, str) or not request:
            raise ValueError('each process-plan item requires requests')
        request = (path.parent / request).resolve()
        if command.count('--run') != 1 or command.index('--run') + 1 >= len(command):
            raise ValueError('process command requires one --run request argument')
        index = command.index('--run') + 1
        if (path.parent / command[index]).resolve() != request:
            raise ValueError('process requests and --run argument differ')
        command = list(command)
        command[index] = str(request)
        env = item.get('env', {})
        if (not isinstance(env, dict) or any(key not in ('SBN_PERF_IDLE_MODE',) or not isinstance(value, str)
                                             for key, value in env.items())):
            raise ValueError('process environment only accepts declared idle-policy fields')
        if env.get('SBN_PERF_IDLE_MODE', 'continuous') not in ('continuous', 'park'):
            raise ValueError('SBN_PERF_IDLE_MODE must be continuous or park')
        multiple = item.get('multi_impl', False)
        if type(multiple) is not bool:
            raise ValueError('multi_impl must be a boolean')
        specs.append({'name': name, 'command': command, 'requests': str(request),
                      'multi_impl': multiple, 'env': dict(env)})
    return specs
