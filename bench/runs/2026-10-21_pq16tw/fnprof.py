#!/usr/bin/env python3
"""Per-function hardware events per call of one v4 product (the loop probe), README §3.
usage: fnprof.py OUTDIR PROBE_BINARY op:n [op:n ...]
Event sets of 4 (each with cycles; 5 sampled events were multiplexed), period 2000003 (below the sample-rate limit);
samples x period / calls, attributed by symbol. Run under both benchmark locks."""
import collections
import json
import os
import re
import subprocess
import sys

PERIOD = 2000003
SETS = [
    ['cycles', 'ex_ret_instr', 'de_no_dispatch_per_slot.backend_stalls', 'de_no_dispatch_per_slot.no_ops_from_frontend'],
    ['cycles', 'ex_no_retire.not_complete', 'ex_no_retire.load_not_complete',
     'de_dispatch_stall_cycle_dynamic_tokens_part1.fp_sch_rsrc_stall'],
    ['cycles', 'de_dispatch_stall_cycle_dynamic_tokens_part1.store_queue_rsrc_stall',
     'de_dispatch_stall_cycle_dynamic_tokens_part1.load_queue_rsrc_stall', 'de_dispatch_stall_cycle_dynamic_tokens_part2.al_tokens'],
    ['cycles', 'fp_ops_retired_by_type.vector_shuffle', 'ls_dispatch.ld_dispatch', 'ls_dispatch.store_dispatch'],
]
SHORT = {'ex_ret_instr': 'instr', 'de_no_dispatch_per_slot.backend_stalls': 'be_slots',
         'de_no_dispatch_per_slot.no_ops_from_frontend': 'fe_slots', 'ex_no_retire.not_complete': 'nr_exec',
         'ex_no_retire.load_not_complete': 'nr_load', 'de_dispatch_stall_cycle_dynamic_tokens_part1.fp_sch_rsrc_stall': 'fp_sched',
         'de_dispatch_stall_cycle_dynamic_tokens_part1.store_queue_rsrc_stall': 'stq_full',
         'de_dispatch_stall_cycle_dynamic_tokens_part1.load_queue_rsrc_stall': 'ldq_full',
         'de_dispatch_stall_cycle_dynamic_tokens_part2.al_tokens': 'al_tok', 'fp_ops_retired_by_type.vector_shuffle': 'shuf',
         'ls_dispatch.ld_dispatch': 'loads', 'ls_dispatch.store_dispatch': 'stores', 'cycles': 'cycles'}


def main():
    out, probe = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for case in sys.argv[3:]:
        op, n = case.split(':')
        acc = collections.defaultdict(collections.Counter)
        for k, events in enumerate(SETS):
            data = os.path.join(out, '%s-%s-%d.data' % (op, n, k))
            r = subprocess.run(['taskset', '-c', '3', 'perf', 'record', '-q', '-c', str(PERIOD)] +
                               [x for e in events for x in ('-e', e + ':u')] + ['-o', data, probe, op, n, '2'],
                               capture_output=True, text=True, check=True)
            calls = json.loads(r.stdout.strip().splitlines()[-1])['calls']
            st = subprocess.run(['perf', 'report', '-i', data, '--stats'], capture_output=True, text=True).stdout
            if re.search(r'THROTTLE events:\s+[1-9]', st):
                raise SystemExit('throttled: ' + data)
            sc = subprocess.run(['perf', 'script', '-i', data, '-F', 'event,ip,sym'], capture_output=True, text=True,
                                check=True).stdout
            for line in sc.splitlines():
                p = line.split(None, 2)
                if len(p) < 2:
                    continue
                ev = p[0].rstrip(':').replace(':u', '')
                fn = re.sub(r'\(.*', '', p[2]).strip().split('::')[-1].split('<')[0] if len(p) > 2 else '?'
                acc[fn][SHORT[ev]] += PERIOD / calls / sum(ev in s for s in SETS)
        cols = ['cycles', 'instr', 'be_slots', 'fe_slots', 'nr_exec', 'nr_load', 'fp_sched', 'stq_full', 'ldq_full', 'al_tok',
                'shuf', 'loads', 'stores']
        print('== %s:%s (thousands per call; IPC; backend/frontend slots per cycle)' % (op, n))
        print('  %-24s' % 'function' + ''.join('%9s' % c for c in cols) + '    IPC  be/cyc')
        for fn, e in sorted(acc.items(), key=lambda kv: -kv[1]['cycles'])[:9]:
            print('  %-24s' % fn[:24] + ''.join('%9.1f' % (e[c] / 1000) for c in cols) +
                  '  %5.2f  %5.2f' % (e['instr'] / max(e['cycles'], 1), e['be_slots'] / max(e['cycles'], 1)))


if __name__ == '__main__':
    main()
