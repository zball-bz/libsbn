#!/usr/bin/env python3
"""Per-function hardware events per product of the P0 prototype (sampling, 4 events per set, period 2000003).
usage: p0prof.py OUTDIR P0_BINARY op an C PAD [seconds] [new|cur]   (op mul|sqr; run under both benchmark locks)
cycles and calls come from the first event set (the other sets' cycles only anchor their sampling)."""
import collections
import os
import re
import subprocess
import sys

PERIOD = 2000003
SETS = [
    ['cycles', 'ex_ret_instr', 'de_no_dispatch_per_slot.backend_stalls', 'de_dispatch_stall_cycle_dynamic_tokens_part1.fp_sch_rsrc_stall'],
    ['cycles', 'ex_no_retire.load_not_complete', 'de_dispatch_stall_cycle_dynamic_tokens_part1.store_queue_rsrc_stall',
     'de_dispatch_stall_cycle_dynamic_tokens_part1.load_queue_rsrc_stall'],
    ['cycles', 'ls_any_fills_from_sys.local_l2', 'ls_any_fills_from_sys.local_ccx', 'ls_any_fills_from_sys.dram_io_all'],
    ['cycles', 'ls_l1_d_tlb_miss.all', 'ls_dispatch.ld_dispatch', 'ls_dispatch.store_dispatch'],
]
SHORT = {'ex_ret_instr': 'instr', 'de_no_dispatch_per_slot.backend_stalls': 'be_slots',
         'de_dispatch_stall_cycle_dynamic_tokens_part1.fp_sch_rsrc_stall': 'fp_sched',
         'ex_no_retire.load_not_complete': 'nr_load',
         'de_dispatch_stall_cycle_dynamic_tokens_part1.store_queue_rsrc_stall': 'stq_full',
         'de_dispatch_stall_cycle_dynamic_tokens_part1.load_queue_rsrc_stall': 'ldq_full',
         'ls_any_fills_from_sys.local_l2': 'fill_l2', 'ls_any_fills_from_sys.local_ccx': 'fill_l3',
         'ls_any_fills_from_sys.dram_io_all': 'fill_dram', 'ls_l1_d_tlb_miss.all': 'dtlb1',
         'ls_dispatch.ld_dispatch': 'loads', 'ls_dispatch.store_dispatch': 'stores', 'cycles': 'cycles'}


def main():
    out, p0, op, an, c, pad = sys.argv[1:7]
    secs = sys.argv[7] if len(sys.argv) > 7 else '3'
    os.makedirs(out, exist_ok=True)
    acc = collections.defaultdict(collections.Counter)
    calls = None
    env = dict(os.environ, P0_ONLY=sys.argv[8] if len(sys.argv) > 8 else 'new', P0_OP=op)
    for k, events in enumerate(SETS):
        data = os.path.join(out, 'p0-%s-%d.data' % (an, k))
        r = subprocess.run(['taskset', '-c', '3', 'perf', 'record', '-q', '-c', str(PERIOD)] +
                           [x for e in events for x in ('-e', e + ':u')] + ['-o', data, p0, 'time', an, c, pad, secs],
                           env=env, capture_output=True, text=True, check=True)
        if k == 0:
            calls = sum(int(x) for x in re.findall(r'calls (\d+)', r.stdout))
        rep = subprocess.run(['perf', 'report', '-i', data, '--stdio', '--no-children', '--sort', 'sym', '-n'],
                             capture_output=True, text=True, check=True).stdout
        ev = None
        for line in rep.splitlines():
            me = re.match(r"# Samples: .* of event '([^']+):u'", line)
            if me:
                ev = SHORT[me.group(1)]
                continue
            mm = re.match(r'\s*([\d.]+)%\s+(\d+)\s+\[\.\]\s+(.*)', line)
            if mm and ev and (ev != 'cycles' or k == 0):
                acc[mm.group(3).strip()][ev] += int(mm.group(2))
    names = ['cycles', 'instr', 'be_slots', 'fp_sched', 'nr_load', 'stq_full', 'ldq_full', 'fill_l2', 'fill_l3', 'fill_dram',
             'dtlb1', 'loads', 'stores']
    print('per product (samples x period / calls); calls = %d' % calls)
    print('%-40s' % 'function' + ''.join('%10s' % n for n in names) + '%7s' % 'IPC')
    total = collections.Counter()
    for cnt in acc.values():
        total.update(cnt)
    acc['TOTAL'] = total
    rows = sorted(acc.items(), key=lambda kv: -kv[1]['cycles'])
    for name, cnt in rows[:12]:
        if not cnt['cycles']:
            continue
        v = {n: cnt[n] * PERIOD / calls for n in names}
        short = re.sub(r'\(.*', '', name.replace('(anonymous namespace)::', ''))[-40:]
        print('%-40s' % short + ''.join('%10.0f' % v[n] for n in names) + '%7.2f' % (v['instr'] / max(v['cycles'], 1)))


main()
