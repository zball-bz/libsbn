#!/usr/bin/env python3
"""Hardware counters of y-cruncher's and v4's product, per part (README §7): input, middle (the butterflies and the
pointwise product), output.

usage: counters.py OUTDIR DISASSEMBLY op:n [op:n ...]
Each event set (4 events; 5 sampled events were multiplexed and under-counted) is sampled with one fixed period, so samples x
period = the event count; samples are attributed to functions (y-cruncher: the .eh_frame function table and the
instruction-mix kinds of ycsplit.py; v4: symbols) and divided by the loop's calls. Diagnostic only, CPU 3, both
benchmark locks held by the caller."""
import collections
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe  # noqa: E402
import ycsplit  # noqa: E402

PERIOD = 2000003  # keeps every set below perf_event_max_sample_rate (63000/s); 100003 was throttled
SETS = [  # 4 events per set: 5 sampled events under-counted (multiplexed); every set carries cycles as a check
    ['cycles', 'ex_ret_instr', 'ls_dispatch.ld_dispatch', 'ls_dispatch.store_dispatch'],
    ['cycles', 'fp_ops_retired_by_type.vector_add', 'fp_ops_retired_by_type.vector_sub',
     'fp_ops_retired_by_type.vector_mul'],
    ['cycles', 'fp_ops_retired_by_type.vector_mac', 'fp_ops_retired_by_type.vector_shuffle', 'ex_ret_ops'],
    ['cycles', 'ls_dmnd_fills_from_sys.all', 'ls_hw_pf_dc_fills.all', 'ex_no_retire.load_not_complete'],
]
V4_PARTS = {'pq16_input_stage_w': 'input', 'pq16_fwd_rec': 'middle', 'pq16_leaf_run': 'middle',
            'q_ileaf_group': 'middle', 'pq16_pointwise_ileaves': 'middle', 'pq16_inv_rec': 'middle',
            'pq16_conv_emit': 'output'}
YC_PARTS = {'butterflies': 'middle', 'first stage (int)': 'input', 'output conversion': 'output'}
YC_SPLIT = '0x5d40a0+546'  # 16-bit digits widened to int32 (README §6): input


def perf_args(events):
    return ['-c', str(PERIOD)] + [x for e in events for x in ('-e', e + ':u')]


def attribute(data, part_of):
    """{(part, function): {event: count}} from a perf.data file; refuses a throttled recording."""
    st = subprocess.run(['perf', 'report', '-i', data, '--stats'], capture_output=True, text=True).stdout
    if any('THROTTLE' in l and l.split(':')[1].split()[0] != '0' for l in st.splitlines() if 'THROTTLE events' in l):
        raise SystemExit('throttled samples in %s: raise PERIOD' % data)
    out = collections.defaultdict(collections.Counter)
    r = subprocess.run(['perf', 'script', '-i', data, '-F', 'event,ip,sym'], capture_output=True, text=True, check=True)
    for line in r.stdout.splitlines():
        p = line.split(None, 2)
        if len(p) < 2:
            continue
        ev = p[0].rstrip(':').replace(':u', '')
        part, fn = part_of(int(p[1], 16), p[2] if len(p) > 2 else '')
        out[(part, fn)][ev] += PERIOD
    return out


def yc_part_of(starts, rows, rows_dis, kinds):
    import bisect

    def f(ip, _sym):
        i = bisect.bisect_right(starts, ip) - 1
        if i < 0 or not rows[i][0] <= ip < rows[i][0] + rows[i][1]:
            return 'other', '?'
        name = '%#x+%d' % rows[i]
        if name not in kinds:
            kinds[name] = ycsplit.kind(ycsplit.mix(rows_dis, rows[i][0], rows[i][1]))
        return (('input' if name == YC_SPLIT else YC_PARTS.get(kinds[name], 'other')), name)
    return f


def v4_part_of(ip, sym):
    base = sym.split('(')[0].split('::')[-1].split('<')[0].strip()
    return V4_PARTS.get(base, 'other'), base


def main():
    outdir, dis = os.path.abspath(sys.argv[1]), sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    so = probe.build()
    v4 = os.path.join(probe.OUT, 'v4_probe')
    subprocess.run(['clang++', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-Isrc', '-march=x86-64-v4', '-madx',
                    '-mavx512ifma', '-mavx512vbmi', '-mavx512vbmi2', '-mavx512vpopcntdq', '-mpclmul', '-mvpclmulqdq',
                    '-mtune=znver5', '-std=c++20', '-fno-exceptions', '-fno-rtti', os.path.join(HERE, 'v4_probe.cpp'),
                    'build/native/libsbn4.a', '-pthread', '-o', v4], check=True, cwd=probe.V4)
    starts, rows = probe.functions()
    rows_dis = ycsplit.load(dis)
    kinds = {}
    result = {}
    for c in sys.argv[3:]:
        op, n = c.split(':')
        for lib in ('yc', 'v4'):
            acc = collections.defaultdict(collections.Counter)
            calls = 0
            for k, events in enumerate(SETS):
                d = os.path.join(outdir, '%s-%s-%s-set%d' % (lib, op, n, k))
                if lib == 'yc':
                    data, recs = probe.launch(so, d, op, int(n), perf_args(events))
                    loop = next(r for r in recs if r['kind'] == 'loop')
                    part_of = yc_part_of(starts, rows, rows_dis, kinds)
                else:
                    os.makedirs(d)
                    data = os.path.join(d, 'perf.data')
                    r = subprocess.run(['taskset', '-c', '3', 'perf', 'record', '-q', *perf_args(events), '-o', data,
                                        v4, op, n, str(probe.SECONDS)], capture_output=True, text=True, check=True)
                    loop = json.loads(r.stdout.strip().splitlines()[-1])
                    part_of = v4_part_of
                for key, cnt in attribute(data, part_of).items():
                    for ev, v in cnt.items():
                        acc[key][ev] += v / loop['calls'] / sum(ev in t for t in SETS)  # cycles: mean of the sets
                calls += loop['calls']
            result['%s %s %s' % (lib, op, n)] = {'%s|%s' % k: dict(v) for k, v in acc.items()}
            print(lib, op, n, 'done', flush=True)
    with open(os.path.join(outdir, 'counters.json'), 'w') as f:
        json.dump(result, f, indent=0)


if __name__ == '__main__':
    main()
