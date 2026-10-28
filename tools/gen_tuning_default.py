#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate src/gen/tuning_default.hpp, the library's default tuning tables (plan/tuning.hpp),
from the newest bench/rules/tuning-*.bin: a blob the tuner wrote on the reference machine
(bench/ndjson/tune.cpp run, under bh). The blob's format, checksum and arrays are read here;
its vocabulary against the build and every entry against the envelope are checked by
tuning_gate. With no blob yet, a placeholder sends every total from 256 to NTT48.
--check: fail if the header is stale.
"""
import argparse
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'src/gen/tuning_default.hpp'
RULES = ROOT / 'bench/rules'
MAGIC, VERSION, HEADER = b'SBN4TUNE', 17, 128
SLOTS = ('mul_w2', 'sqr_w2', 'mul_w4', 'sqr_w4', 'mul_w8', 'sqr_w8')   # version 5: the width routes, blob order
LOW_SLOTS = ('mullo_w2', 'sqrlo_w2', 'mullo_w4', 'sqrlo_w4', 'mullo_w8', 'sqrlo_w8')   # version 6
MID_SLOTS = ('mulmid', 'mulmid_w2', 'mulmid_w4', 'mulmid_w8', 'mulmid_w16')   # versions 7 (the first four), 8
MID_TABLES = ('key', 'short', 'window')   # version 11: the narrow windows' bounds (before: the short side's)
MID_TIERS = ('small', 'pq16_ring', 'ntt48_ring', 'full', 'ntt48_middle', 'ntt48_middle_bailey', 'pq16_fold')
FP_SLOTS = ('fp_mul', 'fp_sqr', 'fp_inv', 'fp_rsqrt', 'fp_div', 'fp_sqrt')   # version 10, plan/tuning.hpp fp_route_op
UNBAL_SLOTS = ('unbal', 'unbal_w2', 'unbal_w4', 'unbal_w8', 'unbal_w16')   # version 12: the unbalanced products' routes
# (13: the rows' further ratio bands)
UNBAL_KERNELS = ('none', 'rows', 'u52', 'pq16', 'ntt48')
METHODS_ROWS = ('full', 'u52', 'mulders', 'rows')
PAD = {4: 2, 8: 7}
TIERS = ('small', 'u52', 'pq16', 'ntt48', 'pq16_fold')
METHODS = ('full', 'u52', 'mulders')
MAX = {4: 2 ** 32 - 1, 8: 2 ** 64 - 1}


def fnv(data):
    h = 0xcbf29ce484222325
    for b in data:
        h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return h


def pad8(n):
    return (n + 7) & ~7


def read_block(blob, at, entry, mullo=False, mid=False, fp=False, unbal=False, raw8=None):
    offset, length, count, kb, db = struct.unpack_from('<3HBB', blob, at)
    at += 8
    prefix = struct.unpack_from(f'<{length}H', blob, at)
    at += pad8(2 * length)
    key = struct.unpack_from(f'<{count + PAD[kb]}{"I" if kb == 4 else "Q"}', blob, at)
    at += pad8(kb * (count + PAD[kb]))
    if raw8:
        data = [struct.unpack_from(raw8, blob, at + 8 * i) for i in range(count)]
    elif fp:
        data = [struct.unpack_from('<BBBB', blob, at + 4 * i) for i in range(count)]
    elif unbal:
        data = [struct.unpack_from('<IBBBB', blob, at + 8 * i) for i in range(count)]
    elif mullo:
        data = [struct.unpack_from('<BB', blob, at + 4 * i) for i in range(count)]
    elif mid:
        data = [struct.unpack_from('<IBBBBIHH', blob, at + 16 * i) for i in range(count)]   # version 8: width 0
    elif entry:
        data = [struct.unpack_from('<IBBBB', blob, at + 8 * i) for i in range(count)]
    else:
        data = list(struct.unpack_from(f'<{count}I', blob, at))
    at += pad8(db * count)
    return {'head': (offset, length, count), 'kb': kb, 'prefix': prefix, 'key': key, 'data': data}, at


LOW_PLACEHOLDER = {'head': (24, 1, 1), 'kb': 4, 'prefix': (0,), 'key': (MAX[4],) * 3, 'data': [(0, 0)]}


def parse(blob):
    if blob[:8] != MAGIC:
        sys.exit('tuning blob: bad magic')
    version, size, vocabulary, checksum = struct.unpack_from('<IIQQ', blob, 8)
    machine = blob[32:96].split(b'\0', 1)[0].decode()
    routes = struct.unpack_from('<I', blob, 96)[0]
    mids = len(MID_SLOTS) if version >= 8 else len(MID_SLOTS) - 1 if version == 7 else 0
    want = 2 + (len(SLOTS) if version >= 5 else 0) + mids + (len(FP_SLOTS) if version >= 10 else 0) + \
        (len(UNBAL_SLOTS) if version >= 12 else 0) + (5 if version >= 17 else 1 if version >= 14 else 0)
    if version not in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, VERSION) or size != len(blob) or routes != want:
        sys.exit(f'tuning blob: bad header (version {version}, want {VERSION})')
    if fnv(blob[:24] + b'\0' * 8 + blob[32:]) != checksum:
        sys.exit('tuning blob: checksum mismatch')
    out, at = [], HEADER
    for _ in range(2):
        first = struct.unpack_from('<I', blob, at)[0]
        at += 8
        total, at = read_block(blob, at, True)
        short, at = read_block(blob, at, False)
        out.append({'first': first, 'total': total, 'short': short})
    lows = [LOW_PLACEHOLDER] * 2   # version 3: no short-product tables (every k: the full product)
    if version >= 4:
        lows = []
        for _ in range(2):
            low, at = read_block(blob, at, False, True)
            lows.append(low)
    widths = [None] * len(SLOTS)   # versions 3 and 4: no width routes (mul / sqr serve every width)
    if version >= 5:
        for k in range(len(SLOTS)):
            first, present = struct.unpack_from('<II', blob, at)
            at += 8
            if present:
                total, at = read_block(blob, at, True)
                short, at = read_block(blob, at, False)
                widths[k] = {'first': first, 'total': total, 'short': short}
    wlows = [None] * len(LOW_SLOTS)   # versions up to 5: no width short-product tables
    if version >= 6:
        for k in range(len(LOW_SLOTS)):
            _, present = struct.unpack_from('<II', blob, at)
            at += 8
            if present:
                wlows[k], at = read_block(blob, at, False, True)
    nmid = mids
    mids = [None] * len(MID_SLOTS)   # versions up to 6: no middle-product routes; 7: no width 16
    if version >= 7:
        for k in range(nmid):
            first, present, basecase_bn, _ = struct.unpack_from('<IIII', blob, at)
            at += 16
            if present:
                key, at = read_block(blob, at, False, mid=True)
                short, at = read_block(blob, at, False)
                window = short
                if version >= 11:
                    window, at = read_block(blob, at, False)
                mids[k] = {'first': first, 'basecase_bn': basecase_bn, 'key': key, 'short': short, 'window': window}
    fps = [None] * len(FP_SLOTS)   # versions up to 9: no fp routes (each operation's own rule)
    if version >= 10:
        for k in range(len(FP_SLOTS)):
            first, present, _, _ = struct.unpack_from('<IIII', blob, at)
            at += 16
            if present:
                key, at = read_block(blob, at, False, fp=True)
                fps[k] = {'first': first, 'key': key}
    unbals = [None] * len(UNBAL_SLOTS)   # versions up to 11: none (every product by its total)
    if version >= 12:
        for k in range(len(UNBAL_SLOTS)):
            _, present, nmore, _ = struct.unpack_from('<IIII', blob, at)
            at += 16
            if present:
                unbals[k], at = read_block(blob, at, False, unbal=True)
                count = unbals[k]['head'][2]
                unbals[k]['more_at'], unbals[k]['more'] = [], []
                if nmore:
                    unbals[k]['more_at'] = list(struct.unpack_from(f'<{count}H', blob, at))
                    at += pad8(2 * count)
                    unbals[k]['more'] = [struct.unpack_from('<IBBBB', blob, at + 8 * i) for i in range(nmore)]
                    at += 8 * nmore
    bcost = None   # versions up to 13: none (tuning::unbal plans every unbalanced product)
    if version >= 14:
        present, nshape, bn_lo, bn_hi = struct.unpack_from('<IIII', blob, at)
        at += 16
        if present:
            shapes = [struct.unpack_from('<II', blob, at + 8 * i) for i in range(nshape)]
            at += 8 * nshape
            frontier, at = read_block(blob, at, False, raw8='<BBBBI')
            holder, at = read_block(blob, at, False)
            total, at = read_block(blob, at, False, raw8='<ff')
            bcost = {'shapes': shapes, 'bn': (bn_lo, bn_hi), 'frontier': frontier, 'holder': holder, 'total': total}
            if version >= 15:   # the folded chunks
                bcost['fold'] = [struct.unpack_from('<IIII', blob, at + 16 * i) for i in range(nshape)]
                at += 16 * nshape
                bcost['fold_holder'], at = read_block(blob, at, False)
                bcost['mullo'], at = read_block(blob, at, False, raw8='<ff')
            if version >= 16:   # the NTT48 chunks' rows
                nrows, _ = struct.unpack_from('<II', blob, at)
                at += 8
                bcost['ntt'] = [struct.unpack_from('<13f13fII', blob, at + 112 * i) for i in range(nrows)]
                at += 112 * nrows
                bcost['ntt_row'], at = read_block(blob, at, False)
    bteam = [None] * 4   # versions up to 16: no cost planner on a team
    if version >= 17:
        for k in range(4):
            present, nshape, width, _ = struct.unpack_from('<IIII', blob, at)
            at += 16
            if present:
                shapes = [struct.unpack_from('<IIII', blob, at + 16 * i) for i in range(nshape)]
                at += 16 * nshape
                rh, at = read_block(blob, at, False)
                sh, at = read_block(blob, at, False)
                tot, at = read_block(blob, at, False, raw8='<ff')
                bteam[k] = {'width': width, 'shapes': shapes, 'round_holder': rh, 'split_holder': sh, 'total': tot}
    if bcost is not None:
        bcost['team'] = bteam
    if at != len(blob):
        sys.exit('tuning blob: size mismatch')
    return vocabulary, machine, out, lows, widths, wlows, mids, fps, unbals, bcost


def array(kind, name, values, per_line):
    lines = [f'inline constexpr {kind} {name}[] = {{']
    for i in range(0, len(values), per_line):
        lines.append('    ' + ' '.join(f'{v},' for v in values[i:i + per_line]))
    return lines + ['};']


def keys(values, kb):
    return [('UINT32_MAX' if v == MAX[4] else f'{v}u') for v in values] if kb == 4 else \
           [('UINT64_MAX' if v == MAX[8] else f'{v}ull') for v in values]


PLACEHOLDER = {'first': 256,
               'total': {'head': (64, 1, 1), 'kb': 4, 'prefix': (0,), 'key': (MAX[4],) * 3, 'data': [(0, 3, 0, 0, 0)]},
               'short': {'head': (56, 1, 1), 'kb': 4, 'prefix': (0,), 'key': (MAX[4],) * 3, 'data': [0]}}




def render(path):
    if path is None:
        vocabulary, machine, routes, lows = 0, 'placeholder', [PLACEHOLDER] * 2, [LOW_PLACEHOLDER] * 2
        widths, wlows, mids = [None] * len(SLOTS), [None] * len(LOW_SLOTS), [None] * len(MID_SLOTS)
        fps, unbals, bcost = [None] * len(FP_SLOTS), [None] * len(UNBAL_SLOTS), None
        source = 'a placeholder (no bench/rules/tuning-*.bin yet): every total from 256 to NTT48'
    else:
        vocabulary, machine, routes, lows, widths, wlows, mids, fps, unbals, bcost = parse(path.read_bytes())
        source = str(path.relative_to(ROOT))
    lines = ['// SPDX-License-Identifier: LGPL-3.0-or-later',
             f'// Generated by tools/gen_tuning_default.py from {source}; do not edit.',
             f'// The default tuning tables (plan/tuning.hpp, key tables), measured on: {machine}.',
             '#pragma once', '#include "plan/tuning.hpp"', '#include <cstdint>', '', 'namespace sbn4::gen {', '',
             f'inline constexpr const char *tuning_source = "{source if path else ""}";',
             f'inline constexpr uint64_t tuning_vocabulary = 0x{vocabulary:016x}ull;']
    for name, r in zip(('mul', 'sqr') + SLOTS, routes + widths):
        if r is None:
            continue
        lines.append(f'inline constexpr uint32_t tuning_{name}_first_total = {r["first"]};')
        for tab, kind in (('total', 'plan::tune_entry'), ('short', 'uint32_t')):
            b = r[tab]
            lines.append(f'inline constexpr uint16_t tuning_{name}_{tab}_head[3] = {{{", ".join(map(str, b["head"]))}}};   '
                         '// offset, classes, keys')
            lines += array('uint16_t', f'tuning_{name}_{tab}_prefix', list(b['prefix']), 16)
            if b['kb'] != 4:
                sys.exit('tuning blob: route tables have u32 keys')
            lines += array('uint32_t', f'tuning_{name}_{tab}_key', keys(b['key'], 4), 8)
            if tab == 'total':
                lines.append(f'// {{nfull, tier ({", ".join(f"{i} {t}" for i, t in enumerate(TIERS))}), radix, recipe, '
                             'bits | 0x80 balanced}')
                lines += array(kind, f'tuning_{name}_{tab}_data', [f'{{{a}, {b_}, {c}, {d}, {e}}}' for a, b_, c, d, e in b['data']], 4)
            else:
                lines += array(kind, f'tuning_{name}_{tab}_data', b['data'], 16)
    for name, b in zip(('mullo', 'sqrlo') + LOW_SLOTS, lows + wlows):
        if b is None:
            continue
        lines.append(f'inline constexpr uint16_t tuning_{name}_head[3] = {{{", ".join(map(str, b["head"]))}}};   '
                     '// offset, classes, keys')
        lines += array('uint16_t', f'tuning_{name}_prefix', list(b['prefix']), 16)
        lines += array('uint32_t', f'tuning_{name}_key', keys(b['key'], 4), 8)
        lines.append(f'// {{method ({", ".join(f"{i} {m}" for i, m in enumerate(METHODS_ROWS))}), beta percent}}')
        lines += array('plan::mullo_entry', f'tuning_{name}_data', [f'{{{m}, {beta}, {{0, 0}}}}' for m, beta in b['data']], 8)
    lines.append('// The width routes (plan/tuning.hpp tuning::mul_w / sqr_w); {} where the blob has none.')
    for name, r in zip(SLOTS, widths):
        if r is None:
            lines.append(f'inline constexpr plan::tune_route tuning_{name} = {{}};')
            continue
        t, s = f'tuning_{name}_total', f'tuning_{name}_short'
        lines.append(f'inline constexpr plan::tune_route tuning_{name} = {{tuning_{name}_first_total, '
                     f'{{{t}_head[0], {t}_head[1], {t}_head[2], 4, sizeof(plan::tune_entry), {t}_prefix, {t}_key, {t}_data}}, '
                     f'{{{s}_head[0], {s}_head[1], {s}_head[2], 4, 4, {s}_prefix, {s}_key, {s}_data}}}};')
    lines.append('// The width short-product tables (plan/tuning.hpp tuning::mullo_w / sqrlo_w); {} where the blob has none.')
    for name, b in zip(LOW_SLOTS, wlows):
        if b is None:
            lines.append(f'inline constexpr plan::mullo_table tuning_{name} = {{}};')
            continue
        lines.append(f'inline constexpr plan::mullo_table tuning_{name} = {{tuning_{name}_head[0], tuning_{name}_head[1], '
                     f'tuning_{name}_head[2], 4, sizeof(plan::mullo_entry), tuning_{name}_prefix, tuning_{name}_key, '
                     f'tuning_{name}_data}};')
    lines.append('// The middle product\'s routes (plan/tuning.hpp tuning::mulmid / mulmid_w); {} where the blob has none.')
    for name, r in zip(MID_SLOTS, mids):
        if r is None:
            lines.append(f'inline constexpr plan::mulmid_route tuning_{name} = {{}};')
            continue
        for tab in MID_TABLES:
            b = r[tab]
            lines.append(f'inline constexpr uint16_t tuning_{name}_{tab}_head[3] = {{{", ".join(map(str, b["head"]))}}};   '
                         '// offset, classes, keys')
            lines += array('uint16_t', f'tuning_{name}_{tab}_prefix', list(b['prefix']), 16)
            lines += array('uint32_t', f'tuning_{name}_{tab}_key', keys(b['key'], 4), 8)
            if tab == 'key':
                lines.append(f'// {{nfull, tier ({", ".join(f"{i} {t}" for i, t in enumerate(MID_TIERS))}), radix, recipe, '
                             'bits | 0x80 balanced, hi, np, width}')
                lines += array('plan::mulmid_entry', f'tuning_{name}_key_data',
                               [f'{{{a}, {b_}, {c}, {d}, {e}, {h}u, {q}, {w}}}' for a, b_, c, d, e, h, q, w in b['data']], 3)
            else:
                lines += array('uint32_t', f'tuning_{name}_{tab}_data', b['data'], 16)
        k, s, w = (f'tuning_{name}_{tab}' for tab in MID_TABLES)
        lines.append(f'inline constexpr plan::mulmid_route tuning_{name} = {{{r["first"]}, {r["basecase_bn"]}, '
                     f'{{{k}_head[0], {k}_head[1], {k}_head[2], 4, sizeof(plan::mulmid_entry), {k}_prefix, {k}_key, {k}_data}}, '
                     f'{{{s}_head[0], {s}_head[1], {s}_head[2], 4, 4, {s}_prefix, {s}_key, {s}_data}}, '
                     f'{{{w}_head[0], {w}_head[1], {w}_head[2], 4, 4, {w}_prefix, {w}_key, {w}_data}}}};')
    lines.append('// The fp operations\' routes (plan/tuning.hpp tuning::fp, plan/fp.hpp fp_method); {} where the blob has none.')
    for name, r in zip(FP_SLOTS, fps):
        if r is None:
            lines.append(f'inline constexpr plan::fp_route tuning_{name} = {{}};')
            continue
        b, k = r['key'], f'tuning_{name}_key'
        lines.append(f'inline constexpr uint16_t {k}_head[3] = {{{", ".join(map(str, b["head"]))}}};   // offset, classes, keys')
        lines += array('uint16_t', f'{k}_prefix', list(b['prefix']), 16)
        lines += array('uint32_t', f'{k}_key', keys(b['key'], 4), 8)
        lines.append('// {method, parameters}')
        lines += array('plan::fp_entry', f'{k}_data', [f'{{{m}, {{{a}, {b_}, {c}}}}}' for m, a, b_, c in b['data']], 8)
        lines.append(f'inline constexpr plan::fp_route tuning_{name} = {{{r["first"]}, '
                     f'{{{k}_head[0], {k}_head[1], {k}_head[2], 4, sizeof(plan::fp_entry), {k}_prefix, {k}_key, {k}_data}}}};')
    lines.append('// The unbalanced products\' routes (plan/tuning.hpp tuning::unbal / unbal_w); {} where the blob has none.')
    for name, b in zip(UNBAL_SLOTS, unbals):
        if b is None:
            lines.append(f'inline constexpr plan::unbal_table tuning_{name} = {{}};')
            continue
        k = f'tuning_{name}'
        lines.append(f'inline constexpr uint16_t {k}_head[3] = {{{", ".join(map(str, b["head"]))}}};   // offset, classes, keys')
        lines += array('uint16_t', f'{k}_prefix', list(b['prefix']), 16)
        lines += array('uint32_t', f'{k}_key', keys(b['key'], 4), 8)
        lines.append(f'// {{ratio16, kernel ({", ".join(f"{i} {t}" for i, t in enumerate(UNBAL_KERNELS))}), m, team, '
                     'further bands}')
        lines += array('plan::unbal_entry', f'{k}_data', [f'{{{r}u, {kk}, {m}, {t}, {z}}}' for r, kk, m, t, z in b['data']], 4)
        row = f'{{{k}_head[0], {k}_head[1], {k}_head[2], 4, sizeof(plan::unbal_entry), {k}_prefix, {k}_key, {k}_data}}'
        if not b['more']:
            lines.append(f'inline constexpr plan::unbal_table tuning_{name} = {{{row}}};')
            continue
        lines.append('// by row: its first further band')
        lines += array('uint16_t', f'{k}_more_at', b['more_at'], 16)
        lines.append('// the further bands, by row: {ratio16, kernel, m, team, 0}')
        lines += array('plan::unbal_entry', f'{k}_more', [f'{{{r}u, {kk}, {m}, {t}, {z}}}' for r, kk, m, t, z in b['more']], 4)
        lines.append(f'inline constexpr plan::unbal_table tuning_{name} = {{{row}, {k}_more_at, {k}_more, {len(b["more"])}}};')
    lines.append('// The cost-planned blocked products (plan/tuning.hpp tuning::bcost); {} where the blob has none.')
    if bcost is None:
        lines.append('inline constexpr plan::blocked_costs tuning_bcost = {};')
    else:
        k = 'tuning_bcost'
        lines.append('// per admitted shape (gen::pq16_envelope_worst order): {apply ns, forward ns}')
        lines += array('plan::blocked_shape_cost', f'{k}_shape', [f'{{{a}u, {f}u}}' for a, f in bcost['shapes']], 6)
        tabs = []
        line = lambda d: f'{{{d[0]!r}f, {d[1]!r}f}}'
        blocks = [('frontier', bcost['frontier'], 'plan::blocked_frontier', lambda d: f'{{{{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, {d[4]}u}}'),
                  ('holder', bcost['holder'], 'uint32_t', lambda d: f'{d}u'), ('total', bcost['total'], 'plan::cost_line', line)]
        if 'fold' in bcost:
            lines.append('// per admitted shape: its folded chunks {base ns, ring, longest total, 0}')
            lines += array('plan::blocked_fold_cost', f'{k}_fold', [f'{{{b}u, {r}u, {h}u, {z}u}}' for b, r, h, z in bcost['fold']], 4)
            blocks += [('fold_holder', bcost['fold_holder'], 'uint32_t', lambda d: f'{d}u'), ('mullo', bcost['mullo'], 'plan::cost_line', line)]
        for name, tab, kind, fmt in blocks:
            t = f'{k}_{name}'
            lines.append(f'inline constexpr uint16_t {t}_head[3] = {{{", ".join(map(str, tab["head"]))}}};   // offset, classes, keys')
            lines += array('uint16_t', f'{t}_prefix', list(tab['prefix']), 16)
            lines += array('uint32_t', f'{t}_key', keys(tab['key'], 4), 8)
            lines += array(kind, f'{t}_data', [fmt(d) for d in tab['data']], 4)
            tabs.append(f'{{{t}_head[0], {t}_head[1], {t}_head[2], 4, sizeof({kind}), {t}_prefix, {t}_key, {t}_data}}')
        if 'ntt' in bcost:
            rows = bcost['ntt']
            if rows:
                lines.append('// the NTT48 chunks per row: {apply ns per chunk limb at c / bn = 2^(j/2), forward ns per total limb, ratio16, bn}')
                lines += array('plan::blocked_ntt_row', f'{k}_ntt', ['{{%s}, {%s}, %du, %du}' % (', '.join(f'{v!r}f' for v in r[:13]), ', '.join(f'{v!r}f' for v in r[13:26]), r[26], r[27]) for r in rows], 1)
            t = f'{k}_ntt_row'
            tab = bcost['ntt_row']
            lines.append(f'inline constexpr uint16_t {t}_head[3] = {{{", ".join(map(str, tab["head"]))}}};   // offset, classes, keys')
            lines += array('uint16_t', f'{t}_prefix', list(tab['prefix']), 16)
            lines += array('uint32_t', f'{t}_key', keys(tab['key'], 4), 8)
            lines += array('uint32_t', f'{t}_data', [f'{d}u' for d in tab['data']], 4)
            tabs.append(f'{k}_ntt' if rows else 'nullptr')
            tabs.append(f'{len(rows)}u')
            tabs.append(f'{{{t}_head[0], {t}_head[1], {t}_head[2], 4, sizeof(uint32_t), {t}_prefix, {t}_key, {t}_data}}')
        if 'fold' in bcost:
            tabs.insert(3, f'{k}_fold')
        lines.append(f'inline constexpr plan::blocked_costs tuning_bcost = {{{k}_shape, {len(bcost["shapes"])}u, '
                     f'{bcost["bn"][0]}u, {bcost["bn"][1]}u, {", ".join(tabs)}}};')
    lines.append('// The cost planner on a team by width class (plan/tuning.hpp tuning::bcost_w); {} where the blob has none.')
    team = bcost.get('team', [None] * 4) if bcost is not None else [None] * 4
    for name, w in zip(('w2', 'w4', 'w8', 'w16'), team):
        k = f'tuning_bcost_{name}'
        if w is None:
            lines.append(f'inline constexpr plan::blocked_team_costs {k} = {{}};')
            continue
        lines.append(f'// per admitted shape: {{a round of whole chunks per rank ns, its rest ns, each chunk on the team ns, its rest ns}}')
        lines += array('plan::blocked_team_cost', f'{k}_shape', [f'{{{a}u, {b}u, {c}u, {d}u}}' for a, b, c, d in w['shapes']], 4)
        tabs = []
        for tname, tab, kind, fmt in (('round_holder', w['round_holder'], 'uint32_t', lambda d: f'{d}u'),
                                      ('split_holder', w['split_holder'], 'uint32_t', lambda d: f'{d}u'),
                                      ('total', w['total'], 'plan::cost_line', lambda d: f'{{{d[0]!r}f, {d[1]!r}f}}')):
            t = f'{k}_{tname}'
            lines.append(f'inline constexpr uint16_t {t}_head[3] = {{{", ".join(map(str, tab["head"]))}}};   // offset, classes, keys')
            lines += array('uint16_t', f'{t}_prefix', list(tab['prefix']), 16)
            lines += array('uint32_t', f'{t}_key', keys(tab['key'], 4), 8)
            lines += array(kind, f'{t}_data', [fmt(d) for d in tab['data']], 4)
            tabs.append(f'{{{t}_head[0], {t}_head[1], {t}_head[2], 4, sizeof({kind}), {t}_prefix, {t}_key, {t}_data}}')
        lines.append(f'inline constexpr plan::blocked_team_costs {k} = {{{k}_shape, {w["width"]}u, {", ".join(tabs)}}};')
    lines += ['', '}  // namespace sbn4::gen', '']
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    files = sorted(RULES.glob('tuning-*.bin'))
    text = render(files[-1] if files else None)
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            sys.exit('src/gen/tuning_default.hpp is stale: run tools/gen_tuning_default.py')
        print('OK: default tuning tables')
        return
    OUT.write_text(text)
    print(f'wrote {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
