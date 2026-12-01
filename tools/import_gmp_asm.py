#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Import the GMP-derived word kernels from v3 with their upstream notices restored.

v3 kept the m4-expanded GAS text of six GMP 6.3.0 kernels but lost the GMP copyright
headers (the m4 comment lines became blank lines). This tool re-derives each v4 file
from the v3 file and the GMP donor: the donor's notice (its dnl header, verbatim) on top,
the v3 instructions unchanged except for the symbol prefix sbn3i_ -> sbn4_, and the
leading blank lines dropped. Every input is pinned by sha256 in IMPORTS; --check
verifies that the outputs match.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V3 = Path('/home/dev/bigint/libsbn_v3/src/core/x86_64')
GMP = Path('/home/dev/bigint/GIMP')    # GNU MP 6.3.0 source tree
OUT = ROOT / 'src/core/x86_64'
IMPORTS = [
    ('add_n.s', 'mpn/x86_64/aors_n.asm'),
    ('sub_n.s', 'mpn/x86_64/aors_n.asm'),
    ('mul_1.s', 'mpn/x86_64/zen/mul_1.asm'),
    ('addmul_1.s', 'mpn/x86_64/zen/aorsmul_1.asm'),
    ('submul_1.s', 'mpn/x86_64/zen/aorsmul_1.asm'),
    ('addmul_2.s', 'mpn/x86_64/coreihwl/addmul_2.asm'),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def notice(donor):
    """The donor's leading dnl block: title, contributors, copyright and license."""
    lines = []
    for line in donor.read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('dnl'):
            break
        lines.append(line[3:].removeprefix('  ').rstrip())
    while lines and lines[-1] == '':
        lines.pop()
    # The header ends with the license; drop the ABI and cycle tables that follow it.
    end = max(i for i, l in enumerate(lines) if 'gnu.org/licenses' in l)
    lines = lines[:end + 1]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def render(v3_name, donor_rel):
    donor = GMP / donor_rel
    head = ['# ' + l if l else '#' for l in notice(donor)]
    head += ['#',
             f'# Imported for libsbn v4 from GNU MP 6.3.0 {donor_rel}: the m4-expanded text kept by',
             f'# libsbn v3 (src/core/x86_64/{v3_name}), unchanged except for the symbol prefix',
             '# sbn3i_ -> sbn4_ and this restored notice. Provenance: src/core/x86_64/IMPORTS.json.',
             '']
    body = (V3 / v3_name).read_text().splitlines()
    while body and not body[0].strip():
        body.pop(0)
    body = [re.sub(r'\bsbn3i_', 'sbn4_', l) for l in body]
    return '\n'.join(head + body) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if not V3.is_dir() or not GMP.is_dir():
        sys.exit(f'provenance donor trees not present ({V3}, {GMP}); skipping/cannot verify upstream GMP import')
    record = []
    stale = []
    for v3_name, donor_rel in IMPORTS:
        text = render(v3_name, donor_rel)
        out = OUT / v3_name
        record.append({'output': str(out.relative_to(ROOT)), 'v3_source': str(V3 / v3_name),
                       'v3_sha256': sha(V3 / v3_name), 'gmp_donor': f'GNU MP 6.3.0 {donor_rel}',
                       'gmp_donor_sha256': sha(GMP / donor_rel),
                       'changes': ['upstream notice restored', 'symbol prefix sbn3i_ -> sbn4_',
                                   'leading blank lines removed']})
        if args.check:
            if not out.exists() or out.read_text() != text:
                stale.append(str(out.relative_to(ROOT)))
        else:
            out.write_text(text)
    rec_path = OUT / 'IMPORTS.json'
    rec_text = json.dumps({'schema': 1, 'tool': 'tools/import_gmp_asm.py', 'imports': record}, indent=1) + '\n'
    if args.check:
        if not rec_path.exists() or rec_path.read_text() != rec_text:
            stale.append(str(rec_path.relative_to(ROOT)))
        if stale:
            sys.exit(f'stale imports (run tools/import_gmp_asm.py): {stale}')
    else:
        rec_path.write_text(rec_text)


if __name__ == '__main__':
    main()
