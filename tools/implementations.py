#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Contract 03 "一份实现": every source file under src/ belongs to exactly one function family of config/families.json,
and docs/audit/implementations.md lists the families, what each implements and its files, for review. --check: fail if
a file is in no family or in two, or the document is stale."""
import argparse
import fnmatch
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/audit/implementations.md'
EXT = ('.cpp', '.hpp', '.h', '.c', '.inc', '.S', '.s')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    fams = json.loads((ROOT / 'config/families.json').read_text())['families']
    files = sorted(f for f in subprocess.run(['git', 'ls-files', 'src'], cwd=ROOT, capture_output=True, text=True,
                                             check=True).stdout.split() if f.endswith(EXT))
    files = [f for f in files if (ROOT / f).exists()]
    of, bad = {}, []
    for f in files:
        hit = [fm['name'] for fm in fams if any(fnmatch.fnmatch(f, g) for g in fm['files'])]
        if len(hit) != 1:
            bad.append(f'{f}: ' + ('in no family' if not hit else 'in ' + ', '.join(hit)))
        else:
            of.setdefault(hit[0], []).append(f)
    if bad:
        print('\n'.join(bad))
        sys.exit(f'implementations: {len(bad)} files not in exactly one family (config/families.json, contract 03)')
    out = ['# 函数家族与实现（生成，tools/implementations.py；契约 03 "一份实现"）', '',
           'src/ 下每个源文件恰好属于 config/families.json 的一个家族；每个家族写明它按函数、按级有哪些实现，并点出同一函数的',
           '第二份实现（现在没有）。新文件不归类，构建就失败。', '',
           f'{len(fams)} 个家族，{len(files)} 个文件。', '']
    for fm in fams:
        fs = of.get(fm['name'], [])
        out += [f'## {fm["name"]}（{len(fs)} 个文件）', '', fm['implementations'], '',
                ', '.join(f'`{f[4:]}`' for f in fs), '']
    doc = '\n'.join(out)
    if a.check:
        if not OUT.exists() or OUT.read_text() != doc:
            sys.exit(f'{OUT.relative_to(ROOT)} is stale: run tools/implementations.py')
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc)
    print(f'implementations: {len(files)} files in {len(fams)} families')


if __name__ == '__main__':
    main()
