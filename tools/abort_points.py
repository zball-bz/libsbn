#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Contract 02 "abort 审计": every abort point of the library names what it guards, and the list is reviewed.
Generates docs/audit/abort-points.md from src/ (third_party excluded):
  invariant     SBN4_INVARIANT / SBN4_CHECKED_INVARIANT (common/check.hpp): a library defect, every build (the checked
                variant in checked builds); the name is the message argument. SBN4_FRAME_RETIRED (common/frame.hpp): the
                invariant a child frame's retirement checks, named by the macro (FIXED_NAMES)
  precondition  SBN4_REQUIRE: the caller's precondition, checked builds only (release: undefined behaviour, contracts
                01 and 03); the name is the message argument
  trap          ud2 in assembly, __builtin_trap, std::abort: a comment on the line (or the three lines above) starting
                "invariant:", "precondition:" or "abort:" names it
Per file the names and their counts (no line numbers: the list changes only when a point is added, removed or renamed).
--check: fail if a point has no name or the document is stale."""
import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/audit/abort-points.md'
MACROS = {'SBN4_INVARIANT': 'invariant', 'SBN4_CHECKED_INVARIANT': 'invariant', 'SBN4_REQUIRE': 'precondition'}
MACROS['SBN4_FRAME_RETIRED'] = 'invariant'
FIXED_NAMES = {'SBN4_FRAME_RETIRED': 'a child frame within its bytes when it retires'}   # (the message in frame.hpp)
MACRO = re.compile(r'\b(SBN4_INVARIANT|SBN4_CHECKED_INVARIANT|SBN4_REQUIRE|SBN4_FRAME_RETIRED)\s*\(')
TRAP_C = re.compile(r'\b(__builtin_trap\s*\(\s*\)|std::abort\s*\(\s*\)|(?<![\w:])abort\s*\(\s*\))')
TRAP_ASM = re.compile(r'^\s*ud2\b')
NOTE = re.compile(r'(?:#|//)\s*(invariant|precondition|abort):\s*(.+?)\s*(?:\*/)?$')
SKIP = {'src/common/check.hpp', 'src/common/check.cpp'}


def args_of(s, i):
    """the macro call's arguments from s[i] (just past '('): split at top-level commas, strings respected"""
    depth, out, cur, j, n = 0, [], [], i, len(s)
    while j < n:
        c = s[j]
        if c in '"\'':
            q, k = c, j + 1
            while k < n and s[k] != q:
                k += 2 if s[k] == '\\' else 1
            cur.append(s[j:k + 1])
            j = k + 1
            continue
        if c in '([{':
            depth += 1
        elif c in ')]}':
            if depth == 0:
                out.append(''.join(cur).strip())
                return out
            depth -= 1
        elif c == ',' and depth == 0:
            out.append(''.join(cur).strip())
            cur = []
            j += 1
            continue
        cur.append(c)
        j += 1
    return out


def name_of(arg):
    lits = re.findall(r'"((?:[^"\\]|\\.)*)"', arg)
    if lits:
        return ''.join(lits).strip()
    return arg.strip()   # (not a literal: the expression, e.g. a forwarded message)


def scan():
    points, unnamed = {}, []
    for dirpath, _, files in os.walk(ROOT / 'src'):
        for f in sorted(files):
            if not f.endswith(('.cpp', '.hpp', '.h', '.c', '.inc', '.S', '.s')):
                continue
            p = Path(dirpath) / f
            rel = str(p.relative_to(ROOT))
            if rel in SKIP:
                continue
            text = p.read_text(errors='replace')
            lines = text.split('\n')
            got = Counter()
            if f.endswith(('.S', '.s')):
                for k, ln in enumerate(lines):
                    if TRAP_ASM.match(ln):
                        m = NOTE.search(ln)
                        if not m:
                            unnamed.append(f'{rel}:{k + 1}: ud2 without "# invariant:" / "# precondition:"')
                            continue
                        got[('trap', f'{m.group(1)}: {m.group(2)}')] += 1
            else:
                code = re.sub(r'//[^\n]*', lambda m: ' ' * len(m.group(0)), text)   # (positions kept)
                for m in MACRO.finditer(code):
                    if code[:m.start()].rstrip().endswith('#define') or re.search(r'#\s*define\s+\w+\([^)]*\)\s*$',
                                                                                    code[:m.start()].split('\n')[-1]):
                        continue   # (a macro definition forwarding its own message)
                    line = code.count('\n', 0, m.start()) + 1
                    if re.match(r'\s*#\s*define\b', lines[line - 1]):
                        continue
                    a = args_of(code, m.end())
                    nm = FIXED_NAMES.get(m.group(1)) or (name_of(a[-1]) if len(a) >= 2 else '')
                    if not nm:
                        unnamed.append(f'{rel}:{line}: {m.group(1)} without a message')
                        continue
                    got[(MACROS[m.group(1)], nm)] += 1
                for k, ln in enumerate(lines):
                    c = re.sub(r'//.*', '', ln)
                    if TRAP_C.search(c) and not re.match(r'\s*#\s*define\b', ln):
                        note = None
                        for back in range(0, 4):
                            if k - back >= 0:
                                note = NOTE.search(lines[k - back])
                                if note:
                                    break
                        if not note:
                            unnamed.append(f'{rel}:{k + 1}: {TRAP_C.search(c).group(1)} without "// abort:" / "// invariant:"')
                            continue
                        got[('trap', f'{note.group(1)}: {note.group(2)}')] += 1
            if got:
                points[rel] = got
    return points, unnamed


def document(points):
    tot = Counter()
    for got in points.values():
        for (kind, _), c in got.items():
            tot[kind] += c
    out = ['# 库的 abort 点（生成，tools/abort_points.py；契约 02 "abort 审计"）', '',
           '每个 abort 点都标明它守护什么：invariant（库的缺陷，每种构建都查）、precondition（调用者的前置条件，只在 checked',
           '构建里查；release 里违反是未定义行为，契约 01、03）、trap（汇编的 ud2、__builtin_trap、std::abort，旁边的注释写明）。',
           '按文件列出名字和次数，不带行号。', '',
           f'合计：invariant {tot["invariant"]}，precondition {tot["precondition"]}，trap {tot["trap"]}，'
           f'{len(points)} 个文件。', '']
    for rel in sorted(points):
        out.append(f'## {rel}')
        out.append('')
        for (kind, nm), c in sorted(points[rel].items()):
            nm1 = nm.replace('|', '\\|')
            out.append(f'- {kind}: {nm1}' + (f' (×{c})' if c > 1 else ''))
        out.append('')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    points, unnamed = scan()
    if unnamed:
        print('\n'.join(unnamed))
        sys.exit(f'abort_points: {len(unnamed)} abort points without a name (contract 02)')
    doc = document(points)
    if a.check:
        if not OUT.exists() or OUT.read_text() != doc:
            sys.exit(f'{OUT.relative_to(ROOT)} is stale: run tools/abort_points.py')
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc)
    print(f'abort_points: {sum(sum(g.values()) for g in points.values())} points in {len(points)} files')


if __name__ == '__main__':
    main()
