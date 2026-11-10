#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""R3b item 1 (README.md here, §12): the native build's allocation path against 5b22b108 (before R3) and a2f39fcb (R3).

  native_alloc.py [REV]     REV: the revision to show (default HEAD; "worktree": the checkout as it is)

src/cxx/integer.cpp of each revision (git archive of src and mimalloc's headers into build/scratch/r3b_proof, deleted
after) is compiled with the native library's exact command (build/native/obj/src/cxx/integer.cpp.o.json); then, per
revision: the size of g_counters (5 counters with fail_after, 4 without), the relocations into .bss by addend (a
counter's address: its offset - 4 for these instructions, so fail_after at 32 shows as 0x1c), and block_new and
scratch_new as instructions with their relocations, addresses dropped, diffed against 5b22b108 and a2f39fcb. Run under
both locks on CPUs 2-5 (it compiles).
"""
import difflib, json, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRATCH = ROOT / 'build/scratch/r3b_proof'
FUNCS = {'block_new': '_ZN4sbn43cxx9block_newEm', 'scratch_new': '_ZN4sbn43cxx11scratch_newEm'}


def compile_rev(rev):
    tree = SCRATCH / rev
    tree.mkdir(parents=True)
    if rev == 'worktree':
        for d in ('src', 'third_party/mimalloc/include'):
            shutil.copytree(ROOT / d, tree / d)
    else:
        arc = subprocess.run(['git', 'archive', rev, 'src', 'third_party/mimalloc/include'], cwd=ROOT, check=True,
                             capture_output=True).stdout
        subprocess.run(['tar', '-x', '-C', str(tree)], input=arc, check=True)
    cmd = json.loads((ROOT / 'build/native/obj/src/cxx/integer.cpp.o.json').read_text())['command']
    out = []
    skip = False
    for a in cmd:   # the same flags; the dependency file dropped, the object into the scratch tree
        if skip:
            skip = False
            continue
        if a in ('-MD',):
            continue
        if a in ('-MF', '-o'):
            skip = True
            continue
        out.append(a)
    obj = tree / 'integer.o'
    subprocess.run(out + ['-o', str(obj)], cwd=tree, check=True)
    return obj


def norm(obj, sym):
    text = subprocess.check_output(['llvm-objdump', '-dr', '--no-show-raw-insn', f'--disassemble-symbols={sym}', str(obj)],
                                   text=True)
    body = text.split(f'<{sym}>:\n', 1)[1]
    lines = []
    for line in body.splitlines():
        m = re.match(r'\s+[0-9a-f]+:\s+R_X86_64_(\S+)\s+(\S+)', line)
        if m:
            lines.append(f'    reloc {m.group(1)} {m.group(2)}')
            continue
        m = re.match(r'\s*[0-9a-f]+:\s+(.*)$', line)
        if m:
            ins = re.sub(r'\s*#.*$', '', m.group(1)).strip()
            ins = re.sub(r'\b0x[0-9a-f]+ <[^>]*>', '<target>', ins)
            lines.append(re.sub(r'\s+', ' ', ins))
    return lines


def facts(obj):
    syms = subprocess.check_output(['llvm-objdump', '-t', str(obj)], text=True)
    size = next(l.split()[-2] for l in syms.splitlines() if 'g_countersE' in l)
    rel = subprocess.check_output(['llvm-readelf', '-r', '--wide', str(obj)], text=True)
    hist = {}
    for l in rel.splitlines():
        m = re.search(r' \.bss ([+-]) ([0-9a-f]+)$', l.strip())
        if m:
            k = ('-' if m.group(1) == '-' else '+') + m.group(2)
            hist[k] = hist.get(k, 0) + 1
    return int(size, 16), dict(sorted(hist.items()))


def main():
    rev = sys.argv[1] if len(sys.argv) > 1 else 'HEAD'
    shown = rev if rev == 'worktree' else subprocess.check_output(['git', 'rev-parse', '--short=8', rev], cwd=ROOT,
                                                                   text=True).strip()
    shutil.rmtree(SCRATCH, ignore_errors=True)
    try:
        objs = {'5b22b108': compile_rev('5b22b108'), 'a2f39fcb': compile_rev('a2f39fcb'), shown: compile_rev(rev)}
        for name, obj in objs.items():
            size, hist = facts(obj)
            print(f'{name}: g_counters {size} B ({size // 8} counters); relocations into .bss by addend: {hist}')
        for f, sym in FUNCS.items():
            new = norm(objs[shown], sym)
            for base in ('5b22b108', 'a2f39fcb'):
                old = norm(objs[base], sym)
                d = list(difflib.unified_diff(old, new, base, shown, n=1, lineterm=''))
                print(f'\n== {f}: {base} -> {shown}: ' + ('identical' if not d else f'{len(new)} lines against {len(old)}'))
                for l in d[2:]:
                    print('  ' + l)
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)


main()
