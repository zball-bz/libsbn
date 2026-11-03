#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
# One step of the source layout's migration (docs/design/layout.md 4.9): moves files with git mv and rewrites every
# reference to them, then records the moves in tools/layout_map.json (old -> new, appended).
#   - #include "x" (paths relative to src/) in src/, tests/, bench/ (not bench/runs/);
#   - "src/x" paths in config/*.json, tools/*.py and tools/*/*.py (the generators' outputs), src/ comments and
#     docs/{design,proofs,contracts}; in the docs also "x" alone where it stands as a path (after a space, a quote,
#     a backtick or an opening parenthesis);
#   - never bench/runs/ (history keeps its paths).
# usage: layout_move.py MOVES.json [--dry]     MOVES.json: [["src/old/path", "src/new/path"], ...] (files or dirs)
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP = os.path.join(ROOT, 'tools', 'layout_map.json')


def files_under(rel):
    p = os.path.join(ROOT, rel)
    if os.path.isfile(p):
        return [rel]
    out = []
    for r, _, fs in os.walk(p):
        for f in fs:
            out.append(os.path.relpath(os.path.join(r, f), ROOT))
    return sorted(out)


def expand(moves):
    pairs = []
    for old, new in moves:
        for f in files_under(old):
            pairs.append((f, new + f[len(old):] if f != old else new))
    return pairs


def text_files(dirs, exts):
    for d in dirs:
        base = os.path.join(ROOT, d)
        if os.path.isfile(base):
            yield d
            continue
        for r, _, fs in os.walk(base):
            if '/bench/runs' in r or '/build' in r or '__pycache__' in r:
                continue
            for f in fs:
                if f.endswith(exts):
                    yield os.path.relpath(os.path.join(r, f), ROOT)


def rewrite(pairs, dirs, dry):
    inc = {o[len('src/'):]: n[len('src/'):] for o, n in pairs if o.startswith('src/')}
    full = {o: n for o, n in pairs}
    changed = 0
    code_exts = ('.cpp', '.hpp', '.h', '.inc', '.c', '.s', '.S')
    targets = list(text_files(['src', 'tests', 'bench'], code_exts))   # (bench/runs is skipped: history)
    targets += list(text_files(['config', 'spec'], ('.json',)))
    targets += list(text_files(['tools'], ('.py', '.json', '.txt')))
    targets += list(text_files(['docs/design', 'docs/proofs', 'docs/contracts', 'docs'], ('.md',)))
    seen = set()
    for t in targets:
        if t in seen or t in ('tools/layout_map.json', 'docs/design/layout.md'):   # (layout.md names the old paths)
            continue
        seen.add(t)
        p = os.path.join(ROOT, t)
        s = open(p, errors='replace').read()
        s0 = s
        # lines that name another tree's paths (provenance: "Ported from libsbn v3-u52 (src/...)") stay as they are
        keep = {i: l for i, l in enumerate(s.split('\n')) if re.search(r'v3-u52|libsbn v[23]\b|v3 (src|tools)/', l)}
        for o, n in sorted(inc.items(), key=lambda x: -len(x[0])):
            s = s.replace(f'#include "{o}"', f'#include "{n}"')
        for o, n in sorted(full.items(), key=lambda x: -len(x[0])):
            s = re.sub(r'(?<![\w/.])' + re.escape(o) + r'(?![\w/])', n, s)
        for o, n in dirs:   # directory mentions: "src/old/..." -> "src/new/..."
            s = re.sub(r'(?<![\w/.])' + re.escape(o + '/'), n + '/', s)
        if t.startswith('docs'):
            for o, n in sorted(inc.items(), key=lambda x: -len(x[0])):
                s = re.sub(r'(?<=[\s`"(（])' + re.escape(o) + r'(?![\w/])', n, s)
        if keep:
            lines = s.split('\n')
            if len(lines) == len(s0.split('\n')):
                for i, l in keep.items():
                    lines[i] = l
                s = '\n'.join(lines)
        if s != s0:
            changed += 1
            if not dry:
                open(p, 'w').write(s)
            else:
                print('would rewrite', t)
    return changed


def main():
    dry = '--dry' in sys.argv
    moves = json.load(open([a for a in sys.argv[1:] if not a.startswith('--')][0]))
    pairs = expand(moves)
    for o, n in pairs:
        if not dry:
            os.makedirs(os.path.dirname(os.path.join(ROOT, n)), exist_ok=True)
            subprocess.run(['git', 'mv', o, n], cwd=ROOT, check=True)
        else:
            print('mv', o, n)
    dirs = [(o.rstrip('/'), n.rstrip('/')) for o, n in moves if os.path.isdir(os.path.join(ROOT, o)) or not os.path.splitext(o)[1]]
    c = rewrite(pairs, dirs, dry)
    if not dry:
        m = json.load(open(MAP)) if os.path.exists(MAP) else []
        m += [[o, n] for o, n in pairs]
        json.dump(m, open(MAP, 'w'), indent=0)
        open(MAP, 'a').write('\n')
    print(f'layout_move: {len(pairs)} files moved, {c} files rewritten' + (' (dry run)' if dry else ''))


if __name__ == '__main__':
    main()
