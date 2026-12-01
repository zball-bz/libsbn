#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit-manifest builder for libsbn v4 (Clang only; never discovers sources by glob).

  python3 -B tools/build.py lib   [--variant native|checked|asan|tsan|pic|qtime]
  python3 -B tools/build.py check [--variant ...] [--only NAME ...]
  python3 -B tools/build.py extended [--variant ...] [--only NAME ...]
  python3 -B tools/build.py audit [--update]

It takes the host benchmark locks (matching ~/.config/bh/host.json) so a compile
never overlaps bh timing, pins itself to the build CPUs, checks the toolchain pin,
compiles with a dependency cache, archives build/<variant>/libsbn4.a, checks that
the core, planned and common objects carry no thread-local relocations (contract 01),
and for `check` builds and runs the gates, each within its time budget
(config/tests.json, 5 s); for `extended` the extended layer (config/extended.json:
at most 60 s a test and 10 min in all, run by hand, never during timing); for `audit`
checks (or with `--update` regenerates) the audit documents in config/sources.json.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPED = ['malloc', 'calloc', 'realloc', 'free', 'aligned_alloc', 'posix_memalign',
           'mmap', 'munmap', 'mprotect', 'mlock', 'madvise']
TLS_RELOCATIONS = ('TPOFF', 'TLSGD', 'TLSLD', 'DTPOFF', 'TLSDESC', 'DTPMOD')
NO_TLS_LAYERS = {'common', 'core', 'plan'}
HEAP_ALLOC_EXACT = {'malloc', 'calloc', 'realloc', 'free', 'aligned_alloc', 'posix_memalign',
                    'memalign', 'valloc', 'strdup', 'strndup'}
HEAP_ALLOC_PREFIXES = ('_Znw', '_Zna', '_Zdl', '_Zda', 'mi_')
VARIANTS = {'native': [], 'checked': ['-DSBN4_CHECKED=1'],
            'asan': ['-DSBN4_CHECKED=1', '-fsanitize=address', '-fno-omit-frame-pointer'],
            'tsan': ['-DSBN4_CHECKED=1', '-fsanitize=thread', '-fno-omit-frame-pointer'],
            # position independent: a timer loaded into another process (bench/runs/2026-10-26_yc_fp)
            'pic': ['-fPIC'],
            # the measurement of contract 05's planning share: each public query timed (common/query_count.hpp)
            'qtime': ['-DSBN4_QUERY_TIMING=1']}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def take_locks(paths, timeout):
    held = []
    for p in paths:
        if not Path(p).parent.is_dir():
            continue
        f = open(p, 'a')
        start = time.monotonic()
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'waiting for {p} (a timing run or another build holds it)', flush=True)
            while True:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - start > timeout:
                        raise SystemExit(f'lock timeout after {timeout} s: {p}')
                    time.sleep(1)
        held.append(f)
    return held


class Builder:
    def __init__(self, variant):
        self.cfg = json.loads((ROOT / 'config/toolchain.json').read_text())
        self.variant = variant
        self.out = ROOT / 'build' / variant
        self.out.mkdir(parents=True, exist_ok=True)
        tc = self.cfg['toolchain']
        self.tools = {k: tc[k] for k in ('cc', 'cxx', 'ar', 'readelf')}
        self.versions = {}
        for k in ('cc', 'cxx', 'ar'):
            line = subprocess.check_output([self.tools[k], '--version'], text=True).splitlines()
            text = ' '.join(line[:2])
            if tc['version_pin'] not in text:
                raise SystemExit(f'{self.tools[k]} must be version {tc["version_pin"]}: {text}')
            self.versions[k] = line[0]
        self.units = []

    def flags(self, group, language, extra=()):
        f = list(self.cfg['common_flags']) + list(self.cfg['groups'][group]['flags'])
        if language == 'cxx':
            f += self.cfg['cxx_flags']
        elif language == 'asm':
            f = ['-g', '-Isrc', '-Wa,--noexecstack', *self.cfg['groups'][group]['flags']]
        f += VARIANTS[self.variant] + list(extra)
        if '--no-v4-src' in f:   # a foreign-tree source: its own include roots only
            f = [x for x in f if x not in ('-Isrc', '--no-v4-src')]
        return f

    def compile(self, src, language, group, prefix='', extra=()):
        obj = self.out / 'obj' / prefix / (src + '.o')
        obj.parent.mkdir(parents=True, exist_ok=True)
        dep, rec = Path(str(obj) + '.d'), Path(str(obj) + '.json')
        exe = self.tools['cxx' if language == 'cxx' else 'cc']
        dep.unlink(missing_ok=True)
        cmd = [exe, *self.flags(group, language, extra), '-MD', '-MF', str(dep), '-c', src, '-o', str(obj)]
        if language == 'asm':
            cmd = [c for c in cmd if c not in ('-MD', '-MF', str(dep))]
        old = json.loads(rec.read_text()) if rec.exists() else {}
        fresh = (obj.exists() and old.get('command') == cmd and old.get('object_sha256') == sha256(obj)
                 and old.get('dependencies') and all(Path(p).is_file() and sha256(p) == h
                                                     for p, h in old['dependencies'].items()))
        if not fresh:
            print(shlex.join(cmd), flush=True)
            if subprocess.run(cmd, cwd=ROOT).returncode:
                raise SystemExit(f'compile failed: {src}')
            body = dep.read_text().replace('\\\n', ' ').split(':', 1)[1] if dep.exists() else ''
            files = sorted({str((ROOT / p).resolve()) for p in [src, *shlex.split(body)]})
            old = {'command': cmd, 'dependencies': {p: sha256(p) for p in files}, 'object_sha256': sha256(obj)}
            rec.write_text(json.dumps(old, indent=1) + '\n')
        return obj

    def compile_all(self, items):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.cfg['build_cpus'])) as pool:
            return list(pool.map(lambda it: self.compile(*it), items))

    def check_tls(self, objects):
        bad = []
        for obj in objects:
            out = subprocess.check_output([self.tools['readelf'], '-r', '--wide', str(obj)], text=True)
            hits = [l for l in out.splitlines() if any(t in l for t in TLS_RELOCATIONS)]
            syms = subprocess.check_output([self.tools['readelf'], '-s', '--wide', str(obj)], text=True)
            hits += [l for l in syms.splitlines() if ' TLS ' in l]
            if hits:
                bad.append((obj, hits[:3]))
        if bad:
            for obj, hits in bad:
                print(f'thread-local state in {obj}:', *hits, sep='\n  ')
            raise SystemExit('contract 01: core, planned and common objects must not use thread-local storage')

    def check_no_heap(self, objects):
        bad = []
        for obj in objects:
            syms = subprocess.check_output([self.tools['readelf'], '-s', '--wide', str(obj)], text=True)
            hits = []
            for l in syms.splitlines():
                cols = l.split()
                if len(cols) >= 8 and cols[6] == 'UND':
                    name = cols[7].split('@', 1)[0]
                    if name in HEAP_ALLOC_EXACT or name.startswith(HEAP_ALLOC_PREFIXES):
                        hits.append(name)
            if hits:
                bad.append((obj, sorted(set(hits))))
        if bad:
            for obj, hits in bad:
                print(f'heap allocator symbol in {obj}: {", ".join(hits)}')
            raise SystemExit('contract 01: non-cxx library objects must not reference heap allocator symbols')

    def library(self):
        manifest = json.loads((ROOT / 'config/sources.json').read_text())
        for gen in manifest.get('generators', []):   # contract 03: products match their generators
            if subprocess.run([sys.executable, '-B', gen, '--check'], cwd=ROOT).returncode:
                raise SystemExit(f'stale generated code: {gen}')
        if subprocess.run([sys.executable, '-B', 'tools/check_layout.py', '--strict', '--quiet'], cwd=ROOT).returncode:
            raise SystemExit('the source layout is violated: tools/check_layout.py (docs/design/layout.md 2.5)')
        # the entries the target's ISA set covers (docs/design/layout.md 2.2; one target today: every entry)
        entries = [e for e in manifest['entries'] if e['isa'] in self.cfg['groups'][e['group']].get('isa', [e['isa']])]
        # variant_flags: an entry's flags in one variant only (mimalloc's ASan tracking in asan)
        objs = self.compile_all([(e['path'], e['language'], e['group'], '',
                                  tuple(e.get('extra_flags', []) + e.get('variant_flags', {}).get(self.variant, [])))
                                 for e in entries])
        self.check_tls([o for o, e in zip(objs, entries) if e['layer'] in NO_TLS_LAYERS])
        self.check_no_heap([o for o, e in zip(objs, entries) if e['layer'] != 'cxx'])
        archive = self.out / 'libsbn4.a'
        members = self.out / 'archive-members.json'
        listing = json.dumps({str(o.relative_to(ROOT)): sha256(o) for o in objs}, indent=1) + '\n'
        if not archive.exists() or not members.exists() or members.read_text() != listing:
            tmp = self.out / 'libsbn4.next.a'
            tmp.unlink(missing_ok=True)
            subprocess.run([self.tools['ar'], 'rcs', str(tmp), *map(str, objs)], check=True)
            os.replace(tmp, archive)
            members.write_text(listing)
        receipt = {'variant': self.variant, 'compiler': self.versions,
                   'archive': str(archive.relative_to(ROOT)), 'archive_sha256': sha256(archive)}
        (self.out / 'receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
        print(f'archive {archive.relative_to(ROOT)} sha256 {receipt["archive_sha256"][:16]}')
        return archive

    def gates(self, archive, only, build_only=False, layer='config/tests.json'):
        spec = json.loads((ROOT / layer).read_text())
        tests = spec['tests']
        default_budget = spec.get('budget_seconds', 5)
        total_budget = spec.get('total_seconds')
        if only:
            unknown = set(only) - {t['name'] for t in tests}
            if unknown:
                raise SystemExit(f'unknown gate: {sorted(unknown)}')
            tests = [t for t in tests if t['name'] in only]
        support = json.loads((ROOT / 'config/tests.json').read_text())['support']   # (one list for both layers)
        support.update(spec.get('support', {}))
        failed = []
        total = 0.0
        for t in tests:
            items = [(s['path'], s.get('language', 'cxx'), s.get('group', 'native'), 'tests/',
                      ('-Itests', *s.get('extra_flags', []))) for s in t['sources']]
            for name in t.get('support', []):
                items += [(p, 'cxx', support[name]['group'], 'tests/', ('-Itests',))
                          for p in support[name]['sources']]
            objs = self.compile_all(items)
            exe = self.out / 'gates' / t['name']
            exe.parent.mkdir(parents=True, exist_ok=True)
            link = [self.tools['cxx'], '-fuse-ld=lld', *VARIANTS[self.variant], *map(str, objs), str(archive),
                    '-pthread', '-lm', '-o', str(exe)]
            if 'allocation_watch' in t.get('support', []):
                link[2:2] = [f'-Wl,--wrap={w}' for w in WRAPPED]
            subprocess.run(link, check=True)
            if build_only:
                continue
            budget = t.get('budget_seconds', default_budget)
            start = time.monotonic()
            try:
                r = subprocess.run([str(exe), *t.get('args', [])], cwd=ROOT, timeout=2 * budget)
                code = r.returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
            took = time.monotonic() - start
            total += took
            verdict = 'ok' if code == 0 and took <= budget else 'FAIL'
            if verdict != 'ok':
                failed.append(t['name'])
            print(f'gate {t["name"]}: {verdict} ({took:.2f} s of {budget} s, exit {code})', flush=True)
        if total_budget and not only and not build_only:
            print(f'layer {layer}: {total:.1f} s of {total_budget} s', flush=True)
            if total > total_budget:
                failed.append(f'(the layer: {total:.1f} s > {total_budget} s)')
        if failed:
            raise SystemExit(f'failed gates: {failed}')


def bench(b, archive, only):
    spec = json.loads((ROOT / 'config/bench.json').read_text())
    for d in spec['drivers']:
        if only and d['name'] not in only:
            continue
        items = []
        for src in d['sources']:
            if isinstance(src, str):
                items.append((src, 'cxx', d['group'], 'bench/', ('-Ibench',)))
            else:   # own include roots instead of src/ (the v3 reference arm)
                items.append((src['path'], 'cxx', d['group'], 'bench/',
                              ('--no-v4-src',) + tuple('-I' + i for i in src['includes'])))
        objs = b.compile_all(items)
        exe = b.out / 'bench' / d['name']
        exe.parent.mkdir(parents=True, exist_ok=True)
        wrap = [f'-Wl,--wrap={w}' for w in WRAPPED] if d.get('wrap_allocations') else []
        extra = d.get('link_archives', [])
        subprocess.run([b.tools['cxx'], '-fuse-ld=lld', *wrap, *map(str, objs), str(archive), *extra, '-pthread', '-lm',
                        *d.get('link_flags', []), '-o', str(exe)], check=True)
        subprocess.run(['llvm-strip', str(exe)], check=True)
        ident = {'name': d['name'], 'stripped_sha256': sha256(exe), 'library_sha256': sha256(archive),
                 'library': str(archive.relative_to(ROOT)), 'variant': b.variant, 'compiler': b.versions,
                 'sources': {(p if isinstance(p, str) else p['path']): sha256(ROOT / (p if isinstance(p, str) else p['path']))
                             for p in d['sources']},
                 'link_archives': {p: sha256(p) for p in extra}}
        Path(str(exe) + '.json').write_text(json.dumps(ident, indent=1) + '\n')
        print(f'driver {exe.relative_to(ROOT)} code {ident["library_sha256"][:16]}')
        if d.get('layouts'):   # <exe>.L1 .. .LN: the same code in N function orders (tools/layout.py; bh perfrun layouts)
            import layout
            names = layout.function_symbols([archive, *objs])
            for k in range(1, int(d['layouts']) + 1):
                v, order = Path(f'{exe}.L{k}'), Path(f'{exe}.L{k}.order')
                layout.write_order(k, names, order)
                subprocess.run([b.tools['cxx'], '-fuse-ld=lld', *wrap, *map(str, objs), str(archive), *extra, '-pthread',
                                '-lm', *d.get('link_flags', []), f'-Wl,--symbol-ordering-file={order}', *layout.LINK_FLAGS,
                                '-o', str(v)], check=True)
                subprocess.run(['llvm-strip', str(v)], check=True)
                Path(str(v) + '.json').write_text(json.dumps(dict(ident, stripped_sha256=sha256(v), layout_seed=k,
                                                                  layout_order_sha256=sha256(order)), indent=1) + '\n')
                order.unlink()
            print(f'layouts {exe.relative_to(ROOT)}.L1 .. .L{d["layouts"]}')


def ndjson(b, archive, out, only=None):
    spec = json.loads((ROOT / 'config/bench.json').read_text())
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for d in spec.get('ndjson', []):
        if only and d['name'] not in only:
            continue
        # archive_env: another library in the same process, named by the environment at build time (fpbench: libsbn
        # v3-u52, the paired arm); its flags only when it is linked. The timer prints the archive's identity.
        extra, flags = [], []
        env = d.get('archive_env')
        if env and os.environ.get(env['name']):
            extra, flags = [os.environ[env['name']]], list(env.get('flags', []))
        # comp_env: competitor libraries, named by the environment (fpbench: MPFR, FLINT, GMP; include directories in
        # <include> separated by ':', archives in <link> separated by ':'); then its C sources and its flags come in
        comp, csrc, cinc = d.get('comp_env'), [], []
        if comp and os.environ.get(comp['include']) and os.environ.get(comp['link']):
            cinc = ['-I' + i for i in os.environ[comp['include']].split(':') if i]
            extra += [a for a in os.environ[comp['link']].split(':') if a]
            flags += list(comp.get('flags', []))
            csrc = list(comp.get('sources', []))
        objs = b.compile_all([(p, 'cxx', d['group'], 'bench/', ('-Ibench', *flags)) for p in d['sources']]
                             + [(p, 'c', d['group'], 'bench/', ('-Ibench', *cinc, '-Wno-unused-parameter')) for p in csrc])
        exe = out / d['name']
        subprocess.run([b.tools['cxx'], '-fuse-ld=lld', *map(str, objs), str(archive), *extra, '-pthread', '-lm', '-o', str(exe)],
                       check=True)
        subprocess.run(['llvm-strip', str(exe)], check=True)
        print(f'ndjson timer {exe} (library {sha256(archive)[:16]}'
              + ''.join(f', {Path(a).name} {sha256(Path(a))[:16]}' for a in extra) + ')')
        if d.get('layouts'):   # <exe>.L1 .. .LN: the same code in N function orders (tools/layout.py), every archive's
            import layout
            names = layout.function_symbols([archive, *extra, *objs])
            for k in range(1, int(d['layouts']) + 1):
                v, order = Path(f'{exe}.L{k}'), Path(f'{exe}.L{k}.order')
                layout.write_order(k, names, order)
                subprocess.run([b.tools['cxx'], '-fuse-ld=lld', *map(str, objs), str(archive), *extra, '-pthread', '-lm',
                                f'-Wl,--symbol-ordering-file={order}', *layout.LINK_FLAGS, '-o', str(v)], check=True)
                subprocess.run(['llvm-strip', str(v)], check=True)
                order.unlink()
            print(f'layouts {exe}.L1 .. .L{d["layouts"]}')


def run_audits(update=False):
    manifest = json.loads((ROOT / 'config/sources.json').read_text())
    if subprocess.run([sys.executable, '-B', 'tools/check_layout.py', '--strict'], cwd=ROOT).returncode:
        raise SystemExit('audit failed: tools/check_layout.py --strict')
    for tool in manifest.get('audits', []):
        cmd = [sys.executable, '-B', tool] + ([] if update else ['--check'])
        if subprocess.run(cmd, cwd=ROOT).returncode:
            raise SystemExit(f'audit failed: {tool}')
    print('audit: ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target', choices=['lib', 'check', 'extended', 'bench', 'ndjson', 'audit'])
    ap.add_argument('--out', help='ndjson: directory for the timers')
    ap.add_argument('--variant', choices=sorted(VARIANTS), default='native')
    ap.add_argument('--only', action='append')
    ap.add_argument('--lock-timeout', type=float, default=900)
    ap.add_argument('--build-only', action='store_true', help='check: build the gates without running them')
    ap.add_argument('--update', action='store_true', help='audit: regenerate audit documents instead of --check')
    ap.add_argument('--locks-held', action='store_true',
                    help='the caller (bh try) already holds both benchmark locks, in order')
    args = ap.parse_args()
    if args.target == 'audit':
        run_audits(update=args.update)
        return 0
    cfg = json.loads((ROOT / 'config/toolchain.json').read_text())
    held = [] if args.locks_held else take_locks(cfg['locks']['order'], args.lock_timeout)
    os.sched_setaffinity(0, set(cfg['build_cpus']))
    b = Builder(args.variant)
    archive = b.library()
    if args.target == 'check':
        b.gates(archive, args.only, args.build_only)
    elif args.target == 'extended':
        b.gates(archive, args.only, args.build_only, layer='config/extended.json')
    elif args.target == 'bench':
        bench(b, archive, args.only)
    elif args.target == 'ndjson':
        if not args.out:
            raise SystemExit('ndjson needs --out')
        ndjson(b, archive, args.out, args.only)
    del held


if __name__ == '__main__':
    sys.exit(main())
