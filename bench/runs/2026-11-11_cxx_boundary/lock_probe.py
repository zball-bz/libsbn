#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""R3b item 2 (README.md here, §12.2): why Ball t; mul(t, a, b, p) with radii got slower in R3, by variants of
src/cxx/{integer,ball}.cpp and cxx/scope.hpp compiled with a revision's own tree and linked ahead of its archive
(r3b_ab.cpp's one-case mode, default layout):

  old         5b22b108 (its tree and archive)
  old-nolock  5b22b108, block_new's and scratch_new's counters a relaxed load and store (no locked instruction)
  r3          a2f39fcb (its tree and archive)
  r3-nolock   a2f39fcb, the counters without lock (R3b's first change)
  r3-early    a2f39fcb, mul's block of ball::mul_need before ball::mul_prepare: the radius computed after the locked
              increment (plans twice: a probe, not a fix)
  r3-direct   a2f39fcb, cxx/scope.hpp's run() with R3b's direct initialization (R3b's second change), the lock kept
  r3b         this tree and its build/native/libsbn4.a (both changes)

  lock_probe.py OLD_TREE OLD.a R3_TREE R3.a OUT_DIR [--rounds 6] [--iters 2000000] [--pads 8]
Run it under both locks on CPUs 2-5 (flock ... flock ... taskset -c 2-5 python3 -B lock_probe.py ...). It builds, then:
  1. each round runs every (case, variant) once as its own process on CPU 3 (variants alternating, reversed every other
     round; ASLR on, clock not pinned: exploratory); the median ns per variant;
  2. perf stat per call (cycles, instructions, store-to-load interlocks, 64-byte-line-crossing loads);
  3. ASLR off (setarch -R), the stack moved by an environment variable of 0, 16, ..., 16 (PADS - 1) bytes: ns per stack
     position, for the cases with radii (one process each).
Sources, objects and binaries are deleted after; the raw numbers go to OUT_DIR/raw.json.
"""
import argparse, json, re, statistics, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FLAGS = ['-O2', '-g', '-Wall', '-Wextra', '-Werror', '-ffunction-sections', '-march=x86-64-v4', '-madx', '-mavx512ifma',
         '-mavx512vbmi', '-mavx512vbmi2', '-mavx512vpopcntdq', '-mpclmul', '-mvpclmulqdq', '-mtune=znver5', '-std=c++20',
         '-fno-exceptions', '-fno-rtti']
CASES = ['mul k4 radius fresh', 'mul k4 radius proc', 'mul k4 radius newval', 'mul k2 radius fresh',
         'mul k2 radius proc', 'mul k4 exact fresh', 'div k4 radius fresh', 'div k4 radius proc']
SCAN = ['mul k2 radius fresh', 'mul k4 radius fresh', 'mul k2 radius proc', 'div k2 radius fresh']
EVENTS = 'cycles:u,instructions:u,ls_bad_status2.stli_other:u,ls_misal_loads.ma64:u'


def nolock(src):
    out = re.sub(r'g_counters\.([a-z_]+)\.fetch_add\(([^,]+), std::memory_order_relaxed\)',
                 r'g_counters.\1.store(g_counters.\1.load(std::memory_order_relaxed) + \2, std::memory_order_relaxed)', src)
    assert out != src
    return out


def early(src):
    old = """void mul(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    const ball::prepared w = ball::mul_prepare(av, bv, p);
    run_into(r, w.need, &a, &b, p, false, [&](const sbn4::exec &e, ball::bxr &out, limb *z) { return ball::mul(e, out, z, av, bv, w); });
}"""
    new = """void mul(Ball &r, const Ball &a, const Ball &b, int64_t p) {
    const ball::bx av = a.view(), bv = b.view();
    block *dst = prepare(r, ball::mul_need(av, bv, p), &a, &b);
    fresh_guard g(r, dst);
    const ball::prepared w = ball::mul_prepare(av, bv, p);
    ball::bxr out{};
    limb *z = dst->d();
    run([&](const sbn4::exec &e) { return ball::mul(e, out, z, av, bv, w); });
    g.keep();
    finish(r, dst, out, p);
}"""
    assert old in src
    return src.replace(old, new)


def direct(src):   # R3b's run(): the first call's status initializes st
    old = """    status st{};
    if (scope *s = current_scope) {
        st = f(s->exec());
    } else {
        frame none;
        const sbn4::exec e0{none, {}};
        st = f(e0);
    }
"""
    new = """    frame none;
    const sbn4::exec e0{none, {}};
    const scope *s = current_scope;
    status st = f(s ? s->exec() : e0);
"""
    assert old in src
    return src.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    for a in ('old_tree', 'old_a', 'r3_tree', 'r3_a', 'out'):
        ap.add_argument(a)
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--iters', default='2000000')
    ap.add_argument('--pads', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    old_t, r3_t = Path(a.old_tree).resolve(), Path(a.r3_tree).resolve()
    variants = {   # name: (tree, archive, {path under src: transform}); a transformed header goes to its own include root
        'old': (old_t, a.old_a, {}),
        'old-nolock': (old_t, a.old_a, {'cxx/integer.cpp': nolock}),
        'r3': (r3_t, a.r3_a, {}),
        'r3-nolock': (r3_t, a.r3_a, {'cxx/integer.cpp': nolock}),
        'r3-early': (r3_t, a.r3_a, {'cxx/ball.cpp': early}),
        'r3-direct': (r3_t, a.r3_a, {'cxx/scope.hpp': direct}),
        'r3b': (ROOT, str(ROOT / 'build/native/libsbn4.a'), {}),
    }
    made, dirs = [], []
    try:
        for name, (tree, lib, srcs) in variants.items():
            inc = out / f'{name}.inc'
            sources = {}
            for f, tr in srcs.items():
                dst = inc / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                dirs += [dst.parent, inc]
                dst.write_text(tr((tree / 'src' / f).read_text()))
                made.append(dst)
                if f.endswith('.cpp'):
                    sources[f] = dst
                else:   # a header: the C++ layer's two sources compiled against it
                    for g in ('cxx/integer.cpp', 'cxx/ball.cpp'):
                        sources.setdefault(g, tree / 'src' / g)
            objs = []
            for f, src in sources.items():
                obj = out / f'{name}.{Path(f).stem}.o'
                subprocess.run(['clang++', *FLAGS, f'-I{inc}', f'-I{tree / "src"}',
                                f'-I{tree / "third_party/mimalloc/include"}', '-fexceptions', '-c', str(src), '-o',
                                str(obj)], check=True)
                made.append(obj)
                objs.append(str(obj))
            tobj, exe = out / f'{name}.timer.o', out / name
            made += [tobj, exe]
            subprocess.run(['clang++', *FLAGS, f'-I{tree / "src"}', '-c', str(HERE / 'r3b_ab.cpp'), '-o', str(tobj)],
                           check=True)
            subprocess.run(['clang++', '-fuse-ld=lld', str(tobj), *objs, str(lib), '-pthread', '-lm', '-o', str(exe)],
                           check=True)
        names = list(variants)

        def once(n, c, aslr=True, pad=0):
            cmd = ['taskset', '-c', '3', str(out / n), '0', c, a.iters]
            if not aslr:
                cmd = ['setarch', '-R'] + cmd
            env = {'PATH': '/usr/bin:/bin', 'PAD': 'x' * pad}
            return float(subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout.split('\t')[1])

        d = {}
        for r in range(a.rounds):
            for c in CASES:
                for n in (names if r % 2 == 0 else names[::-1]):
                    d.setdefault((c, n), []).append(once(n, c))
        perf = {}
        for n in ('old', 'r3', 'r3-nolock', 'r3-direct', 'r3b'):
            for c in ('mul k4 radius fresh', 'mul k4 radius proc'):
                e = subprocess.run(['taskset', '-c', '3', 'perf', 'stat', '-x,', '-e', EVENTS, str(out / n), '0', c,
                                    a.iters], capture_output=True, text=True, check=True).stderr
                calls = int(a.iters) + (1 << 16)
                perf[(c, n)] = {l.split(',')[2].split(':')[0]: int(l.split(',')[0]) / calls
                                for l in e.splitlines() if l.count(',') > 3}
        scan = {}
        pads = range(0, 16 * a.pads, 16)
        for c in SCAN:
            for pad in pads:
                for n in names:
                    scan[(c, n, pad)] = once(n, c, aslr=False, pad=pad)
        w = 12
        print(f'1. median ns per call over {a.rounds} processes per variant (CPU 3, ASLR on, clock not pinned)')
        print('%-24s' % 'case' + ''.join(n.rjust(w) for n in names))
        for c in CASES:
            print('%-24s' % c + ''.join(('%.2f' % statistics.median(d[(c, n)])).rjust(w) for n in names))
        print('\n2. perf stat per call (the setup included: 65536 warm calls and the operands)')
        for (c, n), v in perf.items():
            print(f'{c:24s} {n:10s} ' + '  '.join(f'{k} {x:.2f}' for k, x in v.items()))
        print('\n3. ASLR off, the stack moved by PAD bytes of environment: ns per call')
        for c in SCAN:
            print(f'{c}\n{"pad":>5s}' + ''.join(n.rjust(w) for n in names))
            for pad in pads:
                print(f'{pad:5d}' + ''.join(('%.2f' % scan[(c, n, pad)]).rjust(w) for n in names))
            print(' mean' + ''.join(('%.2f' % statistics.fmean(scan[(c, n, p)] for p in pads)).rjust(w) for n in names))
            print('  max' + ''.join(('%.2f' % max(scan[(c, n, p)] for p in pads)).rjust(w) for n in names))
        (out / 'raw.json').write_text(json.dumps({'aslr_on': {f'{c}|{n}': v for (c, n), v in d.items()},
                                                  'perf': {f'{c}|{n}': v for (c, n), v in perf.items()},
                                                  'aslr_off': {f'{c}|{n}|{p}': v for (c, n, p), v in scan.items()}}) + '\n')
    finally:
        for p in made:
            Path(p).unlink(missing_ok=True)
        for p in sorted(set(dirs), key=lambda q: len(str(q)), reverse=True):
            if p.is_dir():
                p.rmdir()


main()
