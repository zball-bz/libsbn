#!/usr/bin/env python3
"""Re-measure the PQ16 envelope for the current kernels (README §5): the linear sweep and the codec grid, the
admitted shapes regenerated from them, then the minus-ring (fold) sweep of every admitted shape, and the headers,
summaries and meta files regenerated (tools/gen_pq16_envelope.py).

usage: sweep.py [--jobs 2]     (run under both benchmark locks; CPUs 4.. for the workers)

Records are written sorted, so the files depend only on the kernels: linear by (shape, an, bn, pattern), grid by
(grid index, recipe, bits, balanced, pattern) as the tool prints them, cyclic by (shape, total, -an, pattern).
"""
import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time

V4 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
TOOL = os.path.join(V4, 'build', 'native', 'gates', 'pq16_envelope')
DOCS = os.path.join(V4, 'docs', 'proofs', 'pq16-envelope')
HASHED = ['src/core/pq16.cpp', 'src/core/pq16.hpp', 'src/core/pq16/PORTS.json', 'src/core/pq16/cost_model.hpp',
          'src/core/pq16/ct.hpp', 'src/core/pq16/engine.hpp', 'src/core/pq16/kernels.hpp',
          'src/core/pq16/numeric_domain.hpp', 'src/core/pq16/root_bank.cpp', 'src/core/pq16/root_bank.hpp',
          'src/core/pq16/roots.hpp', 'src/core/pq16/variable.hpp', 'src/core/u52/lane.hpp',
          'tests/gate/pq16_envelope.cpp', 'tests/support/oracle.cpp', 'tests/support/oracle.hpp']


def sha(p):
    return hashlib.sha256(open(os.path.join(V4, p), 'rb').read()).hexdigest()


def run(args, cpu):
    r = subprocess.run(['taskset', '-c', str(cpu), TOOL] + args, capture_output=True, text=True, check=True)
    return [json.loads(l) for l in r.stdout.splitlines() if l.startswith('{')]


def pool(jobs, tasks):
    """tasks: list of argument lists; returns the concatenated records, workers pinned to CPUs 4, 5, ..."""
    out = []
    with cf.ThreadPoolExecutor(jobs) as ex:
        futs = [ex.submit(run, t, 4 + i % jobs) for i, t in enumerate(tasks)]
        for i, f in enumerate(futs):
            out += f.result()
            if (i + 1) % 20 == 0:
                print('  %d / %d' % (i + 1, len(tasks)), flush=True)
    return out


def write(name, recs):
    path = os.path.join(DOCS, name)
    with gzip.GzipFile(path, 'wb', mtime=0) as f:
        for r in recs:
            f.write((json.dumps(r, separators=(',', ':')) + '\n').encode())
    print('wrote %s: %d records' % (path, len(recs)), flush=True)


def build_tool():
    subprocess.run([sys.executable, '-B', 'tools/build.py', 'check', '--only', 'pq16_envelope', '--build-only',
                    '--locks-held'], check=True, cwd=V4)


def regen():
    subprocess.run([sys.executable, '-B', 'tools/gen_pq16_envelope.py'], check=True, cwd=V4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=2)
    args = ap.parse_args()
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=V4).stdout.strip()
    t0 = time.time()
    build_tool()
    nshapes = sum(1 for l in subprocess.run([TOOL, '--shapes'], capture_output=True, text=True).stdout.splitlines()
                  if l.startswith('{'))
    print('linear sweep: %d shapes' % nshapes, flush=True)
    lin = pool(args.jobs, [['--sweep', str(i), str(i)] for i in range(nshapes)])
    lin.sort(key=lambda r: (r['shape'], r['an'], r['bn'], r['pattern']))
    print('grid: 141 lengths', flush=True)
    grid = pool(args.jobs, [['--grid', str(i), str(i)] for i in range(141)])
    write('sweep.jsonl.gz', lin)
    write('grid.jsonl.gz', grid)
    regen()
    build_tool()
    sys.path.insert(0, os.path.join(V4, 'src'))
    count = int(next(l for l in open(os.path.join(V4, 'src/gen/pq16_envelope.hpp'))
                     if 'pq16_envelope_count' in l).split('=')[1].strip(' ;\n'))
    print('cyclic: %d admitted shapes' % count, flush=True)
    cyc = pool(args.jobs, [['--cyclic', str(i), str(i)] for i in range(count)])
    cyc.sort(key=lambda r: (r['shape'], r['total'], -r['an'], r['pattern']))
    write('cyclic.jsonl.gz', cyc)
    regen()
    build_tool()
    hashes = {p: sha(p) for p in HASHED}
    for name, tool, runs in (('sweep-meta.json', 'tests/gate/pq16_envelope.cpp --sweep i i per shape and --grid i i '
                              'per length (bench/runs/2026-10-21_pq16tw/sweep.py, %d workers)' % args.jobs,
                              {'runs': len(lin), 'grid_runs': len(grid)}),
                             ('cyclic-meta.json', 'tests/gate/pq16_envelope.cpp --cyclic i i per admitted shape '
                              '(sweep.py), records sorted by (shape, total, -an, pattern)', {'runs': len(cyc)})):
        meta = json.load(open(os.path.join(DOCS, name)))
        meta.update(date=time.strftime('%Y-%m-%d'), tool=tool, git_commit_of_tree=commit, sources_sha256=hashes,
                    note='Re-measured for the radix-8/4 leaves and the FMA-applied e^{i pi/4} rotations '
                         '(bench/runs/2026-10-21_pq16tw); sources as hashed.', **runs)
        with open(os.path.join(DOCS, name), 'w') as f:
            json.dump(meta, f, indent=1)
            f.write('\n')
    print('done in %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
