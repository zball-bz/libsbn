#!/usr/bin/env python3
"""THP on/off in paired processes (README §3): every round links one random layout (ab.py's ordering) and
runs it twice on the same requests, once as usual (the region asks for transparent huge pages) and once
with prctl(PR_SET_THP_DISABLE) set before exec (MADV_HUGEPAGE then has no effect: 4 KiB pages), in
alternating order; both locks, pinned clock and cool start as ab.py run.
usage: thp.py ARM REQUESTS OUT [--rounds 5] [--cpu 3] [--cool 50]   (SBN4_ALT_TUNING passes through)"""
import argparse
import ctypes
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'bench/ab'))
sys.dont_write_bytecode = True
import ab  # noqa: E402

PR_SET_THP_DISABLE, PR_GET_THP_DISABLE = 41, 42


def thp_off():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
        os._exit(97)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('arm')
    p.add_argument('requests')
    p.add_argument('out')
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--cpu', type=int, default=3)
    p.add_argument('--cool', type=float, default=50)
    a = p.parse_args()
    arm, out = ab.ARMS / a.arm, Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    req = out / 'requests.tsv'
    req.write_text(Path(a.requests).read_text())
    sys.path.insert(0, '/home/dev/bigint/bh')
    from bh import freqpin, runner as bhrunner
    pin = freqpin.Pin(bhrunner.load_config().get('freq_pin'), [a.cpu])
    names = set((arm / 'symbols.txt').read_text().split())
    rng, log = random.SystemRandom(), []
    held = ab.locks()
    t0 = time.monotonic()
    try:
        pin.apply()
        (out / 'clock.json').write_text(json.dumps(dict(pin.info(), label=pin.label())) + '\n')
        with tempfile.TemporaryDirectory(prefix='thp-drv-') as tmp:
            for r in range(1, a.rounds + 1):
                seed = rng.randrange(1, 2 ** 31)
                order, exe = Path(tmp) / 'order.txt', Path(tmp) / 'drv'
                ab.ordering(seed, names, order)
                ab.link(arm, order, exe)
                for mode in (('on', 'off') if r % 2 else ('off', 'on')):
                    waited = ab.cool(a.cool)
                    with open(out / f'{mode}_{r:02d}.out', 'w') as f:
                        proc = subprocess.Popen(['taskset', '-c', str(a.cpu), str(exe), '--run', str(req), '600'],
                                                stdout=f, stderr=subprocess.STDOUT,
                                                env=dict(os.environ, SBN_PERF_CPU=str(a.cpu)),
                                                preexec_fn=thp_off if mode == 'off' else None)
                        time.sleep(3)   # the backing actually used (the region is mapped and touched by then)
                        try:
                            huge = [l for l in open(f'/proc/{proc.pid}/smaps_rollup') if l.startswith('AnonHugePages')]
                        except OSError:
                            huge = []
                        if proc.wait() != 0:
                            sys.exit(f'driver failed in round {r} ({mode})')
                    log.append({'round': r, 'mode': mode, 'seed': seed, 'cool_wait_s': round(waited, 2),
                                'anon_huge': huge[0].split(':')[1].strip() if huge else None})
                exe.unlink()
                print(f'round {r}/{a.rounds} done ({time.monotonic() - t0:.0f} s)', flush=True)
    finally:
        pin.restore()
        for f in held:
            f.close()
    (out / 'seeds.json').write_text(json.dumps(log, indent=1) + '\n')


if __name__ == '__main__':
    main()
