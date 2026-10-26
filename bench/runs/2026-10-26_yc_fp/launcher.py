#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""bh's process for fpbench inside y-cruncher (README.md): starts the hash-pinned y-cruncher under gdb, stops it at its
first raw multiply (LAUNCH_GDB), loads the helper (yc_fp.cpp + fpbench + libsbn v4, position independent) into it, detaches, waits
for the process to end and prints the helper's NDJSON.

usage: launcher.py [fpbench arguments, default: time]
env: YC_FP_HELPER the helper .so (YC_FP_HELPER_SHA256: its sha256, checked); KMAX sizes y-cruncher's bootstrap constant
(its root tables then hold the largest products); YC_FP_TIMEOUT seconds (default 3600); fpbench's own variables (OPS,
ROWS, MODES, KMIN, KMAX, BH_*) pass through gdb to the helper.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time

YC = '/home/dev/Downloads/y-cruncher v0.8.7.9547-dynamic/Binaries/24-ZN5 ~ Komari'
YC_SHA = '828c5e5ac08b610eeb5f2aeaa9b939b96d2e44f2681a79f5bec7495cf28fbb23'
# gdb's script, written into the work directory (bh runs a copy of this file, so nothing is read from beside it)
LAUNCH_GDB = """set pagination off
set confirm off
set print thread-events off
set disable-randomization off
set startup-with-shell off
set debuginfod enabled off
break *0x730020
run
python
import gdb, json, os
# y-cruncher's first raw multiply: its context pointer in rdi stays the argument of the helper's entry, which replaces
# only the stopped instruction pointer (a SysV function boundary).
json.dump({'pid': gdb.selected_inferior().pid}, open(os.environ['YC_PIDFILE'], 'w'))
h = gdb.parse_and_eval('(void*)dlopen(' + json.dumps(os.environ['YC_HELPER']) + ',2)')
if int(h) == 0:
    raise gdb.GdbError('helper dlopen failed')
gdb.execute('disable breakpoints')
gdb.execute('set $rip = (void*)yc_fp_entry')
end
detach
quit
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    if sha(YC) != YC_SHA:
        sys.exit('y-cruncher binary hash mismatch')
    helper = Path(os.environ['YC_FP_HELPER']).resolve()
    want = os.environ.get('YC_FP_HELPER_SHA256')
    if want and sha(helper) != want:
        sys.exit('helper hash mismatch')
    kmax = int(os.environ.get('KMAX', '512'))
    digits = max(1000000, math.ceil(2 * kmax * 64 * math.log10(2) * 1.1))
    timeout = float(os.environ.get('YC_FP_TIMEOUT', '3600'))
    work = Path(tempfile.mkdtemp(prefix='yc_fp_'))
    env = dict(os.environ, YC_HELPER=str(helper), YC_RESULT=str(work / 'out.ndjson'), YC_PIDFILE=str(work / 'pid.json'),
               YC_TD='1', YC_ARGS=' '.join(sys.argv[1:]) or 'time')
    (work / 'launch.gdb').write_text(LAUNCH_GDB)
    cmd = ['gdb', '-q', '-nx', '-batch', '-x', str(work / 'launch.gdb'), '--args', YC, 'custom', 'sqrt:2',
           f'-dec:{digits}', '-hex:0', '-od:0', '-verify:0', '-mode:ram', '-TD:1', '-PF:none', '-MA:mmap', '-o', str(work)]
    deadline = time.monotonic() + timeout
    pid = None
    with open(work / 'launch.log', 'w') as log:
        p = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            p.wait(timeout=300)   # gdb exits once it detached
            pid = json.loads((work / 'pid.json').read_text())['pid']
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                fd = None
            if fd is not None:
                ready = select.select([fd], [], [], max(0.0, deadline - time.monotonic()))[0]
                os.close(fd)
                if not ready:
                    raise TimeoutError('the helper did not finish in time')
        except Exception as e:   # reported with the launch log's tail below
            sys.stderr.write(f'launcher: {e!r}\n')
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    end = False
    out = work / 'out.ndjson'
    if out.exists():
        with out.open() as f:
            for line in f:
                if not line.endswith('\n'):
                    break
                sys.stdout.write(line)
                end |= line.startswith('{"t":"end"')
    sys.stdout.flush()
    if not end:
        sys.stderr.write((work / 'launch.log').read_text()[-4000:])
    shutil.rmtree(work, ignore_errors=True)
    return 0 if end else 1


if __name__ == '__main__':
    sys.exit(main())
