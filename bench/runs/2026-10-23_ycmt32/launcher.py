#!/usr/bin/env python3
"""Launch only our own hash-pinned YC process, detach before sampling, clean up.

2026-10-22 (bench/runs/2026-10-22_ycmt): the 2026-10-17 yc_divrem launcher with thread widths 2, 4, 8 besides 1 and
16 (y-cruncher -TD:w with its push pool; the helper pins its threads to the bh set)."""
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    artifact,mode,request,seconds=sys.argv[1:]
    root=Path(artifact).resolve().parent;meta=json.loads(Path(artifact).read_text());yc=meta['external']
    binary=Path(os.environ.get('SBN_YCRUNCHER_BINARY',yc['binary']))
    if digest(binary)!=yc['sha256']:raise ValueError('YC binary hash mismatch')
    helper=root/meta['executable']
    if digest(helper)!=meta['binary_sha256']:raise ValueError('YC helper hash mismatch')
    request=Path(request).resolve();out=request.parent/'yc-runtime';out.mkdir(exist_ok=False)
    widths={int(line.split()[7]) for line in request.read_text().splitlines() if line.strip()}
    if len(widths)!=1 or not widths.issubset({1,2,4,8,16,32}):raise ValueError('YC batch must have one supported thread width')
    workers=widths.pop()
    deadline=time.monotonic()+float(seconds);raw_deadline=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)+int(float(seconds)*1e9)
    env=dict(os.environ,YC_HELPER=str(helper),YC_CASES=str(request),YC_RESULT=str(out/'samples.jsonl'),
             YC_PIDFILE=str(out/'pid.json'),YC_MODE=mode,YC_DEADLINE_RAW_NS=str(raw_deadline),YC_TD=str(workers))
    def interrupted(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted)
    # Inherit the bounded runner's session. Creating another session here
    # would allow detached children to escape its fallback RSS/cleanup scan.
    cmd=['gdb','-q','-nx','-batch','-x',str(root/'launch.gdb'),'--args',str(binary),'custom','sqrt:2',
         '-dec:1000000','-hex:0','-od:0','-verify:0','-mode:ram',f'-TD:{workers}',
         '-PF:none' if workers==1 else '-PF:pushpool','-MA:mmap','-o',str(out)]
    pidfd=None;status=1
    with (out/'launch.log').open('w') as log:
        inherited=tuple([int(os.environ['SBN_BENCHMARK_LOCK_FD'])]) if os.environ.get('SBN_BENCHMARK_LOCK_FD') else ()
        p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=inherited)
        try:
            p.wait(timeout=max(.01,deadline-time.monotonic()))
            pid=json.loads((out/'pid.json').read_text())['pid']
            try:pidfd=os.pidfd_open(pid)
            except ProcessLookupError:pass
            while time.monotonic()<deadline:
                if pidfd is None or select.select([pidfd],[],[],.02)[0]:break
            else:raise TimeoutError('YC adapter deadline')
            status=0
        except KeyboardInterrupt:status=130
        except Exception as e:
            print(json.dumps({'kind':'fatal','message':str(e),'launch_log':str(out/'launch.log')}),flush=True)
        finally:
            if p.poll() is None:p.kill();p.wait()
            if pidfd is not None:
                try:signal.pidfd_send_signal(pidfd,signal.SIGKILL)
                except ProcessLookupError:pass
                os.close(pidfd)
            end=None
            path=out/'samples.jsonl'
            if path.exists():
                with path.open() as f:
                    for line in f:
                        if not line.endswith('\n'):break
                        if not line.strip():continue
                        try:r=json.loads(line)
                        except json.JSONDecodeError:
                            print(json.dumps({'kind':'external_output','text':line.rstrip()}))
                            continue
                        sys.stdout.write(line)
                        if r.get('kind')=='end':end=r.get('status')
            if status==0:status=0 if end=='done' else 75 if end=='budget_exhausted' else 130 if end=='cancelled' else 1
            sys.stdout.flush()
    return status


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print(json.dumps({'kind':'fatal','message':str(e)}),flush=True);sys.exit(2)
