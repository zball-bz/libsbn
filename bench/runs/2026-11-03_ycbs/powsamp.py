#!/usr/bin/env python3
# powsamp.py OUT -- CMD...: CMD with the APU's PPT (amdgpu hwmon power1_input, W) and Tctl (k10temp) sampled every
# 50 ms by this process (it pins itself to CPU 31), written as "t_since_start ppt_w tctl_c" lines to OUT.
import os, sys, time, subprocess, glob, threading
out = sys.argv[1]; cmd = sys.argv[sys.argv.index('--') + 1:]
def hw(name):
    for h in glob.glob('/sys/class/hwmon/hwmon*'):
        if open(h + '/name').read().strip() == name: return h
ppt = hw('amdgpu') + '/power1_input'; tctl = hw('k10temp') + '/temp1_input'
rows = []; stop = threading.Event(); t0 = time.monotonic()
def loop():
    os.sched_setaffinity(0, {31})
    while not stop.is_set():
        rows.append((time.monotonic() - t0, int(open(ppt).read()) / 1e6, int(open(tctl).read()) / 1e3))
        time.sleep(0.05)
th = threading.Thread(target=loop); th.start()
r = subprocess.run(cmd)
stop.set(); th.join()
with open(out, 'w') as f:
    for t, p, c in rows: f.write('%.3f %.2f %.1f\n' % (t, p, c))
sys.exit(r.returncode)
