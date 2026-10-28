"""Run a probe at bh's pinned clock (host.json freq_pin via bh/freqpin.py, as bh run times CPU 3): pin CPU 3 and its
sibling (PIN_CPUS=12,13,..: those, at the team clock), run the command, restore. Under the benchmark locks (the
caller's flock). usage: [PIN_CPUS=LIST] pinrun.py CMD ..."""
import json, os, subprocess, sys
sys.path.insert(0, '/home/dev/bigint/bh')
from bh import freqpin
conf = json.load(open(os.path.expanduser('~/.config/bh/host.json')))['freq_pin']
pin = freqpin.Pin(conf, [int(c) for c in os.environ.get('PIN_CPUS', '3').split(',')])
try:
    pin.apply()
    sys.stderr.write('pinned: %s\n' % pin.label())
    r = subprocess.run(sys.argv[1:]).returncode
finally:
    pin.restore()
sys.exit(r)
