#!/usr/bin/env python3
"""Static map of y-cruncher's stripped binary: functions (from .eh_frame FDE ranges), the .rodata strings each
function references (its error-message names), and the direct call graph.
usage: ycmap.py BINARY ASM OUT.json   (ASM = objdump -d --no-show-raw-insn -M intel BINARY)"""
import json, re, subprocess, sys, bisect

binary, asm, out = sys.argv[1:4]
fdes = []
for line in subprocess.run(['readelf', '--debug-dump=frames', binary], capture_output=True, text=True).stdout.splitlines():
    m = re.search(r' FDE .* pc=([0-9a-f]+)\.\.([0-9a-f]+)', line)
    if m: fdes.append((int(m.group(1), 16), int(m.group(2), 16)))
fdes.sort()
starts = [a for a, _ in fdes]
def func_of(x):
    i = bisect.bisect_right(starts, x) - 1
    return fdes[i][0] if i >= 0 and x < fdes[i][1] else None
# .rodata strings
sec = {}
for line in subprocess.run(['readelf', '-S', '-W', binary], capture_output=True, text=True).stdout.splitlines():
    m = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)', line)
    if m: sec[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16), int(m.group(4), 16))
addr, off, size = sec['.rodata']
data = open(binary, 'rb').read()[off:off + size]
strings = {}
for m in re.finditer(rb'[\x20-\x7e\t\n]{4,}', data):
    strings[addr + m.start()] = m.group().decode()
skeys = sorted(strings)
def string_at(x):
    i = bisect.bisect_right(skeys, x) - 1
    if i < 0: return None
    s = skeys[i]
    return strings[s][x - s:] if x < s + len(strings[s]) else None
refs, calls = {}, {}
pat_ref = re.compile(r'^\s*([0-9a-f]+):\s.*# ([0-9a-f]+)')
pat_imm = re.compile(r'[ ,\[]0x([0-9a-f]{6,8})\b')
pat_call = re.compile(r'^\s*([0-9a-f]+):\s+(call|jmp)\s+([0-9a-f]+)\b')
for line in open(asm):
    m = pat_call.match(line)
    if m:
        f = func_of(int(m.group(1), 16)); t = int(m.group(3), 16)
        if f is not None and (m.group(2) == 'call' or func_of(t) != f):
            calls.setdefault(f, set()).add(t)
        continue
    m = pat_ref.match(line)
    xs = [int(m.group(2), 16)] if m else []
    xs += [int(h, 16) for h in pat_imm.findall(line.split('#')[0])]
    for x in xs:
        if addr <= x < addr + size:
            s = string_at(x)
            if s:
                f = func_of(int(line.split(':')[0], 16))
                if f is not None: refs.setdefault(f, []).append(s[:120])
json.dump({'functions': [[a, b] for a, b in fdes],
           'refs': {hex(k): v for k, v in refs.items()},
           'calls': {hex(k): sorted(hex(t) for t in v) for k, v in calls.items()}}, open(out, 'w'))
print(len(fdes), 'functions', len(refs), 'with strings', sum(len(v) for v in calls.values()), 'call edges')
