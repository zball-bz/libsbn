# SPDX-License-Identifier: LGPL-3.0-or-later
"""Link-layout variants of a driver (tools/build.py bench, bench/ab/ab.py; why: bench/runs/2026-10-21_layout).

The same code is a few per cent faster or slower per route depending on where the linker puts its functions. A
layout is an order of every function, sorted by hash(seed, name) and given to lld --symbol-ordering-file (the library
is compiled with -ffunction-sections). Two builds linked with the same seed keep the functions they share in the
same relative order, so their difference is only what the change itself moves."""
import hashlib
import subprocess


def function_symbols(paths):
    """names of the functions defined in these objects and archives"""
    names = set()
    for p in paths:
        nm = subprocess.run(['llvm-nm', '--defined-only', '-P', str(p)], capture_output=True, text=True, check=True).stdout
        names.update(f[0] for f in (line.split() for line in nm.splitlines()) if len(f) >= 2 and f[1] in 'TtWw')
    return names


def order(seed, names):
    return sorted(names, key=lambda n: hashlib.blake2b(f'{seed}:{n}'.encode(), digest_size=8).digest())


def write_order(seed, names, path):
    """the ordering file for lld: -Wl,--symbol-ordering-file=PATH -Wl,--no-warn-symbol-ordering"""
    path.write_text(''.join(n + '\n' for n in order(seed, names)))


LINK_FLAGS = ['-Wl,--no-warn-symbol-ordering']
