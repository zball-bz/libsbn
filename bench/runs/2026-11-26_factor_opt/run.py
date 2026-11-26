#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build and run bench/runs/2026-11-26_factor_opt/probe.cpp pinned to CPU 3 with v3 benchmark locks."""
import fcntl
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOCKS = [
    "/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock",
    "/home/dev/bigint/libsbn_v3/build/benchmark.lock",
]

def take_locks():
    held = []
    for p in LOCKS:
        f = open(p, "a")
        fcntl.flock(f, fcntl.LOCK_EX)
        held.append(f)
    return held

def read_proc_stat():
    res = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            parts = line.split()
            res[parts[0]] = [int(x) for x in parts[1:]]
    return res

def main():
    if len(sys.argv) < 3:
        print("usage: run.py <out.jsonl> <exp1|exp2|...|final> [tag]", file=sys.stderr)
        return 2
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    args = sys.argv[2:]
    scratch = ROOT / "build/scratch/factor_opt"
    scratch.mkdir(parents=True, exist_ok=True)
    exe = scratch / "probe"

    held = take_locks()
    try:
        comp_obj = scratch / "factor_comp.o"
        flint_inc = "/home/dev/bigint/libsbn_v3/experiments/.work/flint37_gmpzen3_2026-10-07/install/include"
        gmp_inc = "/home/dev/bigint/libsbn_v3/experiments/.work/gmp630_zen3_2026-10-07/install/include"
        flint_lib = "/home/dev/bigint/libsbn_v3/experiments/.work/flint37_gmpzen3_2026-10-07/install/lib/libflint.a"
        gmp_lib = "/home/dev/bigint/libsbn_v3/experiments/.work/gmp630_zen3_2026-10-07/install/lib/libgmp.a"
        mpfr_lib = "/usr/lib/x86_64-linux-gnu/libmpfr.a"

        common_flags = [
            "-O2", "-g", "-Wall", "-Wextra", "-Werror", "-std=c++20", "-fno-exceptions", "-fno-rtti",
            "-march=x86-64-v4", "-madx", "-mavx512ifma", "-mavx512vbmi", "-mavx512vbmi2",
            "-mavx512vpopcntdq", "-mpclmul", "-mvpclmulqdq", "-mtune=znver5",
        ]
        subprocess.run([
            "taskset", "-c", "2-5", "clang++", *common_flags,
            "-Ibuild/ext/hurchalla-factoring/include",
            "-Ibuild/ext/hurchalla-modular_arithmetic/modular_arithmetic/include",
            "-Ibuild/ext/hurchalla-modular_arithmetic/montgomery_arithmetic/include",
            "-Ibuild/ext/hurchalla-util/include",
            f"-I{flint_inc}", f"-I{gmp_inc}",
            "-c", "bench/ops/factor_comp.cpp", "-o", str(comp_obj),
        ], cwd=ROOT, check=True)
        subprocess.run([
            "taskset", "-c", "2-5", "clang++", *common_flags, "-I.", "-Isrc", "-fuse-ld=lld",
            "bench/runs/2026-11-26_factor_opt/probe.cpp", str(comp_obj),
            "build/native/libsbn4.a", flint_lib, mpfr_lib, gmp_lib, "-lm", "-pthread",
            "-o", str(exe),
        ], cwd=ROOT, check=True)

        s0 = read_proc_stat()
        with open(out, "a") as f:
            proc = subprocess.run(["taskset", "-c", "3", str(exe), *args], cwd=ROOT, stdout=f)
        s1 = read_proc_stat()
        busy = []
        for c in ("cpu3", "cpu19", "cpu6", "cpu7", "cpu22", "cpu23"):
            if c in s0 and c in s1:
                tot = sum(y - x for x, y in zip(s0[c], s1[c]))
                idl = (s1[c][3] + s1[c][4]) - (s0[c][3] + s0[c][4])
                busy.append(f"{c} {100.0 * (tot - idl) / max(1, tot):.1f}%")
        with open(str(out) + ".busy", "a") as fb:
            fb.write(" ".join(busy) + "\n")
        return proc.returncode
    finally:
        subprocess.run(["rm", "-rf", str(scratch)], check=False)
        del held

if __name__ == "__main__":
    sys.exit(main())
