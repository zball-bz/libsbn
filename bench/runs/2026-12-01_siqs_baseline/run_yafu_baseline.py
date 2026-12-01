#!/usr/bin/env python3
"""Run YAFU SIQS baseline on bench/runs/2026-12-01_siqs_baseline/suite.json."""
import json, os, re, shutil, subprocess, sys, tempfile, time

ROOT = "/home/dev/bigint/libsbn_v4"
BIN = os.path.join(ROOT, "build/ext/yafu/siqs_demo")
SUITE_PATH = os.path.join(ROOT, "bench/runs/2026-12-01_siqs_baseline/suite.json")
OUT_JSON = os.path.join(ROOT, "bench/runs/2026-12-01_siqs_baseline/yafu_baseline.json")

def parse_yafu(out, wall_s, p_expect, q_expect):
    def find_f(pat):
        m = re.findall(pat, out)
        return float(m[-1]) if m else None
    def find_s(pat):
        m = re.findall(pat, out)
        return m[-1] if m else None

    ok = (p_expect in out) and (q_expect in out)
    return {
        "ok": ok,
        "wall_s": round(wall_s, 4),
        "siqs_s": find_f(r"SIQS elapsed time\s*=\s*([0-9.]+)\s*seconds"),
        "qs_s": find_f(r"QS elapsed time\s*=\s*([0-9.]+)\s*seconds"),
        "med_sieve_s": find_f(r"Med sieve time:\s*([0-9.]+)\s*sec"),
        "large_sieve_s": find_f(r"Large sieve time:\s*([0-9.]+)\s*sec"),
        "tdiv_s": find_f(r"Tdiv time:\s*([0-9.]+)\s*sec"),
        "poly_s": find_f(r"Poly update time:\s*([0-9.]+)\s*sec"),
        "lanczos_s": find_f(r"Lanczos elapsed time\s*=\s*([0-9.]+)\s*seconds"),
        "sqrt_s": find_f(r"Sqrt elapsed time\s*=\s*([0-9.]+)\s*seconds"),
        "fb_size": find_s(r"factor base:\s*(\d+)\s*primes"),
        "polys": find_s(r"sieving required (\d+) total polynomials"),
        "a_polys": find_s(r"\((\d+) 'A' polynomials\)"),
        "rels": find_s(r"read (\d+) relations"),
        "cycles": find_s(r"found (\d+) cycles"),
        "matrix": find_s(r"matrix is (\d+ x \d+)"),
        "lanczos_iters": find_s(r"lanczos halted after (\d+) iterations"),
    }

def run_one(entry, threads):
    tmpd = tempfile.mkdtemp(prefix="yafu_siqs_")
    try:
        cpus = "0" if threads == 1 else f"0-{threads - 1}"
        cmd = [
            "taskset", "-c", cpus,
            BIN, f"siqs({entry['n']})",
            "-v", "-threads", str(threads), "-seed", "1234567"
        ]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=tmpd, capture_output=True, text=True, timeout=600)
        wall = time.monotonic() - t0
        out = proc.stdout + "\n" + proc.stderr
        rec = parse_yafu(out, wall, entry["p"], entry["q"])
        rec["name"] = entry["name"]
        rec["digits"] = entry["digits"]
        rec["bits"] = entry["bits"]
        rec["threads"] = threads
        rec["rc"] = proc.returncode
        return rec
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)

def main():
    suite = {e["name"]: e for e in json.load(open(SUITE_PATH))}
    plan = [
        ("c50_0", 1), ("c60_0", 1), ("c70_0", 1), ("c80_0", 1),
        ("c60_0", 16), ("c70_0", 16), ("c80_0", 16), ("c90_0", 16),
        ("c95_0", 16), ("c100_0", 16), ("rsa100", 16),
    ]
    results = []
    print(f"{'Case':8s} {'T':>2s} {'OK':>3s} {'Wall(s)':>8s} {'QS(s)':>8s} {'Lanc(s)':>8s} {'Sqrt(s)':>7s} {'Matrix':>16s} {'Cycles':>8s}")
    print("-" * 78)
    for name, th in plan:
        r = run_one(suite[name], th)
        results.append(r)
        print(f"{name:8s} {th:2d} {'YES' if r['ok'] else 'NO':>3s} "
              f"{r['wall_s']:8.3f} {r['qs_s'] or 0:8.3f} {r['lanczos_s'] or 0:8.3f} "
              f"{r['sqrt_s'] or 0:7.3f} {str(r['matrix'] or '-'):>16s} {str(r['cycles'] or '-'):>8s}",
              flush=True)
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
