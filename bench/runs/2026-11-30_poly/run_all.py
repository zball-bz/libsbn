#!/usr/bin/env python3
"""Sequential bh perfrun campaign runner for FLINT 3.7 baseline + libsbn v4-1130poly."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUIET = ROOT / "bench/runs/2026-10-30_mem/quiet.py"
LEDGER = HERE / "budget_ledger.json"
BH = "/home/dev/bigint/bh/bin/bh"

SPECS = [
    "poly_mul_64-flint",
    "poly_mul_64-v4-1130poly",
    "poly_mul_256-flint",
    "poly_mul_256-v4-1130poly",
    "poly_mul_512-flint",
    "poly_mul_512-v4-1130poly",
    "poly_mul_1024-flint",
    "poly_mul_1024-v4-1130poly",
    "poly_mul_2048-flint",
    "poly_mul_2048-v4-1130poly",
    "poly_inv_512-flint",
    "poly_inv_512-v4-1130poly",
    "poly_roots_512-flint",
    "poly_roots_512-v4-1130poly",
    "poly_eval_512-flint",
    "poly_eval_512-v4-1130poly",
    "poly_eval_precomp_512-flint",
    "poly_eval_precomp_512-v4-1130poly",
]


def clear_ledger_key(key: str) -> None:
    if not LEDGER.exists():
        return
    try:
        data = json.loads(LEDGER.read_text() or "{}")
    except ValueError:
        return
    if key in data:
        del data[key]
        LEDGER.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def inspect_hygiene(ls_text: str, run_out: str) -> list[str]:
    bad: list[str] = []
    lines = ls_text.splitlines()
    if lines:
        m = re.search(r"\bstatus\s+(\S+)", lines[0])
        if not m or m.group(1) != "done":
            bad.append(f"status={m.group(1) if m else '?'}")

    in_procs = False
    hygiene_lines: list[str] = []
    for line in lines:
        if line.startswith("proc layout "):
            in_procs = True
            continue
        if in_procs:
            if re.match(r"^\d+\s+series:", line):
                in_procs = False
                continue
            cols = line.split()
            if len(cols) >= 11 and cols[0].isdigit() and cols[1] != "query":
                exit_col = cols[7]
                sib_col = cols[9]
                srv_col = cols[10]
                if exit_col != "0":
                    bad.append(f"p{cols[0]} exit={exit_col}")
                if sib_col != "-":
                    for tok in sib_col.split(","):
                        if float(tok) > 10.0:
                            bad.append(f"p{cols[0]} sib={tok}%")
                if srv_col != "-":
                    for tok in srv_col.split(","):
                        if float(tok) > 25.0:
                            bad.append(f"p{cols[0]} srv={tok}%")
        if line.startswith("hygiene:"):
            hygiene_lines.append(line)

    hyg = " ".join(hygiene_lines)
    for c, p in re.findall(r"sibling (\d+) busy (\d+)%", hyg):
        if int(p) > 10:
            bad.append(f"sibling {c} {p}%")
    for c, p in re.findall(r"server cpu (\d+) busy (\d+)%", hyg):
        if int(p) > 25:
            bad.append(f"server {c} {p}%")
    if "exit" in hyg and "exit 0" not in hyg:
        bad.append("hyg-exit")
    for text in (hyg, run_out):
        for pat in (
            r"\b([1-9]\d*)\s+(?:points not timed|skip records|missing|rejected|refused)\b",
            r"\b(?:missing|rejected|refused)\s*[:=]\s*([1-9]\d*)\b",
        ):
            for cnt in re.findall(pat, text, flags=re.I):
                bad.append(f"points={cnt}")
    return bad


def run_quiet(windows: int = 3) -> None:
    if QUIET.exists():
        env = dict(os.environ, QUIET_N=str(windows))
        subprocess.run([sys.executable, "-B", str(QUIET)], env=env, check=True)


def run_spec(name: str, tries: int = 3) -> bool:
    for t in range(1, tries + 1):
        run_quiet(3)
        proc = subprocess.run(
            [BH, "perfrun", f"specs/{name}.json", "--ledger", "budget_ledger.json"],
            cwd=HERE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        out = proc.stdout
        m = re.search(r"^run ([0-9a-f-]{36}) done", out, re.M)
        if proc.returncode != 0 or not m:
            tail = " | ".join(out.strip().splitlines()[-4:])
            print(f"{name} try {t}: rc={proc.returncode} ({tail})", flush=True)
            if m:
                subprocess.run([BH, "tag", m.group(1), "+invalid"], capture_output=True)
            else:
                m2 = re.search(r"^run ([0-9a-f-]{36}):", out, re.M)
                if m2:
                    subprocess.run([BH, "tag", m2.group(1), "+invalid"], capture_output=True)
            clear_ledger_key(name)
            if "unsupported operations" in out or "ValueError:" in out or "driver --query failed" in out:
                return False
            time.sleep(20)
            continue
        uuid = m.group(1)
        ls_res = subprocess.run([BH, "ls", uuid], capture_output=True, text=True)
        bad = inspect_hygiene(ls_res.stdout, out)
        hyg = next((l for l in ls_res.stdout.splitlines() if l.startswith("hygiene:")), "hygiene: ?")
        if not bad:
            print(f"{name} try {t}: OK ({hyg[:160]})", flush=True)
            return True
        subprocess.run([BH, "tag", uuid, "+invalid"], capture_output=True)
        clear_ledger_key(name)
        print(f"{name} try {t}: INVALID ({', '.join(bad)})", flush=True)
        time.sleep(20)
    return False


def main() -> int:
    targets = [a[:-5] if a.endswith(".json") else a for a in sys.argv[1:]] or SPECS
    failures: list[str] = []
    for name in targets:
        if not run_spec(name):
            failures.append(name)
    if failures:
        print(f"FAILED: {', '.join(failures)}", flush=True)
        return 1
    print("ALL 1130POLY SPECS COMPLETE (0 failures)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
