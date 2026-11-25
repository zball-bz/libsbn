#!/usr/bin/env python3
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QUIET = ROOT / "bench/runs/2026-10-30_mem/quiet.py"
FP_DIR = ROOT / "build/ab/fp_1126opt"
BH = "/home/dev/bigint/bh/bin/bh"
LOCKED = [
    "flock",
    "-w",
    "60",
    "/home/dev/bigint/libsbn_v3-u52/build/benchmark.lock",
    "taskset",
    "-c",
    "2-5",
    BH,
]

MUL_SPECS = [
    ("mul-v4-1126opt-w1", 3),
    ("mul-v4-1126opt-w8", 3),
    ("mul-v4-1126opt-w16", 12),
]

DIV_SPECS = [
    ("divrem-v4-1126opt-w1", 3),
    ("divrem-v4-1126opt-w8", 3),
    ("divrem-v4-1126opt-w16", 12),
    ("div-v4-1126opt-w1", 3),
    ("div-v4-1126opt-w8", 3),
    ("div-v4-1126opt-w16", 12),
    ("divexact-v4-1126opt-w1", 3),
    ("divexact-v4-1126opt-w8", 3),
    ("divexact-v4-1126opt-w16", 12),
]

FP_WIDTHS = [
    (1, 3),
    (8, 3),
    (16, 12),
]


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
            # proc layout seed cpus T wait GHz exit wall sib% srv% nivcsw irq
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
            r"\b([1-9]\d*)\s+(?:missing|rejected|refused)\b",
            r"\b(?:missing|rejected|refused)\s*[:=]\s*([1-9]\d*)\b",
        ):
            for cnt in re.findall(pat, text, flags=re.I):
                bad.append(f"points={cnt}")
    return bad


def run_quiet(windows: int) -> None:
    env = dict(os.environ, QUIET_N=str(windows))
    subprocess.run([sys.executable, "-B", str(QUIET)], env=env, check=True)


def run_perfrun_spec(name: str, windows: int, tries: int = 3) -> bool:
    for t in range(1, tries + 1):
        run_quiet(windows)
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
            print(f"{name} try {t}: rc={proc.returncode} no clean done ({tail})", flush=True)
            if m:
                subprocess.run(LOCKED + ["tag", m.group(1), "+invalid"], capture_output=True)
            time.sleep(30)
            continue
        uuid = m.group(1)
        ls_res = subprocess.run(LOCKED + ["ls", uuid], capture_output=True, text=True)
        bad = inspect_hygiene(ls_res.stdout, out)
        hyg = next((l for l in ls_res.stdout.splitlines() if l.startswith("hygiene:")), "hygiene: ?")
        if not bad:
            print(f"{name} try {t}: {uuid} OK ({hyg[:160]})", flush=True)
            return True
        subprocess.run(LOCKED + ["tag", uuid, "+invalid"], capture_output=True)
        print(f"{name} try {t}: {uuid} INVALID ({', '.join(bad)})", flush=True)
        time.sleep(30)
    return False


def run_fp_width(w: int, windows: int, tries: int = 3) -> bool:
    l1 = FP_DIR / "fpbench.L1"
    l2 = FP_DIR / "fpbench.L2"
    if not l1.exists() or not l2.exists():
        raise FileNotFoundError(f"missing fpbench timers under {FP_DIR}")
    for t in range(1, tries + 1):
        run_quiet(windows)
        env = dict(
            os.environ,
            V4_VER="v4-1126opt",
            V4_CODE="a153f8204ca19ffe",
            ROWS="v4",
            OPS="inv,div,sqrt",
            KMIN="1024",
            KMAX="4194304",
            MODES="hot",
        )
        proc = subprocess.run(
            [
                BH,
                "run",
                "--no-cool",
                "--cpuset",
                f"w{w}",
                "--name",
                f"fp-v4-1126opt-w{w}",
                "--tag",
                "v4-div",
                "--tag",
                "opt-1126",
                "--",
                str(l1),
                str(l2),
                "time",
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        out = proc.stdout
        m = re.search(r"\b([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b", out)
        if proc.returncode != 0 or not m:
            tail = " | ".join(out.strip().splitlines()[-4:])
            print(f"fp-w{w} try {t}: rc={proc.returncode} no run ({tail})", flush=True)
            if m:
                subprocess.run(LOCKED + ["tag", m.group(1), "+invalid"], capture_output=True)
            time.sleep(30)
            continue
        uuid = m.group(1)
        ls_res = subprocess.run(LOCKED + ["ls", uuid], capture_output=True, text=True)
        bad = inspect_hygiene(ls_res.stdout, out)
        hyg = next((l for l in ls_res.stdout.splitlines() if l.startswith("hygiene:")), "hygiene: ?")
        if not bad:
            print(f"fp-w{w} try {t}: {uuid} OK ({hyg[:160]})", flush=True)
            return True
        subprocess.run(LOCKED + ["tag", uuid, "+invalid"], capture_output=True)
        print(f"fp-w{w} try {t}: {uuid} INVALID ({', '.join(bad)})", flush=True)
        time.sleep(30)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=["mul", "div", "fp", "all"], required=True)
    args = ap.parse_args()

    failures: list[str] = []
    if args.batch in ("mul", "all"):
        for spec, win in MUL_SPECS:
            if not run_perfrun_spec(spec, win):
                failures.append(spec)
    if args.batch in ("div", "all"):
        for spec, win in DIV_SPECS:
            if not run_perfrun_spec(spec, win):
                failures.append(spec)
    if args.batch in ("fp", "all"):
        for w, win in FP_WIDTHS:
            if not run_fp_width(w, win):
                failures.append(f"fp-w{w}")

    if failures:
        print(f"FAILED: {', '.join(failures)}", flush=True)
        return 1
    print(f"BATCH {args.batch} COMPLETE (0 failures)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
