#!/bin/sh
# bh runs of the memory work (README): teams old (v4-1030i, 69af61b5 rebuilt) and new (v4-1030j) interleaved, then the
# new W1 curves, then fp inv/fdiv/fsqrt (fpbench, hot) old and new interleaved on 1 and 16 ranks. usage:
# run_mem.sh BASE_DIR NEW_DIR [FULL_LOG] (drivers and timers; deleted after the runs); bare: perfrun and bh run take the locks and
# pin themselves; 60 s between runs, each after quiet.py (the desktop shares the CPUs).
set -u
cd "$(dirname "$0")"
B=${1:?base drivers} N=${2:?new drivers} LOG=${3:-/dev/null}
perf() {
    echo "== $1"
    python3 -B quiet.py
    /home/dev/bigint/bh/bin/bh perfrun specs/$1.json --ledger budget_ledger.json 2>&1 | tee -a "$LOG" |
        grep -E "^bh: [^s]|^run |done in|not run|rror|skip|invalid|uploaded|exit [1-9]|hygiene"
    sleep 60
}
for s in mul-v4-1030i-w8 mul-v4-1030j-w8 mul-v4-1030i-w16 mul-v4-1030j-w16 divrem-v4-1030i-mt divrem-v4-1030j-mt; do perf $s; done
for s in mul-v4-1030j-w1 divrem-v4-1030j div-v4-1030j sqrtrem-v4-1030j format_int-v4-1030j format_fraction-v4-1030j \
         parse_int-v4-1030j parse_fraction-v4-1030j; do perf $s; done
for w in 1 16; do
    for side in i j; do
        if [ $side = i ]; then T=$B C=105f1074a967c135; else T=$N C=696ff9570d1a1e1f; fi
        echo "== fp $side w$w"
        python3 -B quiet.py
        V4_VER=v4-1030$side V4_CODE=$C ROWS=v4 OPS=inv,div,sqrt KMIN=1024 KMAX=4194304 MODES=hot \
            /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w$w --name fp-mem-v4-1030$side-w$w --tag mem-1030 -- \
            $T/fpbench.L1 $T/fpbench.L2 time 2>&1 | tee -a "$LOG" | grep -E "^bh: [^s]|^run |hygiene|rror|uploaded"
        sleep 60
    done
done
echo "== all done"
