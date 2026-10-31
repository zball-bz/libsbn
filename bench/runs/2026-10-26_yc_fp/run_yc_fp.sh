#!/bin/sh
# fpbench inside y-cruncher's process (README.md): y-cruncher's BigFloat reciprocal, division, inverse square root, its
# square root as x times the inverse square root, and its multiply, against libsbn v4 (v4-1026p's code, built position
# independent: ver v4-1026p-pic) in the same process, the same loops and operands (fpbench's harness v4-fpbench-2, hot).
# usage: run_yc_fp.sh OUT PART (OUT: the helper's build directory, deleted after the runs). PART:
#   build  the helper (build.py OUT) on CPUs 2-5 under both benchmark locks
#   w1     inv fdiv rsqrt fsqrt fmul, k 1..2^20, hot, one process (y-cruncher's share under 2 min per method)
set -eu
OUT=${1:?the helper directory}
HERE=$(cd "$(dirname "$0")" && pwd)
case ${2:?part} in
build) exec flock /home/dev/bigint/libsbn_v3-u52/build/benchmark.lock flock /home/dev/bigint/libsbn_v3/build/benchmark.lock \
         taskset -c 2-5 python3 -B "$HERE/build.py" "$OUT" ;;
esac
ID="$OUT/identity.json"
export YC_FP_HELPER=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['helper'])" "$ID")
export YC_FP_HELPER_SHA256=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['helper_sha256'])" "$ID")
export V4_VER=v4-1026p-pic V4_CODE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['code'])" "$ID")
case $2 in
w1) export OPS=inv,div,rsqrt,sqrt,mul ROWS=v4,yc MODES=hot KMAX=1048576
    exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-yc-w1 --tag fp-large -- "$HERE/launcher.py" time ;;
esac
