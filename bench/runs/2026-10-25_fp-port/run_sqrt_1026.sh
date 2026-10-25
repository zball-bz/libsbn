#!/bin/sh
# fsqrt rerouted (2026-10-26, README.md section 7): v4 (libsbn4.a, ver v4-1026b: schoolbook k <= 54, Karp-Markstein 55..62,
# the block root 63..512) and libsbn v3-u52 HEAD 1a431a5 (ver u52-1025: the old routes, the machine code of v4-1025m's
# fsqrt) in the same processes, fsqrt only, hot and cold, 24 link layouts, W1, no cool-down. usage: run_sqrt_1026.sh
# TIMERS_DIR (FPBENCH_V3_ARCHIVE=<v3-u52 archive> tools/build.py ndjson --out TIMERS_DIR; the timers are deleted after the
# run). The first candidate (v4-1026a, Karp-Markstein 39..84, code 40f1af8f1db12058) was timed the same way and rejected.
set -eu
T=${1:?timers}
export OPS=sqrt V4_VER=v4-1026b V4_CODE=d6cd145ef5b7169a V3_VER=u52-1025 V3_CODE=37fec81c17e533b2
L=""
for i in $(seq 1 24); do L="$L $T/fpbench.L$i"; done
exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-sqrt-reroute-1026b --tag fp-port -- $L time
