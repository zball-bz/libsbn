#!/bin/sh
# fp port, step 5 (docs/design/fp-port.md): v4 (libsbn4.a, ver v4-1025m) and libsbn v3-u52 HEAD 1a431a5 (a fresh build of
# its archive, ver u52-1025) in the same processes, bench/ndjson/fpbench.cpp, the eight fp methods on the fp grid, hot and
# cold, 24 link layouts (one process each; 6 do not resolve cold mode, see README.md), W1, no cool-down. usage:
# run_fp.sh TIMERS_DIR (fpbench.L1 .. .L24 from
# FPBENCH_V3_ARCHIVE=<v3-u52 archive> tools/build.py ndjson --out TIMERS_DIR; the timers are deleted after the run).
set -eu
T=${1:?timers}
export V4_VER=v4-1025m V4_CODE=c830b1c0936ce0c7 V3_VER=u52-1025 V3_CODE=37fec81c17e533b2
L=""
for i in $(seq 1 24); do L="$L $T/fpbench.L$i"; done
exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-port-1025-l24 --tag fp-port -- $L time
