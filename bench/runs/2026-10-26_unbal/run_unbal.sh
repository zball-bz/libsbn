#!/bin/sh
# The unbalanced products' routes (docs/design/unbalanced.md step 5). usage: run_unbal.sh TIMERS_DIR PART (the timers
# built by tools/build.py ndjson --out TIMERS_DIR; deleted after the runs). PART:
#   tune   tune unbal BASE OUT rounds=5 sample=100 on bh's W8 set (the team 12-15, 8-11; the serial rows on its first CPU,
#          the widths 2, 4, 8 on its ranks), BASE = bench/rules/tuning-2026-10-26m.bin, OUT = ...-26n.bin
set -eu
T=${1:?timers}
R=/home/dev/bigint/libsbn_v4-unbal/bench/rules
case ${2:?part} in
tune) exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w8 --name tune-unbal --tag unbalanced -- \
        $T/tune unbal $R/tuning-2026-10-26m.bin $R/tuning-2026-10-26n.bin rounds=5 sample=100 cpus=12,13,14,15,8,9,10,11 ;;
esac
