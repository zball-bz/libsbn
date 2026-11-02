#!/bin/sh
# v3's example driver on the CPU set: name limbs workers repeats
cd /home/dev/bigint/libsbn_v4/build/scratch/s5/v3
${SBN_PERF_CPUS:+taskset -c $SBN_PERF_CPUS} ./$1 --limbs $2 --workers $3 --repeats $4 | grep '"kind":"run"' | sed 's/.*"bind_ns":\([0-9]*\).*"compute_ns":\([0-9]*\).*"bind_execute_ns":\([0-9]*\).*/\1 \2 \3/' | awk -v n=$1 -v l=$2 -v w=$3 'BEGIN{b=1e30} {if ($3 < b) b = $3} END{printf "v3 w%s %s limbs %s: bind+execute %.4f s\n", w, n, l, b / 1e9}'
