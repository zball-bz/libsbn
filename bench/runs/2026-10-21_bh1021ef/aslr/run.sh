#!/bin/sh
T=$(ls /sys/class/hwmon/*/name | xargs grep -l k10temp | sed 's/name/temp1_input/')
cool(){ i=0; while [ $(cat $T) -gt 50000 ] && [ $i -lt 240 ]; do sleep 0.25; i=$((i+1)); done; }
for r in 1 2 3 4 5 6; do
  cool; SBN_PERF_CPU=3 /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/aslr/drv --run /home/dev/bigint/libsbn_v4/bench/ab/req_strat.tsv 600 > /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/aslr/aslr_$r.out 2>&1
  cool; SBN_PERF_CPU=3 setarch -R /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/aslr/drv --run /home/dev/bigint/libsbn_v4/bench/ab/req_strat.tsv 600 > /tmp/claude-1000/-home-dev-bigint-libsbn-v3-u52/fb056836-322c-4d49-ad98-05a81dc42c9b/scratchpad/aslr/fixed_$r.out 2>&1
done
