#!/bin/sh
# perfrun facts_tool: the plan facts of v4.mul from the unbalanced branch's driver (bench/perf/mul_facts.py)
exec python3 -B /home/dev/bigint/libsbn_v4-unbal/bench/perf/mul_facts.py /home/dev/bigint/libsbn_v4-unbal/build/native/bench/perf_mul_v4 "$1"
