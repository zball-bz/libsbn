#!/bin/sh
# perfrun facts_tool: the plan facts of v4.mul from this campaign's driver
exec python3 -B /home/dev/bigint/libsbn_v4-api/bench/perf/mul_facts.py /home/dev/bigint/libsbn_v4-api/build/native/bench/perf_mul_v4 "$1"
