#!/bin/sh
# perfrun facts_tool: the plan facts of v4.mulmid from this campaign's driver
exec python3 -B /home/dev/bigint/libsbn_v4-mulmid/bench/perf/mulmid_facts.py /home/dev/bigint/libsbn_v4-mulmid/build/native/bench/perf_mulmid_v4 "$1"
