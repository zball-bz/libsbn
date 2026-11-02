#!/bin/sh
exec perf record -F 1999 -o /home/dev/bigint/libsbn_v4/build/scratch/e/perf.data -- "$@"
