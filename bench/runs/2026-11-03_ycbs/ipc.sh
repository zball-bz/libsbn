#!/bin/sh
# ipc.sh OUT CMD...: task-clock, cycles and instructions every 100 ms (user and kernel)
o=$1; shift
exec perf stat -I 100 -x, -o "$o" -e task-clock,cycles,instructions -- "$@"
