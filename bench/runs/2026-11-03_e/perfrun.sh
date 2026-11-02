#!/bin/sh
# perfrun.sh OUT CMD...: DRAM fills into L2 (64-byte lines) every 50 ms
o=$1; shift
exec perf stat -I 50 -x, -o "$o" -e l2_fill_rsp_src.dram_io_near,l2_fill_rsp_src.dram_io_far -- "$@"
