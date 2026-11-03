#!/bin/sh
# dram.sh OUT CMD...: DRAM fills into L2 (64-byte lines, near and far) every 50 ms (from 2026-11-03_e/perfrun.sh)
o=$1; shift
exec perf stat -I 50 -x, -o "$o" -e l2_fill_rsp_src.dram_io_near,l2_fill_rsp_src.dram_io_far -- "$@"
