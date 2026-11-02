#!/bin/sh
# The probes into build/scratch/leaf (never kept; delete after): mk.sh NAME... (non-PIE, so perf's IPs match the
# disassembly). Under both benchmark locks on CPUs 2-5.
set -e
cd /home/dev/bigint/libsbn_v4
O=build/scratch/leaf R=bench/runs/2026-11-03_leaf
mkdir -p $O
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
for p in "$@"; do clang++ $F -no-pie $R/$p.cpp build/native/libsbn4.a -pthread -lm -o $O/$p; done
