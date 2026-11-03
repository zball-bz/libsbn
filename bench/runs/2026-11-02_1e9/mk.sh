#!/bin/sh
# Builds the probes into build/scratch/1e9 (never kept; delete after): mk.sh NAME... ; PROBE=1: ptree's engine and
# chain with the timers and the forced W1 routes (probe_engine.diff, probe_chain.diff) linked before the archive.
# Under both benchmark locks on CPUs 2-5 (AGENTS.md).
set -e
cd /home/dev/bigint/libsbn_v4
R=bench/runs/2026-11-02_1e9 O=build/scratch/1e9
mkdir -p $O/yc
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
X=""
if [ -n "$PROBE" ]; then
  cp src/series/engine.cpp $O/engine_probe.cpp && patch -s $O/engine_probe.cpp $R/probe_engine.diff
  cp src/series/chain.cpp $O/chain_probe.cpp && patch -s $O/chain_probe.cpp $R/probe_chain.diff
  clang++ $F -c $O/engine_probe.cpp -o $O/engine_probe.o
  clang++ $F -c $O/chain_probe.cpp -o $O/chain_probe.o
  X="$O/engine_probe.o $O/chain_probe.o"
fi
for p in "$@"; do clang++ $F $R/$p.cpp $X build/native/libsbn4.a -pthread -lm -o $O/$p; done
