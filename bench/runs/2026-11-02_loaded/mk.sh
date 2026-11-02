#!/bin/sh
# Builds the probes into build/scratch/loaded (never kept; delete after). Under both benchmark locks on CPUs 2-5.
set -e
cd /home/dev/bigint/libsbn_v4
R=bench/runs/2026-11-02_loaded O=build/scratch/loaded
mkdir -p $O
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
X=""
if [ -n "$PROBE" ]; then   # the timers of bench/runs/2026-11-02_1e9 (probe_engine.diff, probe_chain.diff) on the engine
  cp src/series/engine.cpp $O/engine_probe.cpp && patch -s $O/engine_probe.cpp bench/runs/2026-11-02_1e9/probe_engine.diff
  cp src/series/chain.cpp $O/chain_probe.cpp && patch -s $O/chain_probe.cpp bench/runs/2026-11-02_1e9/probe_chain.diff
  clang++ $F -c $O/engine_probe.cpp -o $O/engine_probe.o
  clang++ $F -c $O/chain_probe.cpp -o $O/chain_probe.o
  X="$O/engine_probe.o $O/chain_probe.o"
fi
for p in "$@"; do clang++ $F $R/$p.cpp $X build/native/libsbn4.a -pthread -lm -o $O/$p; done
