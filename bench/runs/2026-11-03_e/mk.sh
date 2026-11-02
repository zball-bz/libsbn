#!/bin/sh
# The probes into build/scratch/e (never kept; delete after): mk.sh NAME...
#   PROBE=1: the engine and chain with the timers (probe_engine.diff + instr0.py: the forks', merges' and serial
#            subtrees' walls; the forced W1 routes LO / BAILEY) and 2026-11-02_1e9's probe_chain.diff linked first;
#   PROBE2=1 (with PROBE): each product's time and DRAM fills by width and log2 of its total (instr.py);
#   PROBE3=1 (with PROBE): the shared merges' outcomes by size and width, direct or copied D (instr2.py).
# Under both benchmark locks on CPUs 2-5 (AGENTS.md).
set -e
cd /home/dev/bigint/libsbn_v4
R=bench/runs/2026-11-03_e O=build/scratch/e
mkdir -p $O/yc
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
X=""
if [ -n "$PROBE" ]; then
  cp src/series/engine.cpp $O/engine_probe.cpp && patch -s $O/engine_probe.cpp $R/probe_engine.diff && python3 $R/instr0.py $O/engine_probe.cpp
  [ -n "$PROBE2" ] && python3 $R/instr.py $O/engine_probe.cpp
  [ -n "$PROBE3" ] && python3 $R/instr2.py $O/engine_probe.cpp
  cp src/series/chain.cpp $O/chain_probe.cpp && patch -s $O/chain_probe.cpp bench/runs/2026-11-02_1e9/probe_chain.diff
  clang++ $F -c $O/engine_probe.cpp -o $O/engine_probe.o
  clang++ $F -c $O/chain_probe.cpp -o $O/chain_probe.o
  X="$O/engine_probe.o $O/chain_probe.o"
fi
for p in "$@"; do clang++ $F $R/$p.cpp $X build/native/libsbn4.a -pthread -lm -o $O/$p; done
