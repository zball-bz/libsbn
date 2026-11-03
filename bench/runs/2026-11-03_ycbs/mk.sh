#!/bin/sh
# The probes into build/scratch/ycbs (never kept; delete after): mk.sh NAME... Under both benchmark locks on CPUs 2-5.
#   PROBE=1: 2026-11-03_e's engine timers (probe_engine.diff + instr0.py) and 2026-11-02_1e9's chain timers linked first;
#   MINWB=1: the engine with env MINW (instr_minw.py: forks stop at parts of MINW ranks);
#   PROBE2=1 (with PROBE): each product's time by width and log2 of its total (2026-11-03_e/instr.py).
set -e
cd /home/dev/bigint/libsbn_v4
O=build/scratch/ycbs R=bench/runs/2026-11-03_ycbs E=bench/runs/2026-11-03_e
mkdir -p $O
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
X=""
if [ -n "$PROBE" ]; then
  cp src/series/engine.cpp $O/engine_probe.cpp
  if ! patch -s $O/engine_probe.cpp $E/probe_engine.diff; then echo "probe_engine.diff FAILED"; exit 1; fi
  python3 $E/instr0.py $O/engine_probe.cpp
  [ -n "$PROBE2" ] && python3 $E/instr.py $O/engine_probe.cpp
  cp src/series/chain.cpp $O/chain_probe.cpp
  if ! patch -s $O/chain_probe.cpp bench/runs/2026-11-02_1e9/probe_chain.diff; then echo "probe_chain.diff FAILED"; exit 1; fi
  clang++ $F -c $O/engine_probe.cpp -o $O/engine_probe.o
  clang++ $F -c $O/chain_probe.cpp -o $O/chain_probe.o
  X="$O/engine_probe.o $O/chain_probe.o"
fi
if [ -n "$MINWB" ]; then
  cp src/series/engine.cpp $O/engine_minw.cpp && python3 $R/instr_minw.py $O/engine_minw.cpp
  clang++ $F -c $O/engine_minw.cpp -o $O/engine_minw.o
  X="$X $O/engine_minw.o"
fi
for p in "$@"; do clang++ $F -no-pie $R/$p.cpp $X build/native/libsbn4.a -pthread -lm -o $O/$p; done
