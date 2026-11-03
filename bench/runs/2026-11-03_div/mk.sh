#!/bin/sh
# The probes into build/scratch/div (never kept; delete after): mk.sh NAME... Under both benchmark locks on CPUs 2-5.
#   pfdiv: with plan/fp.cpp's timers (instr_fp.py: div_run's steps, inv_run's levels; env BSPEC, NOSPEC_DIV,
#          NOSPEC_INV, NOSPEC_MIN switch the stored spectra in the scratch copy only);
#   pph:   with the NTT48 instances built for the team phase probe (SBN4_NTT48_TEAM_TRACE: knob 15 skips phases).
set -e
mkdir -p /home/dev/bigint/libsbn_v4/build/scratch/div
cd /home/dev/bigint/libsbn_v4
O=build/scratch/div R=bench/runs/2026-11-03_div
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -falign-functions=64"
for p in "$@"; do
  X=""
  if [ "$p" = pfdiv ]; then
    cp src/plan/fp.cpp $O/fp_probe.cpp && python3 $R/instr_fp.py $O/fp_probe.cpp
    clang++ $F -c $O/fp_probe.cpp -o $O/fp_probe.o
    X=$O/fp_probe.o
  fi
  if [ "$p" = pph ]; then
    for np in 7 8 9 10; do clang++ $F -DSBN4_NTT48_TEAM_TRACE -c src/plan/ntt48/np$np.cpp -o $O/np$np.o; done
    X="$O/np7.o $O/np8.o $O/np9.o $O/np10.o"
  fi
  clang++ $F $R/$p.cpp $X build/native/libsbn4.a -pthread -lm -o $O/$p
done
