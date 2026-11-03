#!/bin/sh
# Builds pdiv into build/scratch/series with fffba2dc's IFMA Hensel kernel as namespace core_old (never kept; delete
# after). Under both benchmark locks on CPUs 2-5.
set -e
cd /home/dev/bigint/libsbn_v4
R=bench/runs/2026-11-03_series O=build/scratch/series
mkdir -p $O
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
git show fffba2dc:src/core/bdiv.cpp | sed -e 's/^namespace sbn4::core {/namespace sbn4::core_old { using namespace sbn4::core; using sbn4::core::limb;/' \
  -e 's/^}  \/\/ namespace sbn4::core$/}/' -e 's/^void bdiv_q_school(/static void bdiv_q_school_old(/' > $O/bdiv_old.cpp
clang++ $F -fno-slp-vectorize -c $O/bdiv_old.cpp -o $O/bdiv_old.o
clang++ $F $R/pdiv.cpp $O/bdiv_old.o build/native/libsbn4.a -pthread -lm -o $O/pdiv
