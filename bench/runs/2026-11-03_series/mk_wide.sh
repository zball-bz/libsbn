#!/bin/sh
# Builds build/scratch/series/pvec_wide: pvec.cpp on the working tree's cancellation with cancel_max_vectors = $MAXV
# (default 64: 4096 lanes, every prime to the resultant's bound at span 256 for the four constants) and the sieve's
# prime powers to $CAP (default 4096, the library's), compiled from
# copies (series/cancel.hpp patched) linked ahead of the library: the size reduction dense lanes reach with all the
# primes (an upper bound for a sparse large-prime pass). Never kept; delete after. Under both benchmark locks.
set -e
cd /home/dev/bigint/libsbn_v4
MAXV=${MAXV:-64}
O=build/scratch/series W=build/scratch/series/wide
rm -rf $W && mkdir -p $W/src/series
CAP=${CAP:-4096}
sed -e "s/^inline constexpr unsigned cancel_max_vectors = 8; /inline constexpr unsigned cancel_max_vectors = $MAXV; /" -e "s/^inline constexpr uint32_t cancel_power_cap = 4096; /inline constexpr uint32_t cancel_power_cap = $CAP; /" src/series/cancel.hpp > $W/src/series/cancel.hpp
grep -q "cancel_power_cap = $CAP;" $W/src/series/cancel.hpp
grep -q "cancel_max_vectors = $MAXV;" $W/src/series/cancel.hpp
F="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -I$W/src -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
clang++ $F -c src/series/cancel.cpp -o $W/cancel.o
clang++ $F -c src/series/engine.cpp -o $W/engine.o
clang++ $F bench/runs/2026-11-03_series/pvec.cpp $W/cancel.o $W/engine.o build/native/libsbn4.a -pthread -lm -o $O/pvec_wide
