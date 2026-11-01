#!/bin/sh
# The NTT48 phase profiler (README batch 14) into build/scratch/gcdprofY; under both locks on CPUs 2-5; delete after.
set -e
cd /home/dev/bigint/libsbn_v4
T=bench/runs/2026-10-31_gcd/tools S=build/scratch
mkdir -p $S/inc/plan/ntt48 $S/obj
python3 -B $T/w1stamps.py src/plan/ntt48/instance.hpp $S/inc/plan/ntt48/instance.hpp
F="-O2 -g -Wall -Wextra -I$S/inc -Isrc -ffunction-sections -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti -Wno-unused-function -Wno-unused-parameter -Wno-unused-variable -Wno-vla-cxx-extension -Wno-deprecated-anon-enum-enum-conversion -Wno-constant-logical-operand"
export F S
printf '%s\n' 4 5 6 7 8 9 10 | xargs -P 4 -I{} sh -c 'clang++ $F -DSBN4_NTT48_TEAM_TRACE -c src/plan/ntt48/np{}.cpp -o $S/obj/np{}.o'
python3 -B $T/instrument.py src/plan/gcd.cpp $S/gcd_prof.cpp
python3 -B $T/inst2.py $S/gcd_prof.cpp
python3 -B $T/inst3.py $S/gcd_prof.cpp
G="-O2 -g -std=c++20 -fno-exceptions -fno-rtti -Isrc -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
clang++ $G -c $S/gcd_prof.cpp -o $S/obj/gcd_prof.o
clang++ $G -c $T/gcdprofX.cpp -o $S/obj/gcdprofX.o
clang++ $S/obj/gcdprofX.o $S/obj/gcd_prof.o $S/obj/np4.o $S/obj/np5.o $S/obj/np6.o $S/obj/np7.o $S/obj/np8.o $S/obj/np9.o $S/obj/np10.o build/native/libsbn4.a -pthread -lm -o $S/gcdprofY
