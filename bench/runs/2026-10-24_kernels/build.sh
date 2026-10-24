#!/bin/sh
# Probe build: np4..np10 and ntt48.cpp with the team phase stamps, linked before the library archive.
# Run under both benchmark locks on CPUs 2-5: flock L52 flock LM taskset -c 2-5 sh build.sh OUTDIR
set -e
T=/home/dev/bigint/libsbn_v4-port
SRC=${SRC:-$T}
O=$1
mkdir -p $O
F="-O2 -g -Wall -Wextra -Werror -I$SRC/src -ffunction-sections -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti -Wno-unused-function -Wno-unused-parameter -Wno-unused-variable -Wno-vla-cxx-extension -Wno-deprecated-anon-enum-enum-conversion -Wno-constant-logical-operand -DSBN4_NTT48_TEAM_TRACE $EXTRA"
for k in 4 5 6 7 8 9 10; do clang++ $F -c $SRC/src/plan/ntt48/np$k.cpp -o $O/np$k.o & done
clang++ $F -c $SRC/src/plan/ntt48.cpp -o $O/ntt48.o &
clang++ $F -c $T/bench/runs/2026-10-24_w8band/probe/ntt48mt.cpp -o $O/ntt48mt.o &
wait
clang++ -fuse-ld=lld -o $O/ntt48mt $O/ntt48mt.o $O/ntt48.o $O/np4.o $O/np5.o $O/np6.o $O/np7.o $O/np8.o $O/np9.o $O/np10.o $T/build/native/libsbn4.a -lpthread
echo built $O/ntt48mt
