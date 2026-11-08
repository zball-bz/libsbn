#!/bin/sh
# usage: build.sh (under the locks, CPUs 2-5): the pilot probe linked with the current archive (scratch, never kept)
set -eu
D=${D:-/home/dev/bigint/libsbn_v4/build/scratch/ball}
cd /home/dev/bigint/libsbn_v4
mkdir -p $D
F="-O2 -g -Wall -Wextra -Werror -Isrc -Itests -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 -std=c++20 -fno-exceptions -fno-rtti"
W=/home/dev/bigint/libsbn_v3/experiments/.work
clang++ $F -DWITH_ARB -I$W/flint37_gmpzen3_2026-10-07/install/include -I$W/gmp630_zen3_2026-10-07/install/include \
    -c bench/runs/2026-11-06_ball/probe.cpp -o $D/probe.o
clang++ -fuse-ld=lld $D/probe.o build/native/libsbn4.a $W/flint37_gmpzen3_2026-10-07/install/lib/libflint.a \
    /usr/lib/x86_64-linux-gnu/libmpfr.a $W/gmp630_zen3_2026-10-07/install/lib/libgmp.a -pthread -lm -o $D/probe
