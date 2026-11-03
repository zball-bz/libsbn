#!/bin/sh
# Build and run compete.cpp (run from the libsbn_v4 root; the caller holds the benchmark locks). The competitors'
# sources are clones in build/ext: hurchalla factoring a1dfea9 with its pinned util 9163344 and modular_arithmetic
# cb5e74a; yafu c7d9028, ytools ee04dbb, ysieve 21b6f96 (all of 2026-11-03); FLINT and GMP are the v3 campaigns'
# zen3 builds. Binaries go to /tmp and are deleted.
set -e
E=build/ext
W=/home/dev/bigint/libsbn_v3/experiments/.work
O=/tmp/compete_obj
mkdir -p $O
Y="-O3 -march=znver5 -DUSE_AVX512F -DIFMA -DNDEBUG -w -DUNUSED_FUNC=__attribute__((unused)) -DUNUSED_VAR=__attribute__((unused)) -I$E/yafu -I$E/yafu/include -I$E/yafu/arith -I$E/yafu/factor -I$E/yafu/factor/gmp-ecm -I$E/ytools -I$E/ysieve -I$W/gmp630_zen3_2026-10-07/install/include"
taskset -c 2-5 clang $Y -include $E/yafu/arith/mp_platform.h -c $E/yafu/factor/gmp-ecm/tinyecm.c -o $O/tinyecm.o
taskset -c 2-5 clang $Y -include $E/yafu/arith/mp_platform.h -c $E/yafu/factor/gmp-ecm/microecm.c -o $O/microecm.o
taskset -c 2-5 clang $Y -include $E/yafu/arith/mp_platform.h -c $E/yafu/factor/gmp-ecm/micropm1.c -o $O/micropm1.o
taskset -c 2-5 clang $Y -c $E/yafu/arith/monty.c -o $O/monty.o
taskset -c 2-5 clang++ -O3 -DNDEBUG -std=c++20 -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mtune=znver5 \
  -Isrc -I$E/hurchalla-factoring/include -I$E/hurchalla-modular_arithmetic/modular_arithmetic/include \
  -I$E/hurchalla-modular_arithmetic/montgomery_arithmetic/include -I$E/hurchalla-util/include \
  -I$W/flint37_gmpzen3_2026-10-07/install/include -I$W/gmp630_zen3_2026-10-07/install/include \
  bench/runs/2026-11-03_factor/compete.cpp $O/tinyecm.o $O/microecm.o $O/micropm1.o $O/monty.o build/native/libsbn4.a \
  $W/flint37_gmpzen3_2026-10-07/install/lib/libflint.a /usr/lib/x86_64-linux-gnu/libmpfr.a \
  $W/gmp630_zen3_2026-10-07/install/lib/libgmp.a -lpthread -lm -o $O/compete
taskset -c 3 $O/compete "$@"
rm -rf $O
