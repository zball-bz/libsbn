#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
# EPR for bench/ops/factor_comp.cpp at the pinned commits, into build/ext (not in the repository): hurchalla/factoring
# a1dfea9 with the util and modular_arithmetic commits its CMake FetchContent pins (their heads do not build with it).
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/ext
fetch() {   # dir url commit
    [ -d "build/ext/$1" ] || git clone -q "$2" "build/ext/$1"
    git -C "build/ext/$1" fetch -q --depth 1 origin "$3" 2>/dev/null || true
    git -C "build/ext/$1" checkout -q "$3"
}
fetch hurchalla-factoring https://github.com/hurchalla/factoring a1dfea9e38daab9e25ba7c0f1b38af1959fbdd6a
fetch hurchalla-util https://github.com/hurchalla/util 9163344ee69f21a21cb8928dd30fc2ff15e94f0c
fetch hurchalla-modular_arithmetic https://github.com/hurchalla/modular_arithmetic cb5e74a154dc665ffd50ab04348677e596dd362a
