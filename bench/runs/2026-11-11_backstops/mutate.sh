#!/bin/sh
# usage: mutate.sh (under both locks, CPUs 2-5, after tools/build.py check in native and asan): backstop_gate against
# each backstop removed. The gate links mutated copies of the backstop's own code ahead of the unchanged archive (their
# symbols then come from the copy, not the archive), or compiles against a mutated header (exec_fork and cxx::run are
# inline, so F's checks in the gate's cases are the gate's own code): no library rebuild.
#   A  region.cpp without the mprotect of its guard           native
#   B  team.cpp's protect_guards protecting nothing          native
#   F  frame.hpp's SBN4_FRAME_RETIRED a no-op                 native
#   D1 mimalloc without MI_TRACK_ASAN                         asan
#   D2 integer.cpp without the scratch redzone                asan
# Each line of the output: the mutation, the gate's exit status and its FAIL lines (each mutation must fail).
set -u
R=/home/dev/bigint/libsbn_v4
D=${D:-$R/build/scratch/r2_mutate}
rm -rf $D && mkdir -p $D/inc/common
cd $R
N="-O2 -g -Wall -Wextra -Werror -Isrc -ffunction-sections -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
X="-std=c++20 -fno-exceptions -fno-rtti"
ASAN="-DSBN4_CHECKED=1 -fsanitize=address -fno-omit-frame-pointer"
gate() {   # $1 name, $2 variant flags, then objects to link ahead of the archive
    name=$1; vf=$2; shift 2
    arch=$R/build/native/libsbn4.a; [ -n "$vf" ] && arch=$R/build/asan/libsbn4.a
    clang++ $GATE_INC $N $X $vf -Itests -c tests/gate/backstop_gate.cpp -o $D/gate_$name.o
    clang++ -fuse-ld=lld $vf $D/gate_$name.o "$@" $arch -pthread -lm -o $D/gate_$name
    $D/gate_$name > $D/out_$name.txt 2>&1
    st=$?
    echo "$name: exit $st; $(grep -c '^FAIL' $D/out_$name.txt) FAIL lines"
    grep '^FAIL' $D/out_$name.txt | sed 's/^/    /'
    rm -f $D/gate_$name $D/gate_$name.o
}
GATE_INC=""
gate none ""
# A
sed 's/if (mprotect(base + total, stack_guard, PROT_NONE) != 0) {/if (false) {/' src/region/region.cpp > $D/region_A.cpp
cmp -s src/region/region.cpp $D/region_A.cpp && echo "A: mutation not applied"
clang++ $N $X -c $D/region_A.cpp -o $D/region_A.o
gate A "" $D/region_A.o
# B
sed 's/if (mprotect(guard_of(t, r), guard_bytes, PROT_NONE) != 0) {/if (false) {/' src/team/team.cpp > $D/team_B.cpp
cmp -s src/team/team.cpp $D/team_B.cpp && echo "B: mutation not applied"
clang++ $N $X -c $D/team_B.cpp -o $D/team_B.o
gate B "" $D/team_B.o
# F
sed 's/^#define SBN4_FRAME_RETIRED(f) .*/#define SBN4_FRAME_RETIRED(f) ((void)(f))/' src/common/frame.hpp > $D/inc/common/frame.hpp
cmp -s src/common/frame.hpp $D/inc/common/frame.hpp && echo "F: mutation not applied"
GATE_INC="-I$D/inc"
gate F ""
GATE_INC=""
# D (asan)
gate none_asan "$ASAN"
clang $N $ASAN -Ithird_party/mimalloc/include -DMI_STATIC_LIB -DNDEBUG -ftls-model=initial-exec -Wno-error \
    -c third_party/mimalloc/src/static.c -o $D/mimalloc_D1.o
gate D1 "$ASAN" $D/mimalloc_D1.o
sed 's/^#define SBN4_SCRATCH_REDZONE 64$/#define SBN4_SCRATCH_REDZONE 0/' src/cxx/integer.cpp > $D/integer_D2.cpp
cmp -s src/cxx/integer.cpp $D/integer_D2.cpp && echo "D2: mutation not applied"
clang++ $N $X $ASAN -Ithird_party/mimalloc/include -fexceptions -c $D/integer_D2.cpp -o $D/integer_D2.o
gate D2 "$ASAN" $D/integer_D2.o
rm -rf $D/inc $D/*.o $D/*.cpp
