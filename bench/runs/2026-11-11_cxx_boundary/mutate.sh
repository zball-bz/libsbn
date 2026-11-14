#!/bin/sh
# usage: mutate.sh (under both locks, CPUs 2-5, after tools/build.py check in native, checked and asan): the R3 gates
# against each deliverable undone. A gate links mutated copies of the code ahead of the unchanged archive (their symbols
# then come from the copy, not the archive) or compiles against a mutated header (the ball layer's basic operations and
# the C++ layer's run_planned are inline): no library rebuild.
#   A   scope.hpp's run_planned always the old path (a call on an empty frame, then the quote)    cxx_boundary_gate native, checked
#   L1  integer.cpp's fresh_guard frees nothing (the Integer leak reopened)                         cxx_boundary_gate asan, checked
#   L2  ball.cpp's fresh_guard frees nothing (the Ball leak reopened)                               cxx_boundary_gate asan
#   B1  ball.hpp's mul_prepare plans at p - 1 (a prepared form that disagrees)                      ball_gate native
#   B2  elem.cpp's fn_prepare with an estimate 64 bits high                                          ball_elem_gate native
#   C   ball.cpp's eval keeps the target's precision (the operators' precision lost)                cxx_ball_gate native
# Each line of the output: the mutation, the gate's exit status and its FAIL lines (each mutation must fail).
set -u
R=/home/dev/bigint/libsbn_v4
D=${D:-$R/build/scratch/r3_mutate}
rm -rf $D && mkdir -p $D/inc/cxx $D/inc/ball
cd $R
N="-O2 -g -Wall -Wextra -Werror -Isrc -ffunction-sections -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5"
X="-std=c++20 -fno-exceptions -fno-rtti"
CHK="-DSBN4_CHECKED=1"
ASAN="-DSBN4_CHECKED=1 -fsanitize=address -fno-omit-frame-pointer"
MI="-Ithird_party/mimalloc/include -fexceptions"
gate() {   # $1 gate, $2 name, $3 variant (native, checked, asan), $4 extra gate flags, then objects ahead of the archive
    g=$1; name=$2; var=$3; gf=$4; shift 4
    vf=""; [ $var = checked ] && vf=$CHK; [ $var = asan ] && vf=$ASAN
    clang++ $GATE_INC $N $X $vf $gf -Itests -c tests/gate/$g.cpp -o $D/g_$name.o
    sup=""   # (the ball gates' support: build.py's objects, the allocation watch's wraps)
    case $g in ball_gate|ball_elem_gate)
        sup="$R/build/$var/obj/tests/tests/support/allocation_watch.cpp.o $R/build/$var/obj/tests/tests/support/oracle.cpp.o"
        for w in malloc calloc realloc free aligned_alloc posix_memalign mmap munmap mprotect mlock madvise; do sup="$sup -Wl,--wrap=$w"; done ;;
    esac
    clang++ -fuse-ld=lld $vf $D/g_$name.o "$@" $sup $R/build/$var/libsbn4.a -pthread -lm -o $D/g_$name
    $D/g_$name > $D/out_$name.txt 2>&1
    st=$?
    echo "$name ($g, $var): exit $st; $(grep -c '^FAIL' $D/out_$name.txt) FAIL lines"
    grep '^FAIL' $D/out_$name.txt | head -6 | sed 's/^/    /'
    rm -f $D/g_$name $D/g_$name.o
}
obj() {   # $1 source copy, $2 object, $3 variant flags
    clang++ $GATE_INC $N $X $3 $MI -c $1 -o $2
}
GATE_INC=""
gate cxx_boundary_gate none native -fexceptions
gate cxx_boundary_gate none_asan asan -fexceptions
# A: the no-scope plan undone (integer.cpp compiled against the mutated scope.hpp)
sed 's/    if (current_scope || frameless()) return run(call);/    if (true || frameless()) return run(call);/' src/cxx/scope.hpp > $D/inc/cxx/scope.hpp
cmp -s src/cxx/scope.hpp $D/inc/cxx/scope.hpp && echo "A: mutation not applied"
GATE_INC="-I$D/inc"
obj src/cxx/integer.cpp $D/integer_A.o ""
obj src/cxx/integer.cpp $D/integer_A_chk.o "$CHK"
GATE_INC=""
gate cxx_boundary_gate A native -fexceptions $D/integer_A.o
gate cxx_boundary_gate A_chk checked -fexceptions $D/integer_A_chk.o
rm -f $D/inc/cxx/scope.hpp
# L1, L2: the leaks reopened
sed 's/        if (b_) block_free(b_);/        (void)b_;/' src/cxx/integer.cpp > $D/integer_L.cpp
cmp -s src/cxx/integer.cpp $D/integer_L.cpp && echo "L1: mutation not applied"
obj $D/integer_L.cpp $D/integer_L_asan.o "$ASAN"
obj $D/integer_L.cpp $D/integer_L_chk.o "$CHK"
gate cxx_boundary_gate L1_asan asan -fexceptions $D/integer_L_asan.o
gate cxx_boundary_gate L1_chk checked -fexceptions $D/integer_L_chk.o
sed 's/        if (b_) block_free(b_);/        (void)b_;/' src/cxx/ball.cpp > $D/ball_L.cpp
cmp -s src/cxx/ball.cpp $D/ball_L.cpp && echo "L2: mutation not applied"
obj $D/ball_L.cpp $D/ball_L_asan.o "$ASAN"
gate cxx_boundary_gate L2_asan asan -fexceptions $D/ball_L_asan.o
# B1: mul_prepare at p - 1 (the gate compiled against the mutated header)
gate ball_gate none_bg native ""
sed 's/    const detail::plan q = detail::mul_plan(a, b, p);/    const detail::plan q = detail::mul_plan(a, b, p - 1);/' src/ball/ball.hpp > $D/inc/ball/ball.hpp
cmp -s src/ball/ball.hpp $D/inc/ball/ball.hpp && echo "B1: mutation not applied"
GATE_INC="-I$D/inc"
gate ball_gate B1 native ""
GATE_INC=""
rm -f $D/inc/ball/ball.hpp
# B2: fn_prepare's estimate 64 bits high
sed 's/^fn_prepared fn_prepare(fn f, const bx \&x, int64_t p) noexcept { return fn_plan<true>(f, x, p); }/fn_prepared fn_prepare(fn f, const bx \&x, int64_t p) noexcept { fn_prepared w = fn_plan<true>(f, x, p); w.tb += 64; return w; }/' \
    src/ball/elem.cpp > $D/elem_B2.cpp
cmp -s src/ball/elem.cpp $D/elem_B2.cpp && echo "B2: mutation not applied"
clang++ $N $X -c $D/elem_B2.cpp -o $D/elem_B2.o
gate ball_elem_gate none_be native ""
gate ball_elem_gate B2 native "" $D/elem_B2.o
# C: eval keeps the target's precision
sed 's/^    r.set_precision(p);$/    (void)p;/' src/cxx/ball.cpp > $D/ball_C.cpp
cmp -s src/cxx/ball.cpp $D/ball_C.cpp && echo "C: mutation not applied"
obj $D/ball_C.cpp $D/ball_C.o ""
gate cxx_ball_gate none_ball native ""
gate cxx_ball_gate C native "" $D/ball_C.o
rm -rf $D/inc $D/*.o $D/*.cpp
