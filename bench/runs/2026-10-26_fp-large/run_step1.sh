#!/bin/sh
# fp-large step 1 (docs/design/fp-large.md): the fp methods of libsbn v4 at fp-large step 1 (ver v4-1026c: fmul / fsqr at
# any size by api/fp.hpp; the other six the S kernels as merged) and the competitors, on fpbench's harness v4-fpbench-2
# (4096 fresh-bits sets; README.md). usage: run_step1.sh TIMERS_DIR PART (fpbench built with the competitor rows:
# FPBENCH_COMP_INCLUDE=<flint>/include:<gmp>/include FPBENCH_COMP_LINK=<flint>/lib/libflint.a:<libmpfr.a>:<gmp>/lib/libgmp.a
# tools/build.py ndjson --out TIMERS_DIR; the timers are deleted after the runs). PART:
#   small  v4, the eight methods, k 1..512, hot and cold, 24 layouts
#   large  v4 fmul fsqr fadd fsub, k 513..2^22, hot, 4 layouts
#   w2 w4 w8 w16  v4 fmul fsqr on a team of that width (bh --cpuset), k 768..2^22, 2 layouts
#   comp   the competitors (MPFR, arf, arb, nfloat, mp_real, mpf), the eight methods, k 1..2^16, hot, 1 process
#   comp2  the competitors, mul sqr add sub, k 2^16 + 1 .. 2^20, hot, 1 process (with comp: under 30 s per library and
#          method)
set -eu
T=${1:?timers}
export V4_VER=v4-1026c V4_CODE=a4de5d08ac8f2fa5 ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
small) export OPS=add,sub,mul,sqr,div,sqrt,inv,rsqrt
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-1-small --tag fp-large -- $(L 24) time ;;
large) export OPS=mul,sqr,add,sub KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-1-large --tag fp-large -- $(L 4) time ;;
w2|w4|w8|w16) export OPS=mul,sqr KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset $2 --name fp-large-1-$2 --tag fp-large -- $(L 2) time ;;
comp)  export OPS=add,sub,mul,sqr,div,sqrt,inv,rsqrt ROWS=mpfr,arf,arb,nfloat,mp_real,mpf KMAX=65536 CKMAX=65536 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-1-comp --tag fp-large -- $(L 1) time ;;
comp2) export OPS=mul,sqr,add,sub ROWS=mpfr,arf,arb,nfloat,mp_real,mpf KMIN=65537 KMAX=1048576 CKMAX=1048576 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-1-comp2 --tag fp-large -- $(L 1) time ;;
esac
