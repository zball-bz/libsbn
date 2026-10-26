#!/bin/sh
# fp-large step 4 (docs/design/fp-large.md): fdiv and fsqrt at any size (api/fp.hpp: the S kernel to the route's
# crossover, one Karp-Markstein level on the inv / rsqrt route above); ver v4-1026f, fpbench's harness v4-fpbench-2.
# usage: run_step4.sh TIMERS_DIR PART (the timers built as for step 1; deleted after the runs). PART:
#   tune   the div and sqrt routes (tune fp BASE OUT ops=div,sqrt: the S kernel against Karp-Markstein at k 201..512,
#          512, 513, on BASE's inv and rsqrt routes), BASE = bench/rules/tuning-2026-10-26c.bin, OUT = ...-26d.bin
#   tune2  all four routes again with samples of 200 us and 9 rounds (the default 20 us x 5 flipped fdiv at 479..499
#          on a 1.6 % difference): inv,rsqrt from ...-26d.bin into T1, then div,sqrt from T1 into ...-26e.bin
#   fdiv-small, fdiv-large, fdiv-w2 .. fdiv-w16   fdiv alone as ver v4-1026g (the table of ...-26e.bin)
#   roots-small, roots-large, roots-w2 .. roots-w16   rsqrt and fsqrt as ver v4-1026h (the middle product's route takes a
#          larger ring for the rsqrt residual's (3n, 2n) shapes where the key's does not hold them)
#   small  v4 fdiv fsqrt, k 1..512, hot and cold, 24 layouts
#   large  v4 fdiv fsqrt, k 513..2^22, hot, 4 layouts
#   w2 w4 w8 w16  v4 fdiv fsqrt on a team of that width (bh --cpuset), k 768..2^22, 2 layouts
#   comp2  the competitors' fdiv fsqrt, k 2^16 + 1 .. 2^18, hot, 1 process (with step 1's comp to 2^16: under 30 s per
#          library and method)
set -eu
T=${1:?timers}
R=/home/dev/bigint/libsbn_v4-fp/bench/rules
export V4_VER=${V4_VER:-v4-1026f} V4_CODE=${V4_CODE:?the archive identity} ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
tune)  exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-km-1026f --tag fp-large -- $T/tune fp $R/tuning-2026-10-26c.bin $R/tuning-2026-10-26d.bin ops=div,sqrt ;;
tune2) T1=${TMPDIR:-/tmp}/tune2-t1.bin
       /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-ladders-long --tag fp-large -- $T/tune fp $R/tuning-2026-10-26d.bin $T1 ops=inv,rsqrt sample=200 rounds=9
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-km-long --tag fp-large -- $T/tune fp $T1 $R/tuning-2026-10-26e.bin ops=div,sqrt sample=200 rounds=9 ;;
fdiv-small) export V4_VER=v4-1026g OPS=div
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-4g-small --tag fp-large -- $(L 24) time ;;
fdiv-large) export V4_VER=v4-1026g OPS=div KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-4g-large --tag fp-large -- $(L 4) time ;;
fdiv-w2|fdiv-w4|fdiv-w8|fdiv-w16) export V4_VER=v4-1026g OPS=div KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset ${2#fdiv-} --name fp-large-4g-${2#fdiv-} --tag fp-large -- $(L 2) time ;;
roots-small) export V4_VER=v4-1026h OPS=rsqrt,sqrt
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-4h-small --tag fp-large -- $(L 24) time ;;
roots-large) export V4_VER=v4-1026h OPS=rsqrt,sqrt KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-4h-large --tag fp-large -- $(L 4) time ;;
roots-w2|roots-w4|roots-w8|roots-w16) export V4_VER=v4-1026h OPS=rsqrt,sqrt KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset ${2#roots-} --name fp-large-4h-${2#roots-} --tag fp-large -- $(L 2) time ;;
small) export OPS=div,sqrt
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-4-small --tag fp-large -- $(L 24) time ;;
large) export OPS=div,sqrt KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-4-large --tag fp-large -- $(L 4) time ;;
w2|w4|w8|w16) export OPS=div,sqrt KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset $2 --name fp-large-4-$2 --tag fp-large -- $(L 2) time ;;
comp2) export OPS=div,sqrt ROWS=mpfr,arf,arb,nfloat,mp_real,mpf KMIN=65537 KMAX=262144 CKMAX=262144 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-large-4-comp2 --tag fp-large -- $(L 1) time ;;
esac
