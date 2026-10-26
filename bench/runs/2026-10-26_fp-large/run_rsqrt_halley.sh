#!/bin/sh
# rsqrt's third-order (Halley) levels (docs/proofs/fp-large.md §6; owner 2026-10-26 "fix the rsqrt/sqrt performance
# issue"): the route picks per size the S kernel, a Newton or a Halley level, the levels below by the route at their own
# size; fsqrt's S root extended past 512 (km_root); ver v4-1026i (rsqrt, fsqrt), fpbench's harness v4-fpbench-2. usage:
# run_rsqrt_halley.sh TIMERS_DIR PART (the timers built as for step 1; deleted after the runs). PART:
#   tune   rsqrt's route (tune fp BASE OUT ops=rsqrt sample=200 rounds=9: the S kernel, Newton and Halley on the
#          1/16-octave grid from 201 to 2^22 with 512; a second pass for ladders whose first lower level moves),
#          BASE = bench/rules/tuning-2026-10-26e.bin, OUT = ...-26f.bin
#   tune2  fsqrt's route (tune fp BASE OUT ops=sqrt sample=200 rounds=9: the S kernel, Karp-Markstein on the rsqrt route and
#          the S root extended (km_root, 512 < k <= 1019) on the grid from 201 to 1019, 1020), BASE = ...-26f.bin, OUT =
#          ...-26g.bin
#   small  v4 rsqrt fsqrt, k 1..512, hot and cold, 24 layouts
#   large  v4 rsqrt fsqrt, k 513..2^22, hot, 4 layouts
#   w2 w4 w8 w16  v4 rsqrt fsqrt on a team of that width (bh --cpuset), k 768..2^22, 2 layouts
set -eu
T=${1:?timers}
R=/home/dev/bigint/libsbn_v4-fp/bench/rules
export V4_VER=v4-1026i V4_CODE=${V4_CODE:?the archive identity} ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
tune)  exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-rsqrt-halley --tag fp-large -- $T/tune fp $R/tuning-2026-10-26e.bin $R/tuning-2026-10-26f.bin ops=rsqrt sample=200 rounds=9 ;;
tune2) exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-sqrt-root --tag fp-large -- $T/tune fp $R/tuning-2026-10-26f.bin $R/tuning-2026-10-26g.bin ops=sqrt sample=200 rounds=9 ;;
small) export OPS=rsqrt,sqrt
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-rsqrt-halley-small --tag fp-large -- $(L 24) time ;;
large) export OPS=rsqrt,sqrt KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-rsqrt-halley-large --tag fp-large -- $(L 4) time ;;
w2|w4|w8|w16) export OPS=rsqrt,sqrt KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset $2 --name fp-rsqrt-halley-$2 --tag fp-large -- $(L 2) time ;;
esac
