#!/bin/sh
# The middle product's narrow windows (plan/tuning.hpp mulmid_route, blob version 11): the S tier's bound for a window
# len < bn by bn, apart from the short bn's bound by len (one table for both kept the short bn's, which loses first, and
# sent fsqrt's km_root windows of 77..130 limbs over 512 to a PQ16 ring: +29 % at 558 -> 583); ver v4-1026p.
# usage: run_mulmid_window.sh TIMERS_DIR PART (the timers built as for step 1; deleted after the runs). PART:
#   tune   the S tier's short-side and narrow-window bounds alone (tune mulmid BASE OUT short sample=200 rounds=9: per
#          quarter octave of the longer side from 128 to 2^17, short sides 1..256 (steps of at most 1.25 from 32) as bn
#          and as the window, each against the base route on the same shape with no S-tier bound; until 2026-10-26 the
#          bound was against the route on the Newton shape of the same key, which at bn 512 takes a ring 1.3x faster
#          than the window's), BASE = bench/rules/tuning-2026-10-26l.bin, OUT = ...-26m.bin
#   large  v4 fsqrt rsqrt inv fdiv, k 400..8192, hot, 4 layouts
#   large2 v4 fsqrt, k 8193..2^22, hot, 4 layouts (the star's curve: fsqrt is the only one of the four this changes)
#   w16    v4 fsqrt on 16 ranks, k 768..2^22, 2 layouts
# The reference pass of v4-1026p for the stars of inv, fdiv and fsqrt (the code merged into main; rsqrt's star v4-1026i is
# the same code there):
#   small  v4 fdiv fsqrt inv, k 1..512, hot and cold, 24 layouts (as step 1's)
#   large3 v4 inv fdiv, k 8193..2^22, hot, 4 layouts
#   w16b   v4 inv fdiv on 16 ranks, k 768..2^22, 2 layouts
set -eu
T=${1:?timers}
R=/home/dev/bigint/libsbn_v4-fp/bench/rules
export V4_VER=v4-1026p V4_CODE=${V4_CODE:?the archive identity} ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
tune)  exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-mulmid-window --tag fp-large -- $T/tune mulmid $R/tuning-2026-10-26l.bin $R/tuning-2026-10-26m.bin short sample=200 rounds=9 ;;
large) export OPS=sqrt,rsqrt,inv,div KMIN=400 KMAX=8192 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-mulmid-window-large --tag fp-large -- $(L 4) time ;;
large2) export OPS=sqrt KMIN=8193 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-mulmid-window-large2 --tag fp-large -- $(L 4) time ;;
w16)   export OPS=sqrt KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w16 --name fp-mulmid-window-w16 --tag fp-large -- $(L 2) time ;;
small) export OPS=div,sqrt,inv
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-mulmid-window-small --tag fp-large -- $(L 24) time ;;
large3) export OPS=inv,div KMIN=8193 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-mulmid-window-large3 --tag fp-large -- $(L 4) time ;;
w16b)  export OPS=inv,div KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w16 --name fp-mulmid-window-w16b --tag fp-large -- $(L 2) time ;;
esac
