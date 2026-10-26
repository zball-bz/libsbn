#!/bin/sh
# fp-large step 5 (docs/design/spectrum.md): inv's Newton level on X's stored spectrum (fp_method::newton_spec: one
# forward transform fewer a level; docs/proofs/fp-large.md §2.8), the route picking it per level size by measurement;
# ver v4-1026j (inv, fdiv: its reciprocal is inv's route), fpbench's harness v4-fpbench-2. usage: run_step5.sh
# TIMERS_DIR PART (the timers built as for step 1; deleted after the runs). PART:
#   tune   inv's route (tune fp BASE OUT ops=inv sample=200 rounds=9: the S kernel, newton and newton_spec on the
#          1/16-octave grid from 201, newton_spec where its top level runs on the stored spectrum (PQ16, k <= ~98000),
#          newton there and to 513; a second pass for ladders whose first lower level moves), BASE =
#          bench/rules/tuning-2026-10-26g.bin, OUT = ...-26h.bin
#   large  v4 inv fdiv, k 513..2^22, hot, 4 layouts
#   w16    v4 inv fdiv on 16 ranks (the spectrum level is the caller's alone: newton's products on a team), k 768..2^22,
#          2 layouts
set -eu
T=${1:?timers}
R=/home/dev/bigint/libsbn_v4-fp/bench/rules
export V4_VER=v4-1026j V4_CODE=${V4_CODE:?the archive identity} ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
tune)  exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-inv-spectrum --tag fp-large -- $T/tune fp $R/tuning-2026-10-26g.bin $R/tuning-2026-10-26h.bin ops=inv sample=200 rounds=9 ;;
large) export OPS=inv,div KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-inv-spectrum-large --tag fp-large -- $(L 4) time ;;
w16)   export OPS=inv,div KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w16 --name fp-inv-spectrum-w16 --tag fp-large -- $(L 2) time ;;
esac
