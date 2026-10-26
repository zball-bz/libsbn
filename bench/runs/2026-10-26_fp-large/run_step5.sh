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
# 5b: div's and sqrt's Karp-Markstein level with y's stored spectrum (fp_method::km_spec; §4.1, §5.1); ver v4-1026k
# (fdiv, fsqrt):
#   tune2  div's and sqrt's routes (tune fp BASE OUT ops=div,sqrt sample=200 rounds=9: the S kernel, km, km_root and km_spec
#          on the 1/16-octave grid from 201 with 512, 1019, 1020; km_spec where it runs on the stored spectrum, km there
#          and to 1020), BASE = ...-26h.bin, OUT = ...-26i.bin
#   large2 v4 fdiv fsqrt, k 400..2^22, hot, 4 layouts (fdiv: the S kernel / km switch moved to 478)
#   w16b   v4 fdiv fsqrt on 16 ranks, k 768..2^22, 2 layouts
# 5c: the spectrum products fold onto a ring shorter than the product (plan/spectrum.hpp: linear by a short product,
# middle by mulmid's fold), the query weighing a fold's short products against a larger transform; ver v4-1026l (inv,
# fdiv, fsqrt):
#   tune3  inv's, div's and sqrt's routes (tune fp BASE OUT ops=inv,div,sqrt sample=200 rounds=9), BASE = ...-26i.bin,
#          OUT = ...-26j.bin
#   large3 v4 inv fdiv fsqrt, k 513..2^22, hot, 4 layouts
# 5d: the generic query without folds (a fold only on the route's measured shape), the spectra on a team (the team's
# route's PQ16 shape and ranks: forward and applications split there); ver v4-1026m (inv, fdiv, fsqrt):
#   tune4  inv's, div's and sqrt's routes (tune fp BASE OUT ops=inv,div,sqrt sample=200 rounds=9), BASE = ...-26j.bin,
#          OUT = ...-26k.bin
#   large4 v4 inv fdiv fsqrt, k 513..2^22, hot, 4 layouts
#   w16d   v4 inv fdiv fsqrt on 16 ranks, k 768..2^22, 2 layouts
# 5e: NTT48 stored spectra (the Flat middle product's short side; inv's two products and Karp-Markstein's as middle
# products of one plan); ver v4-1026n (inv, fdiv, fsqrt):
#   tune5  inv's, div's and sqrt's routes (tune fp BASE OUT ops=inv,div,sqrt sample=200 rounds=9), BASE = ...-26k.bin,
#          OUT = ...-26l.bin
#   large5 v4 inv fdiv fsqrt, k 513..2^22, hot, 4 layouts
#   w16e   v4 inv fdiv fsqrt on 16 ranks, k 768..2^22, 2 layouts
# 5f: the NTT48 stored spectrum on teams only where the team's route is the Flat middle product (not Bailey's layout);
# ver v4-1026o (inv, fdiv, fsqrt), tuning 26l unchanged (W1's routes): large6, w16f as large5, w16e
set -eu
T=${1:?timers}
R=/home/dev/bigint/libsbn_v4-fp/bench/rules
case ${2:?part} in
tune2|large2|w16b) V=v4-1026k ;;
tune3|large3) V=v4-1026l ;;
tune4|large4|w16d) V=v4-1026m ;;
tune5|large5|w16e) V=v4-1026n ;;
large6|w16f) V=v4-1026o ;;
*) V=v4-1026j ;;
esac
export V4_VER=$V V4_CODE=${V4_CODE:?the archive identity} ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
case ${2:?part} in
tune)  exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-inv-spectrum --tag fp-large -- $T/tune fp $R/tuning-2026-10-26g.bin $R/tuning-2026-10-26h.bin ops=inv sample=200 rounds=9 ;;
large) export OPS=inv,div KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-inv-spectrum-large --tag fp-large -- $(L 4) time ;;
w16)   export OPS=inv,div KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w16 --name fp-inv-spectrum-w16 --tag fp-large -- $(L 2) time ;;
tune2) exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-km-spectrum --tag fp-large -- $T/tune fp $R/tuning-2026-10-26h.bin $R/tuning-2026-10-26i.bin ops=div,sqrt sample=200 rounds=9 ;;
large2) export OPS=div,sqrt KMIN=400 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-km-spectrum-large --tag fp-large -- $(L 4) time ;;
w16b)  export OPS=div,sqrt KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w16 --name fp-km-spectrum-w16 --tag fp-large -- $(L 2) time ;;
tune3) exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-spectrum-folds --tag fp-large -- $T/tune fp $R/tuning-2026-10-26i.bin $R/tuning-2026-10-26j.bin ops=inv,div,sqrt sample=200 rounds=9 ;;
large3) export OPS=inv,div,sqrt KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-spectrum-folds-large --tag fp-large -- $(L 4) time ;;
tune4) exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-spectrum-teams --tag fp-large -- $T/tune fp $R/tuning-2026-10-26j.bin $R/tuning-2026-10-26k.bin ops=inv,div,sqrt sample=200 rounds=9 ;;
large4) export OPS=inv,div,sqrt KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-spectrum-teams-large --tag fp-large -- $(L 4) time ;;
w16d)  export OPS=inv,div,sqrt KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w16 --name fp-spectrum-teams-w16 --tag fp-large -- $(L 2) time ;;
tune5) exec /home/dev/bigint/bh/bin/bh run --no-cool --name tune-fp-spectrum-ntt48 --tag fp-large -- $T/tune fp $R/tuning-2026-10-26k.bin $R/tuning-2026-10-26l.bin ops=inv,div,sqrt sample=200 rounds=9 ;;
large5) export OPS=inv,div,sqrt KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-spectrum-ntt48-large --tag fp-large -- $(L 4) time ;;
w16e)  export OPS=inv,div,sqrt KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w16 --name fp-spectrum-ntt48-w16 --tag fp-large -- $(L 2) time ;;
large6) export OPS=inv,div,sqrt KMIN=513 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-spectrum-flat-large --tag fp-large -- $(L 4) time ;;
w16f)  export OPS=inv,div,sqrt KMIN=768 KMAX=4194304 MODES=hot
       exec /home/dev/bigint/bh/bin/bh run --no-cool --cpuset w16 --name fp-spectrum-flat-w16 --tag fp-large -- $(L 2) time ;;
esac
