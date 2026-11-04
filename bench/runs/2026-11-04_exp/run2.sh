#!/bin/sh
# fp exp / expm1, second round (README.md section 6): the bitwise table at FLINT's size (log(1 + 2^-i), i <= 320, 520
# limbs), the windowed reduction, the product-form factors, short products, the four-chain division, the measured (R, m)
# rule, fixed kernels to 10 limbs. ver v4-1104j (library 03be5445d7dd830b). The competitors are unchanged (run.sh's
# comp-exp, comp-expm1 rows stand). usage: run2.sh TIMERS_DIR (fpbench built as in run.sh; deleted after the run)
set -eu
T=${1:?timers}
export V4_VER=${V4_VER:-v4-1104n} V4_CODE=${V4_CODE:-4450877481149e59} OPS=exp,expm1 ROWS=v4
L() { n=$1; s=""; for i in $(seq 1 $n); do s="$s $T/fpbench.L$i"; done; echo $s; }
exec /home/dev/bigint/bh/bin/bh run --no-cool --name fp-exp2-small --tag fp-exp -- $(L 24) time
