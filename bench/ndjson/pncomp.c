/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* FLINT's p(n) for pnbench (bench/ndjson/pnbench.cpp; config/bench.json comp_env PNBENCH_COMP_*). */
#include "pncomp.h"
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/partitions.h>

uint64_t pc_partitions(uint64_t n_lo, uint64_t n_hi, int threads) {
    fmpz_t n, p;
    fmpz_init(n);
    fmpz_init(p);
    fmpz_set_ui(n, n_hi);
    fmpz_mul_2exp(n, n, 64);
    fmpz_add_ui(n, n, n_lo);
    flint_set_num_threads(threads);
    partitions_fmpz_fmpz(p, n, 0);
    const uint64_t bits = fmpz_bits(p);
    fmpz_clear(n);
    fmpz_clear(p);
    return bits;
}
const char *pc_version(void) { return FLINT_VERSION; }
