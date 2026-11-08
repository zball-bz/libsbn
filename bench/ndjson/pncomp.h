/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* FLINT's p(n) for pnbench (the only file that sees FLINT's headers is pncomp.c). */
#ifndef SBN4_PNCOMP_H
#define SBN4_PNCOMP_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* p(n) by partitions_fmpz_fmpz on `threads` threads (flint_set_num_threads); returns its bits (the value is discarded) */
uint64_t pc_partitions(uint64_t n_lo, uint64_t n_hi, int threads);
const char *pc_version(void);
#ifdef __cplusplus
}
#endif
#endif
