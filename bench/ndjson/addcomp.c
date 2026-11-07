/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* GMP's mpn entries for addbench (bench/ndjson/addbench.cpp; config/bench.json comp_env ADDBENCH_COMP_*). */
#include "addcomp.h"
#include <gmp.h>
uint64_t ac_add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n) {
    return mpn_add_n((mp_ptr)r, (mp_srcptr)a, (mp_srcptr)b, (mp_size_t)n);
}
uint64_t ac_sub_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n) {
    return mpn_sub_n((mp_ptr)r, (mp_srcptr)a, (mp_srcptr)b, (mp_size_t)n);
}
void ac_mul(uint64_t *r, const uint64_t *a, long an, const uint64_t *b, long bn) {
    mpn_mul((mp_ptr)r, (mp_srcptr)a, (mp_size_t)an, (mp_srcptr)b, (mp_size_t)bn);
}
void ac_sqr(uint64_t *r, const uint64_t *a, long n) { mpn_sqr((mp_ptr)r, (mp_srcptr)a, (mp_size_t)n); }
const char *ac_version(void) { return gmp_version; }
