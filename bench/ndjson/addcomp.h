/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* GMP's mpn entries for addbench (the only file that sees gmp.h is addcomp.c). */
#ifndef SBN4_ADDCOMP_H
#define SBN4_ADDCOMP_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
uint64_t ac_add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n);
uint64_t ac_sub_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n);
void ac_mul(uint64_t *r, const uint64_t *a, long an, const uint64_t *b, long bn);
void ac_sqr(uint64_t *r, const uint64_t *a, long n);
const char *ac_version(void);
/* libsbn's side, bench/ndjson/addv4.cpp (the same kind of call site as GMP's) */
uint64_t av_add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n);
uint64_t av_sub_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n);
void av_mul(const void *e, uint64_t *r, const uint64_t *a, long an, const uint64_t *b, long bn);
void av_sqr(const void *e, uint64_t *r, const uint64_t *a, long n);
#ifdef __cplusplus
}
#endif
#endif
