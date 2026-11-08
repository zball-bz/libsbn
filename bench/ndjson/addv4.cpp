// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn's side of addbench, in its own translation unit like GMP's (bench/ndjson/addcomp.c): both sides' calls cross
// the same kind of call site (the timer's loop, a call here, the kernel), so the comparison is the kernels' and their
// entries', not a call site's alignment (2026-11-07: one inlined side measured a cycle off in a 5-cycle loop).
#include "addcomp.h"
#include "api/mul.hpp"
#include "core/word.hpp"

extern "C" {
uint64_t av_add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n) { return sbn4::core::add_n(r, a, b, size_t(n)); }
uint64_t av_sub_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n) { return sbn4::core::sub_n(r, a, b, size_t(n)); }
void av_mul(const void *e, uint64_t *r, const uint64_t *a, long an, const uint64_t *b, long bn) {
    (void)sbn4::mul(*static_cast<const sbn4::exec *>(e), r, a, size_t(an), b, size_t(bn));
}
void av_sqr(const void *e, uint64_t *r, const uint64_t *a, long n) {
    (void)sbn4::sqr(*static_cast<const sbn4::exec *>(e), r, a, size_t(n));
}
}
