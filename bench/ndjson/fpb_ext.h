// SPDX-License-Identifier: LGPL-3.0-or-later
// fpbench's external rows (bench/ndjson/fpbench.cpp): an adapter linked into the timer defines these two functions and
// its rows run in fpbench's own hot and cold loops on the same pools as libsbn's, e.g. y-cruncher's private entries when
// fpbench runs inside y-cruncher's process (bench/runs/2026-10-26_yc_fp). Without an adapter the weak references stay
// null and fpbench is unchanged.
#pragma once
#include "core/fp/kernel.hpp"
#include <cstddef>
#include <cstdint>

// A row: its series (the NDJSON "s"), bh labels, fpbench's Op (0 inv, 1 div, 2 sqrt, 3 rsqrt, 4 add, 5 sub, 6 mul,
// 7 sqr), the kernel with fpbench's signature (f: inv sqrt rsqrt sqr; f2: div add sub mul) and its largest k.
struct fpb_ext_row {
    const char *series, *lib, *ver, *code;
    int op;
    sbn4::fp::fxr (*f)(sbn4::fp::limb *, const sbn4::fp::fx *, int64_t);
    sbn4::fp::fxr (*f2)(sbn4::fp::limb *, const sbn4::fp::fx *, const sbn4::fp::fx *, int64_t);
    int64_t kmax;
};

extern "C" {
// The rows; count: their number.
const fpb_ext_row *fpb_ext_rows(int *count);
// Before the rows of (op, k) are timed, outside the timer, on the point's pool (slots operands a, b and the results'
// leps): false skips the external rows of this point, the reason in why.
bool fpb_ext_prepare(int op, int64_t k, const sbn4::fp::fx *a, const sbn4::fp::fx *b, const int64_t *leps, int slots,
                     char *why, size_t why_bytes);
}
