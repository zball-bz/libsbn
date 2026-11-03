// SPDX-License-Identifier: LGPL-3.0-or-later
// The factorization competitors of bench/ops/factor.cpp in their own translation unit (driver source with its own
// include roots, config/bench.json): EPR, header-only, hurchalla/factoring a1dfea9 with its pinned util 9163344 and
// modular_arithmetic cb5e74a (bench/ops/fetch_factor_competitors.sh puts them in build/ext); FLINT 3.7.0-dev on GMP
// 6.3.0 (the zen3 builds of the libsbn v3 campaigns).
#ifndef NDEBUG
#define NDEBUG   // EPR's contracts off (its README: "you must ensure that the standard macro NDEBUG is defined")
#endif
#include "factor_comp.hpp"
#include <hurchalla/factoring/factorize.h>
#include <flint/flint.h>
#include <flint/fmpz.h>
#include <flint/fmpz_factor.h>
#include <flint/ulong_extras.h>

factor_u128 epr_factor_product(factor_u128 n, bool arbitrary) {
    unsigned k = 0;
    factor_u128 p = 1;
    if (n >> 64 == 0) {
        const auto a = hurchalla::factorize(uint64_t(n), k, arbitrary);
        for (unsigned i = 0; i < k; ++i) p *= a[i];
    } else {
        const auto a = hurchalla::factorize(n, k, arbitrary);
        for (unsigned i = 0; i < k; ++i) p *= a[i];
    }
    return p;
}

factor_u128 flint_factor_product(factor_u128 n) {
    if (n >> 64 == 0) {
        n_factor_t f;
        n_factor_init(&f);
        n_factor(&f, uint64_t(n), 0);
        factor_u128 p = 1;
        for (int i = 0; i < f.num; ++i)
            for (int e = 0; e < int(f.exp[i]); ++e) p *= f.p[i];
        return p;
    }
    fmpz_t z, q;
    fmpz_init(z), fmpz_init(q);
    fmpz_set_ui(z, uint64_t(n >> 64));
    fmpz_mul_2exp(z, z, 64);
    fmpz_add_ui(z, z, uint64_t(n));
    fmpz_factor_t f;
    fmpz_factor_init(f);
    fmpz_factor(f, z);
    fmpz_factor_expand(q, f);
    ulong hi = 0, lo = 0;
    if (fmpz_sgn(q) > 0 && fmpz_bits(q) <= 128) fmpz_get_uiui(&hi, &lo, q);
    const factor_u128 p = (factor_u128(hi) << 64) | lo;
    fmpz_clear(z), fmpz_clear(q);
    fmpz_factor_clear(f);
    return p;
}

const char *epr_version() { return "hurchalla/factoring a1dfea9, util 9163344, modular_arithmetic cb5e74a"; }
const char *flint_version_string() { return flint_version; }
