#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later
// The competitors of bench/ops/factor.cpp, compiled in their own unit with their own include roots
// (bench/ops/factor_comp.cpp): each factors n completely and returns the product of what it returned (the caller
// checks it against n).
using factor_u128 = unsigned __int128;
// EPR (hurchalla/factoring): factorize<uint64_t> to 64 bits, factorize<__uint128_t> above; arbitrary: its
// expect_arbitrary_size_factors argument
factor_u128 epr_factor_product(factor_u128 n, bool arbitrary);
// FLINT: n_factor to 64 bits, fmpz_factor above
factor_u128 flint_factor_product(factor_u128 n);
// the versions linked, for the geometry records
const char *epr_version();
const char *flint_version_string();
