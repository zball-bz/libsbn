// SPDX-License-Identifier: LGPL-3.0-or-later
// BBP digit extraction (contract 04 "常数": a tail check, as libsbn v3's verify/bbp did for pi): the binary digits of
// pi and log 2 at a position, without the digits before it. Test-only; shares nothing with the library.
// - pi = sum_k 16^-k (4/(8k+1) - 2/(8k+4) - 1/(8k+5) - 1/(8k+6)) (Bailey, Borwein and Plouffe, 1997): frac(16^d pi)
//   from the sums sum_{k<=d} (16^(d-k) mod (8k+j)) / (8k+j) plus their tails.
// - log 2 = sum_{k>=1} 1 / (k 2^k): frac(2^p log 2) = sum_{k<=p} (2^(p-k) mod k) / k plus the tail.
// Each in 64-bit fixed point modulo 1: every term floored (under one unit of 2^-64 each), the tails cut where they fall
// under a unit; the result is floor(frac(2^p x) 2^64) within the returned error (units of 2^-64).
#pragma once
#include <cstdint>

namespace bbp {

struct window {
    uint64_t v;     // frac(2^p x) in units of 2^-64, within err
    uint64_t err;
};

inline uint64_t pow_mod(uint64_t a, uint64_t e, uint64_t m) {   // m < 2^32
    uint64_t r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = r * a % m;
        a = a * a % m;
        e >>= 1;
    }
    return r;
}
// sum_k 16^(d-k) / (8k + j) mod 1
inline uint64_t series16(uint64_t d, unsigned j) {
    uint64_t acc = 0;
    for (uint64_t k = 0; k <= d; ++k) {
        const uint64_t m = 8 * k + j;
        acc += uint64_t(((unsigned __int128)pow_mod(16, d - k, m) << 64) / m);
    }
    for (uint64_t k = d + 1; k < d + 16; ++k) acc += uint64_t(((unsigned __int128)1 << (64 - 4 * (k - d))) / (8 * k + j));
    return acc;
}
// pi's bits after the point from bit 4d + 1 on (d < 2^28: the moduli below 2^31)
inline window pi(uint64_t d) {
    const uint64_t v = 4 * series16(d, 1) - 2 * series16(d, 4) - series16(d, 5) - series16(d, 6);
    return {v, 8 * (d + 18)};
}
// log 2's bits after the point from bit p + 1 on (p < 2^31)
inline window log2(uint64_t p) {
    uint64_t acc = 0;
    for (uint64_t k = 2; k <= p; ++k) acc += uint64_t(((unsigned __int128)pow_mod(2, p - k, k) << 64) / k);
    for (uint64_t k = p + 1; k < p + 64; ++k) acc += uint64_t(((unsigned __int128)1 << (64 - (k - p))) / k);
    return {acc, p + 66};
}

// The top `bits` bits of the window when its error cannot change them: true with them in *top
inline bool stable(const window &w, unsigned bits, uint64_t &top) {
    const uint64_t lo = w.v - w.err, hi = w.v + w.err;
    if (lo > w.v || hi < w.v) return false;   // (a wrap past 0 or 1)
    if ((lo >> (64 - bits)) != (hi >> (64 - bits))) return false;
    top = w.v >> (64 - bits);
    return true;
}

}  // namespace bbp
