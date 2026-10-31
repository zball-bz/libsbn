// SPDX-License-Identifier: LGPL-3.0-or-later
// Reference arithmetic for gates. It shares no code with the library and is built
// without vectorization for baseline x86-64 (group "reference").
// - mul: exact schoolbook product, for operands up to a few thousand limbs.
// - product_matches: for large products, compares r with a*b modulo fresh random
//   61-bit primes. A wrong r of n limbs passes one prime with probability at most
//   about n/2^54 over the choice of prime: r - a*b is nonzero and below 2^(64n), so it
//   has at most 64n/60 prime factors in [2^60, 2^61), which holds about 2^54.6 primes.
//   k independent primes give at most (n/2^54)^k.
#pragma once
#include <cstddef>
#include <cstdint>

namespace oracle {

// Linear references. add/sub: r = a ± b ± c, returns the carry or borrow (0 or 1).
uint64_t add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, size_t n, uint64_t c);
uint64_t sub_n(uint64_t *r, const uint64_t *a, const uint64_t *b, size_t n, uint64_t c);
// r = r0 + a*b + c (add) with r0 = r, or r = a*b + c when accumulate is false; returns the
// high limb. sub: r = r - a*b - c, returns the borrow limb.
uint64_t mul_1(uint64_t *r, const uint64_t *a, size_t n, uint64_t b, uint64_t c, bool accumulate);
uint64_t submul_1(uint64_t *r, const uint64_t *a, size_t n, uint64_t b, uint64_t c);

// r[0 .. an+bn) = a * b. r must not overlap a or b.
void mul(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b, size_t bn);

// A uniformly chosen prime in [2^60, 2^61) from the generator state (Miller-Rabin
// with the deterministic base set for 64-bit inputs).
uint64_t random_prime61(uint64_t &state);

uint64_t mod_words(const uint64_t *a, size_t n, uint64_t p);

// True if r (rn limbs) equals a*b modulo each of `primes` fresh primes, and r's
// limbs above an+bn are zero.
bool product_matches(const uint64_t *a, size_t an, const uint64_t *b, size_t bn, const uint64_t *r,
                     size_t rn, unsigned primes, uint64_t &state);

// Exact convolution of signed integer sequences: out[k] = sum_i a[i] * b[k-i] for
// k < na + nb - 1, by a number-theoretic transform modulo the prime 29*2^57+1. Exact
// whenever every |out[k]| < 2^60; callers check their own bound (FFT coefficient tests
// have |out[k]| < 2^58). Independent of the library: plain scalar code.
void convolve(const int64_t *a, size_t na, const int64_t *b, size_t nb, int64_t *out);

// g = gcd(a, b) by the binary algorithm (gcd(0, 0) = 0); returns g's limbs. g has room for max(an, bn) limbs. Plain
// scalar, quadratic: about 0.1 s at 1024 limbs.
size_t gcd(uint64_t *g, const uint64_t *a, size_t an, const uint64_t *b, size_t bn);
// The Jacobi symbol (a/n) by the binary algorithm, n odd (nonzero).
int jacobi(const uint64_t *a, size_t an, const uint64_t *n, size_t nn);
}  // namespace oracle
