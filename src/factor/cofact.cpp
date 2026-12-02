// SPDX-License-Identifier: LGPL-3.0-or-later
// Fast Montgomery SPRP-2 prime rejection + 8/16-lane AVX-512 IFMA batched 2LP/3LP cofactorization
// built on sbn4::nt::factor_words_with. Shared by SIQS and future GNFS.
// Zero heap allocation, zero TLS (contract 01).
#include "factor/cofact.hpp"
#include "nt/factor.hpp"
#include "nt/factor_tune.hpp"

namespace sbn4::factor {

namespace {

using nt::u128;

// Exact 64-bit Montgomery REDC for ANY odd n < 2^64 (inv = n^-1 mod 2^64).
// Given a, b < n, returns a * b * 2^-64 mod n in [0, n).
[[gnu::always_inline]] inline uint64_t mont_mul64(uint64_t a, uint64_t b, uint64_t n, uint64_t inv) noexcept {
    const u128 t = u128(a) * b;
    const uint64_t lo = uint64_t(t);
    const uint64_t hi = uint64_t(t >> 64);
    const uint64_t m = lo * inv;
    const uint64_t c = uint64_t((u128(m) * n) >> 64);
    return hi >= c ? (hi - c) : (hi - c + n);
}

[[gnu::always_inline]] inline uint64_t mont_add64(uint64_t a, uint64_t b, uint64_t n) noexcept {
    const uint64_t d = n - b;
    return a >= d ? (a - d) : (a + b);
}

// 2-limb CIOS Montgomery multiplication supporting any odd m < 2^126.
struct mont128 {
    uint64_t m0, m1;
    uint64_t inv;  // m0^-1 mod 2^64
    u128 m;

    explicit mont128(u128 mod) noexcept : m0(uint64_t(mod)), m1(uint64_t(mod >> 64)), inv(nt::binvert(m0)), m(mod) {}

    [[gnu::always_inline]] u128 mul(u128 a, u128 b) const noexcept {
        const uint64_t a0 = uint64_t(a), a1 = uint64_t(a >> 64);
        const uint64_t b0 = uint64_t(b), b1 = uint64_t(b >> 64);

        u128 p0 = u128(a0) * b0;
        uint64_t t0 = uint64_t(p0);
        u128 p1 = u128(a1) * b0 + (p0 >> 64);
        uint64_t t1 = uint64_t(p1);
        uint64_t t2 = uint64_t(p1 >> 64);

        uint64_t q = uint64_t(-t0 * inv);
        u128 r0 = u128(q) * m0 + t0;
        u128 r1 = u128(q) * m1 + t1 + (r0 >> 64);
        t0 = uint64_t(r1);
        u128 c = u128(t2) + (r1 >> 64);
        t1 = uint64_t(c);
        t2 = uint64_t(c >> 64);

        p0 = u128(a0) * b1 + t0;
        t0 = uint64_t(p0);
        p1 = u128(a1) * b1 + t1 + (p0 >> 64);
        t1 = uint64_t(p1);
        u128 p2 = u128(t2) + (p1 >> 64);
        t2 = uint64_t(p2);
        uint64_t t3 = uint64_t(p2 >> 64);

        q = uint64_t(-t0 * inv);
        r0 = u128(q) * m0 + t0;
        r1 = u128(q) * m1 + t1 + (r0 >> 64);
        const uint64_t out0 = uint64_t(r1);
        c = u128(t2) + (r1 >> 64);
        const uint64_t out1 = uint64_t(c);
        const uint64_t ovf = t3 + uint64_t(c >> 64);

        u128 res = (u128(out1) << 64) | out0;
        if (ovf || res >= m) res -= m;
        return res;
    }

    [[gnu::always_inline]] u128 add(u128 a, u128 b) const noexcept {
        const u128 d = m - b;
        return a >= d ? (a - d) : (a + b);
    }
};

// Effort-bounded cofactorization plan (Kleinjung / CADO-NFS strategy):
//   - SIQS/GNFS cofactors already had FB primes stripped -> clamp TD to minimum 171 primes (~25 ns AVX-512).
//   - Any LP-smooth cofactor (2LP or 3LP) has its smallest prime factor <= lp1_bound (<= lpb bits), so cap
//     ECM B1 to the optimum for a `2*lpb+2`-bit balanced semiprime and abandon unsmooth composites after
//     16..24 curves (~5-8 us in 8-lane IFMA) instead of completely factoring 80-bit unsmooth semiprimes!
inline nt::factor_plans make_cofact_plans(uint64_t lp1_bound = 0ull, uint8_t max_lps = 2u) noexcept {
    nt::factor_plans P = nt::factor_defaults();
    P.td_primes = 171u;
    P.td_sqrt = false;
    if (lp1_bound >= 256ull) {
        const unsigned lpb = 64u - unsigned(__builtin_clzll(lp1_bound));
        const unsigned cap_bits = (2u * lpb + 2u <= nt::ecm_bits_max) ? (2u * lpb + 2u) : nt::ecm_bits_max;
        const uint16_t b1_cap = P.b1[cap_bits];
        for (unsigned b = cap_bits + 1u; b <= nt::ecm_bits_max; ++b) {
            if (P.b1[b] > b1_cap) P.b1[b] = b1_cap;
        }
        P.ramp_min = 120u;
        P.max_ecm_curves = (max_lps >= 3u) ? 16u : 24u;
    }
    return P;
}

}  // namespace

bool is_sprp2_u64(uint64_t n) noexcept {
    if (n < 4ull) return n >= 2ull;
    if ((n & 1ull) == 0ull) return false;
    const uint64_t inv = nt::binvert(n);
    const uint64_t one_m = uint64_t(-n) % n;
    const uint64_t neg_one_m = n - one_m;

    const uint64_t nm1 = n - 1ull;
    const unsigned s = unsigned(__builtin_ctzll(nm1));
    const uint64_t d = nm1 >> s;

    uint64_t x = one_m;
    const unsigned top = 63u - unsigned(__builtin_clzll(d));
    for (unsigned bit = top + 1u; bit-- > 0u;) {
        x = mont_mul64(x, x, n, inv);
        if ((d >> bit) & 1ull) x = mont_add64(x, x, n);
    }
    if (x == one_m || x == neg_one_m) return true;
    for (unsigned r = 1u; r < s; ++r) {
        x = mont_mul64(x, x, n, inv);
        if (x == neg_one_m) return true;
    }
    return false;
}

bool is_sprp2_u128(u128 n) noexcept {
    if ((n >> 64) == 0u) return is_sprp2_u64(uint64_t(n));
    if ((uint64_t(n) & 1ull) == 0ull) return false;
    const mont128 M(n);
    const u128 one_m = (u128(0) - n) % n;
    const u128 neg_one_m = n - one_m;

    const u128 nm1 = n - 1u;
    const uint64_t lo = uint64_t(nm1);
    const unsigned s = lo ? unsigned(__builtin_ctzll(lo)) : (64u + unsigned(__builtin_ctzll(uint64_t(nm1 >> 64))));
    const u128 d = nm1 >> s;
    const uint64_t dhi = uint64_t(d >> 64);
    const unsigned top = dhi ? (127u - unsigned(__builtin_clzll(dhi))) : (63u - unsigned(__builtin_clzll(uint64_t(d))));

    u128 x = one_m;
    for (unsigned bit = top + 1u; bit-- > 0u;) {
        x = M.mul(x, x);
        if ((d >> bit) & 1u) x = M.add(x, x);
    }
    if (x == one_m || x == neg_one_m) return true;
    for (unsigned r = 1u; r < s; ++r) {
        x = M.mul(x, x);
        if (x == neg_one_m) return true;
    }
    return false;
}

bool split_2lp_u64(uint64_t n, uint64_t /*fb_max*/, uint64_t lp1_bound, uint64_t &p1, uint64_t &p2) noexcept {
    if (n <= 3ull || (n & 1ull) == 0ull) return false;
    nt::word_factor wf[nt::word_factor_max];
    const unsigned cnt = nt::factor_word_with(u128(n), wf, make_cofact_plans(lp1_bound, 2u));

    uint64_t ps[2];
    uint32_t np = 0u;
    for (unsigned i = 0; i < cnt; ++i) {
        if (wf[i].how == nt::proof::composite_unfactored || wf[i].p > u128(lp1_bound)) return false;
        for (uint32_t e = 0; e < wf[i].e; ++e) {
            if (np >= 2u) return false;
            ps[np++] = uint64_t(wf[i].p);
        }
    }
    if (np != 2u) return false;
    p1 = ps[0];
    p2 = ps[1];
    return true;
}

bool cofact_composite(u128 n, uint64_t /*fb_max*/, uint64_t lp1_bound, uint64_t lp2_bound, u128 lp3_bound,
                      uint64_t out_lps[3], uint8_t &out_nlp) noexcept {
    out_nlp = 0;
    const u128 lim = lp3_bound ? lp3_bound : u128(lp2_bound);
    if (n <= u128(lp1_bound) || n > lim || n >= nt::word_limit) return false;
    if ((n >> 64) == 0u ? is_sprp2_u64(uint64_t(n)) : is_sprp2_u128(n)) return false;

    const uint32_t max_np = (lp3_bound != 0u && n > u128(lp2_bound)) ? 3u : 2u;
    nt::word_factor wf[nt::word_factor_max];
    const unsigned cnt = nt::factor_word_with(n, wf, make_cofact_plans(lp1_bound, uint8_t(max_np)));

    uint32_t np = 0u;
    for (unsigned i = 0; i < cnt; ++i) {
        if (wf[i].how == nt::proof::composite_unfactored || wf[i].p > u128(lp1_bound)) return false;
        for (uint32_t e = 0; e < wf[i].e; ++e) {
            if (np >= max_np) return false;
            out_lps[np++] = uint64_t(wf[i].p);
        }
    }
    if (np < 2u) return false;
    out_nlp = uint8_t(np);
    return true;
}

void cofact_batch(const u128 *cofs, uint32_t count, uint64_t fb_max, uint64_t lp1_bound, uint8_t max_lps,
                  cofact_slot_result *out) noexcept {
    if (count == 0u) return;
    const nt::factor_plans P = make_cofact_plans(lp1_bound, max_lps);
    const u128 fb_lim(fb_max);
    const u128 lp1_lim(lp1_bound);
    const uint8_t lp_cap = max_lps <= 3u ? max_lps : 3u;

    nt::word_factor wf[kCofactBatchMax * nt::word_factor_max];
    unsigned counts[kCofactBatchMax];

    for (uint32_t base = 0u; base < count; base += kCofactBatchMax) {
        const uint32_t m = (count - base < kCofactBatchMax) ? (count - base) : kCofactBatchMax;
        nt::factor_words_with(cofs + base, m, wf, counts, P);

        for (uint32_t i = 0u; i < m; ++i) {
            cofact_slot_result &res = out[base + i];
            res = {};
            const unsigned cnt = counts[i];
            if (cnt == 0u) continue;
            const nt::word_factor *f = wf + size_t(i) * nt::word_factor_max;
            bool good = true;
            uint8_t nlp = 0u;
            uint8_t nfb = 0u;
            for (unsigned j = 0u; j < cnt && good; ++j) {
                if (f[j].how == nt::proof::composite_unfactored || f[j].p > lp1_lim) {
                    good = false;
                    break;
                }
                const uint32_t ex = f[j].e;
                if (f[j].p <= fb_lim) {
                    if (uint32_t(nfb) + ex > 4u) {
                        good = false;
                        break;
                    }
                    const uint32_t fp = uint32_t(f[j].p);
                    for (uint32_t e = 0u; e < ex; ++e) res.fb_primes[nfb++] = fp;
                } else {
                    if (uint32_t(nlp) + ex > lp_cap) {
                        good = false;
                        break;
                    }
                    const uint64_t lp = uint64_t(f[j].p);
                    for (uint32_t e = 0u; e < ex; ++e) res.lps[nlp++] = lp;
                }
            }
            if (good) {
                res.nlp = nlp;
                res.nfb = nfb;
                res.ok = 1u;
            }
        }
    }
}

}  // namespace sbn4::factor
