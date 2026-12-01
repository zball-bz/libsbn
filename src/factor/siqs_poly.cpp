// SPDX-License-Identifier: LGPL-3.0-or-later
// SIQS parameter selection, Knuth-Schroeppel multiplier, Factor Base generation,
// stack-only multi-limb helpers, and A/B Gray-code self-initializing polynomial setup.
// Zero heap allocation, zero TLS (contract 01).
#include "factor/siqs_internal.hpp"
#include "common/algo.hpp"
#include "common/check.hpp"
#include "factor/avx512/siqs_avx512.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/sqrt.hpp"
#include <cmath>
#include <cstring>

namespace sbn4::factor::siqs_detail {

namespace {

inline uint64_t splitmix64(uint64_t &state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

[[gnu::always_inline]] inline uint32_t barrett_red64(uint64_t x, uint32_t p, uint64_t m) noexcept {
    const uint64_t q = uint64_t((nt::u128(x) * m) >> 64);
    uint64_t r = x - q * p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return uint32_t(r);
}

inline size_t strip_limbs(const core::limb *a, size_t n) noexcept {
    while (n > 0 && a[n - 1] == 0) --n;
    return n;
}

inline uint32_t limb_bits(const core::limb *a, size_t n) noexcept {
    n = strip_limbs(a, n);
    if (n == 0) return 0;
    return uint32_t((n - 1u) * 64u + (64u - unsigned(__builtin_clzll(a[n - 1]))));
}

}  // namespace

int ucmp(const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept {
    na = strip_limbs(a, na);
    nb = strip_limbs(b, nb);
    if (na != nb) return na < nb ? -1 : 1;
    for (size_t i = na; i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

size_t uadd(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept {
    if (na < nb) {
        algo::swap(a, b);
        algo::swap(na, nb);
    }
    nt::u128 carry = 0;
    size_t i = 0;
    for (; i < nb; ++i) {
        nt::u128 s = nt::u128(a[i]) + b[i] + carry;
        r[i] = uint64_t(s);
        carry = s >> 64;
    }
    for (; i < na; ++i) {
        nt::u128 s = nt::u128(a[i]) + carry;
        r[i] = uint64_t(s);
        carry = s >> 64;
    }
    if (carry) r[i++] = uint64_t(carry);
    return strip_limbs(r, i);
}

size_t usub(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept {
    uint64_t borrow = 0;
    size_t i = 0;
    for (; i < nb; ++i) {
        const uint64_t ai = a[i];
        const uint64_t bi = b[i];
        const uint64_t d1 = ai - bi;
        const uint64_t b1 = ai < bi ? 1u : 0u;
        const uint64_t d2 = d1 - borrow;
        const uint64_t b2 = d1 < borrow ? 1u : 0u;
        r[i] = d2;
        borrow = b1 | b2;
    }
    for (; i < na; ++i) {
        const uint64_t ai = a[i];
        const uint64_t d = ai - borrow;
        borrow = ai < borrow ? 1u : 0u;
        r[i] = d;
    }
    return strip_limbs(r, na);
}

size_t umul(core::limb *r, const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept {
    na = strip_limbs(a, na);
    nb = strip_limbs(b, nb);
    if (na == 0 || nb == 0) return 0;
    std::memset(r, 0, (na + nb) * sizeof(core::limb));
    for (size_t i = 0; i < na; ++i) {
        nt::u128 carry = 0;
        const nt::u128 ai = a[i];
        for (size_t j = 0; j < nb; ++j) {
            nt::u128 s = ai * b[j] + r[i + j] + carry;
            r[i + j] = uint64_t(s);
            carry = s >> 64;
        }
        r[i + nb] = uint64_t(carry);
    }
    return strip_limbs(r, na + nb);
}

size_t umul_u64(core::limb *r, const core::limb *a, size_t na, uint64_t b) noexcept {
    na = strip_limbs(a, na);
    if (na == 0 || b == 0) return 0;
    nt::u128 carry = 0;
    for (size_t i = 0; i < na; ++i) {
        nt::u128 s = nt::u128(a[i]) * b + carry;
        r[i] = uint64_t(s);
        carry = s >> 64;
    }
    if (carry) {
        r[na] = uint64_t(carry);
        return na + 1u;
    }
    return na;
}

uint64_t udivmod_u64(core::limb *q, size_t &qn, const core::limb *a, size_t na, uint64_t d) noexcept {
    na = strip_limbs(a, na);
    nt::u128 rem = 0;
    for (size_t i = na; i-- > 0;) {
        rem = (rem << 64) | a[i];
        const uint64_t qi = uint64_t(rem / d);
        rem %= d;
        if (q) q[i] = qi;
    }
    if (q) qn = strip_limbs(q, na);
    return uint64_t(rem);
}

uint64_t umod_u64(const core::limb *a, size_t na, uint64_t d) noexcept {
    size_t dummy = 0;
    return udivmod_u64(nullptr, dummy, a, na, d);
}

uint64_t umod_barrett32(const core::limb *a, size_t na, uint32_t p, uint64_t m) noexcept {
    uint64_t r = 0;
    for (size_t i = na; i-- > 0;) {
        const uint64_t w = a[i];
        r = barrett_red64((r << 32) | (w >> 32), p, m);
        r = barrett_red64((r << 32) | (w & 0xffffffffull), p, m);
    }
    return r;
}

// Exact unsigned division q = a / b for odd b (Hensel 2-adic division, zero branches/divisions).
size_t udivexact(core::limb *q, const core::limb *a, size_t na, const core::limb *b, size_t nb) noexcept {
    na = strip_limbs(a, na);
    nb = strip_limbs(b, nb);
    if (na == 0) return 0;
    if (nb == 1) {
        size_t qn = 0;
        udivmod_u64(q, qn, a, na, b[0]);
        return qn;
    }
    SBN4_INVARIANT((b[0] & 1u) != 0 && na >= nb && na <= 2u * kMaxLimbs, "siqs: udivexact odd divisor");
    core::limb rem[2u * kMaxLimbs];
    std::memcpy(rem, a, na * sizeof(core::limb));

    const uint64_t inv = nt::binvert(b[0]);
    const size_t qmax = na - nb + 1u;
    for (size_t i = 0; i < qmax; ++i) {
        const uint64_t qi = rem[i] * inv;
        q[i] = qi;
        if (qi == 0) continue;
        // Subtract qi * b[0..nb) from rem[i..na)
        nt::u128 prod_carry = 0;
        uint64_t borrow = 0;
        for (size_t j = 0; j < nb; ++j) {
            nt::u128 p = nt::u128(qi) * b[j] + prod_carry;
            const uint64_t plo = uint64_t(p);
            prod_carry = p >> 64;
            const uint64_t ri = rem[i + j];
            const uint64_t d1 = ri - plo;
            const uint64_t b1 = ri < plo ? 1u : 0u;
            const uint64_t d2 = d1 - borrow;
            const uint64_t b2 = d1 < borrow ? 1u : 0u;
            rem[i + j] = d2;
            borrow = b1 | b2;
        }
        uint64_t top_sub = uint64_t(prod_carry) + borrow;
        for (size_t j = i + nb; top_sub && j < na; ++j) {
            const uint64_t ri = rem[j];
            rem[j] = ri - top_sub;
            top_sub = ri < top_sub ? 1u : 0u;
        }
    }
    return strip_limbs(q, qmax);
}

void sadd(sint &r, const sint &a, const sint &b) noexcept {
    if (a.n == 0) {
        r = b;
        return;
    }
    if (b.n == 0) {
        r = a;
        return;
    }
    if (a.neg == b.neg) {
        core::limb tmp[kMaxLimbs];
        size_t rn = uadd(tmp, a.d, a.n, b.d, b.n);
        r.set_limbs(tmp, rn, a.neg);
    } else {
        int c = ucmp(a.d, a.n, b.d, b.n);
        if (c == 0) {
            r.zero();
        } else if (c > 0) {
            core::limb tmp[kMaxLimbs];
            size_t rn = usub(tmp, a.d, a.n, b.d, b.n);
            r.set_limbs(tmp, rn, a.neg);
        } else {
            core::limb tmp[kMaxLimbs];
            size_t rn = usub(tmp, b.d, b.n, a.d, a.n);
            r.set_limbs(tmp, rn, b.neg);
        }
    }
}

void ssub(sint &r, const sint &a, const sint &b) noexcept {
    sint nb = b;
    if (nb.n) nb.neg = !nb.neg;
    sadd(r, a, nb);
}

void smul_i64(sint &r, const sint &a, int64_t v) noexcept {
    if (a.n == 0 || v == 0) {
        r.zero();
        return;
    }
    const bool vneg = v < 0;
    const uint64_t av = vneg ? uint64_t(-(v + 1)) + 1ull : uint64_t(v);
    core::limb tmp[kMaxLimbs];
    size_t rn = umul_u64(tmp, a.d, a.n, av);
    r.set_limbs(tmp, rn, a.neg ^ vneg);
}

void reconstruct_b(const a_poly_rec &ap, uint32_t b_idx, sint &b_out) noexcept {
    b_out = ap.B[0];
    if (ap.b0_plus_a) sadd(b_out, b_out, ap.a);
    const uint32_t gray = b_idx ^ (b_idx >> 1);
    for (uint8_t v = 1; v < ap.s; ++v) {
        if ((gray >> (v - 1u)) & 1u) {
            ssub(b_out, b_out, ap.B[v]);
        } else {
            sadd(b_out, b_out, ap.B[v]);
        }
    }
}

resolved_config choose_siqs_config(const core::limb *n, size_t nm, const siqs_params &params) noexcept {
    resolved_config cfg{};
    cfg.bits = limb_bits(n, nm);
    cfg.digits = uint32_t(std::ceil(double(cfg.bits) * 0.3010299956639812));
    cfg.target_excess = params.target_excess >= 64u ? params.target_excess : 64u;

    struct row {
        uint32_t d;
        uint32_t fb;
        uint32_t M;
        uint32_t lp_mult;
        uint32_t a_fac;
        uint32_t spv_min_p;
        bool dlp;
    };
    static constexpr row kTable[] = {
        {30, 180, 32768, 35, 3, 24, false},       {35, 280, 32768, 40, 4, 32, false},
        {40, 480, 32768, 50, 4, 48, false},       {45, 780, 32768, 55, 5, 64, false},
        {50, 1250, 32768, 60, 6, 96, false},      {55, 2200, 65536, 65, 6, 128, true},
        {60, 3500, 65536, 70, 7, 160, true},      {65, 6200, 65536, 75, 8, 192, true},
        {70, 12000, 98304, 80, 8, 256, true},     {75, 26000, 131072, 90, 9, 256, true},
        {80, 47000, 163840, 90, 9, 256, true},    {85, 60000, 196608, 100, 10, 256, true},
        {90, 72000, 229376, 120, 11, 256, true},  {95, 93000, 294912, 140, 11, 256, true},
        {100, 115500, 327680, 150, 12, 256, true},
    };
    constexpr size_t kN = sizeof(kTable) / sizeof(kTable[0]);

    size_t idx = 0;
    while (idx + 1u < kN && kTable[idx + 1u].d <= cfg.digits) ++idx;
    const row &lo = kTable[idx];
    const row &hi = kTable[idx + 1u < kN ? idx + 1u : idx];
    double t = (hi.d > lo.d && cfg.digits > lo.d) ? double(cfg.digits - lo.d) / double(hi.d - lo.d) : 0.0;
    if (t > 1.0) t = 1.0;

    cfg.fb_size = params.fb_size ? params.fb_size : uint32_t(lo.fb + t * double(hi.fb - lo.fb));
    if (cfg.fb_size < 120u) cfg.fb_size = 120u;

    uint32_t M = params.sieve_half ? params.sieve_half : (t < 0.5 ? lo.M : hi.M);
    M = ((M + kBlockSize - 1u) / kBlockSize) * kBlockSize;
    if (M < kBlockSize) M = kBlockSize;
    cfg.sieve_half = M;
    cfg.num_blocks = (2u * M) / kBlockSize;
    cfg.a_factors = t < 0.5 ? lo.a_fac : hi.a_fac;
    // Temporarily store minimum sieved prime cutoff in spv_end; build_factor_base resolves it to FB index.
    cfg.spv_end = t < 0.5 ? lo.spv_min_p : hi.spv_min_p;

    cfg.use_dlp = params.enable_dlp && (t < 0.5 ? lo.dlp : hi.dlp);

    // Max relations capacity (1LP/2LP partials + fulls; safely generous so pool never runs dry)
    const uint32_t rel_mult = cfg.use_dlp ? (cfg.digits >= 95u ? 24u : (cfg.digits >= 90u ? 20u : 14u)) : 8u;
    cfg.max_rels = cfg.fb_size * rel_mult + 4096u;
    cfg.max_a_polys = params.max_a_polys ? params.max_a_polys : (cfg.digits <= 55 ? 4096u : (cfg.digits <= 75 ? 16384u : 32768u));

    // lp1_bound / lp2_bound finalized once FB max_prime is known (store multiplier temporarily in lp1_bound).
    cfg.lp1_bound = params.lp_mult ? params.lp_mult : uint64_t(lo.lp_mult + t * double(hi.lp_mult - lo.lp_mult));
    return cfg;
}

uint32_t choose_multiplier(const core::limb *n, size_t nm, uint32_t &direct_factor) noexcept {
    direct_factor = 0;
    // Squarefree odd multipliers <= 255
    static constexpr uint32_t kMults[] = {
        1,   3,   5,   7,   11,  13,  15,  17,  19,  21,  23,  29,  31,  33,  35,  37,  39,  41,  43,  47,  51,  53,
        55,  57,  59,  61,  65,  67,  69,  71,  73,  77,  79,  83,  85,  87,  89,  91,  93,  95,  97,  101, 103, 105,
        107, 109, 111, 113, 115, 119, 123, 127, 129, 131, 133, 137, 139, 141, 143, 145, 149, 151, 155, 157, 159, 161,
        163, 165, 167, 173, 177, 179, 181, 183, 185, 187, 191, 193, 195, 197, 199, 201, 203, 205, 209, 211, 213, 215,
        217, 219, 223, 227, 229, 231, 233, 235, 237, 239, 241, 249, 251, 253, 255};
    // First 60 odd primes for Knuth-Schroeppel scoring
    static constexpr uint32_t kPrimes[] = {
        3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,  59,  61,  67,  71,  73,
        79,  83,  89,  97,  101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
        181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283};
    constexpr size_t kNP = sizeof(kPrimes) / sizeof(kPrimes[0]);

    uint32_t n_mod[kNP];
    double log_p[kNP];
    for (size_t i = 0; i < kNP; ++i) {
        const uint32_t p = kPrimes[i];
        n_mod[i] = uint32_t(umod_u64(n, nm, p));
        if (n_mod[i] == 0) {
            direct_factor = p;
            return 1;
        }
        log_p[i] = std::log(double(p));
    }

    const uint32_t n8 = uint32_t(n[0] & 7u);
    const double ln2 = std::log(2.0);
    double best_score = -1e30;
    uint32_t best_k = 1;

    for (uint32_t k : kMults) {
        double score = -0.5 * std::log(double(k));
        const uint32_t kn8 = (k * n8) & 7u;
        if (kn8 == 1u) {
            // Q2(x) = ((2ax+b)^2 - kN) / (4a): 1 bit smaller range + always even (~3.0 bits vs 0.5 for 3,7 mod 8)
            score += 3.0 * ln2;
        } else if (kn8 == 5u) {
            score += 1.0 * ln2;
        } else {
            score += 0.5 * ln2;
        }
        for (size_t i = 0; i < kNP; ++i) {
            const uint32_t p = kPrimes[i];
            const uint32_t r = uint32_t((uint64_t(k) * n_mod[i]) % p);
            if (r == 0u) {
                score += log_p[i] / double(p);
            } else if (nt::jacobi(uint64_t(r), uint64_t(p)) == 1) {
                score += 2.0 * log_p[i] / double(p - 1u);
            }
        }
        if (score > best_score) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

status build_factor_base(siqs_shared &sh, frame &persist, const exec &e, uint32_t &direct_factor) noexcept {
    direct_factor = 0;
    const uint32_t target_fb = sh.cfg.fb_size;

    // Upper bound on prime needed to find `target_fb` quadratic residues (~2x pi(x))
    const double need_primes = double(target_fb) * 2.35 + 256.0;
    const double lnp = std::log(need_primes > 16.0 ? need_primes : 16.0);
    uint64_t p_limit = uint64_t(need_primes * (lnp + std::log(lnp) + 1.5)) + 4096ull;

    nt::prime_sieve_plan ps_plan{};
    nt::prime_limits ps_lim{};
    ps_lim.threads = 1;
    status st = nt::prime_sieve_query(2, p_limit, ps_lim, ps_plan);
    if (!st.ok()) return st;

    // Allocate persistent SoA factor base arrays BEFORE opening e.stack scratch scope
    // (persist may alias e.stack when called from siqs_run). Pad to multiple of 32 for AVX-512.
    const uint32_t max_fb_pad = (target_fb + 31u) & ~31u;
    // There are exactly 3512 primes < 32768; cap med_pad safely at min(target_fb, 3552) rounded up to 32.
    const uint32_t max_med_pad = ((target_fb < 3552u ? target_fb : 3552u) + 31u) & ~31u;
    factor_base &fb = sh.fb;
    fb.prime = persist.take<uint32_t>(max_fb_pad);
    fb.sqrt_kn = persist.take<uint32_t>(max_fb_pad);
    fb.pinv32 = persist.take<uint32_t>(max_fb_pad);
    fb.barrett_m = persist.take<uint64_t>(max_fb_pad);
    fb.logp = persist.take<uint8_t>(max_fb_pad);
    fb.pinv16 = persist.take<uint16_t>(max_med_pad);
    fb.qmax16 = persist.take<uint16_t>(max_med_pad);

    const uint64_t raw_cap = nt::prime_count_upper(p_limit) + 64u;
    frame_scope sc(e.stack);
    if (e.stack.room() < ps_plan.frame_bytes + raw_cap * sizeof(uint64_t) + 65536u) {
        const size_t need = ps_plan.frame_bytes + raw_cap * sizeof(uint64_t) + 65536u;
        return status{code::insufficient, subject::memory_bytes, 0, need, e.stack.room()};
    }

    uint64_t *raw_primes = e.stack.take<uint64_t>(raw_cap);
    const uint64_t nraw = nt::prime_sieve_generate(ps_plan, e, raw_primes, raw_cap);

    // Index 0 is prime 2
    fb.prime[0] = 2u;
    fb.sqrt_kn[0] = 1u;
    fb.pinv32[0] = 0u;
    fb.barrett_m[0] = 0u;
    fb.logp[0] = 1u;
    uint32_t count = 1u;

    for (uint64_t idx = 1u; idx < nraw && count < target_fb; ++idx) {
        const uint32_t p = uint32_t(raw_primes[idx]);
        const nt::barrett32 B(p);
        const uint32_t r = uint32_t(umod_barrett32(sh.kn.d, sh.kn.n, p, B.m));
        if (r == 0u) {
            // Check if p divides N directly (not just multiplier k)
            if (umod_barrett32(sh.n, sh.nm, p, B.m) == 0u) {
                direct_factor = p;
                return ok_status();
            }
            // p divides multiplier k: include in FB with sqrt_kn = 0 (skipped in sieve, checked in trial div)
            fb.prime[count] = p;
            fb.sqrt_kn[count] = 0u;
            fb.pinv32[count] = uint32_t(nt::binvert(p));
            fb.barrett_m[count] = B.m;
            fb.logp[count] = uint8_t(std::lround(std::log2(double(p))));
            ++count;
            continue;
        }
        if (nt::jacobi(uint64_t(r), uint64_t(p)) != 1) continue;
        const uint64_t t = nt::sqrtmod32(r, B);
        SBN4_INVARIANT(t < p, "siqs: sqrtmod32 failed for QR");
        fb.prime[count] = p;
        fb.sqrt_kn[count] = uint32_t(t);
        fb.pinv32[count] = uint32_t(nt::binvert(p));
        fb.barrett_m[count] = B.m;
        fb.logp[count] = uint8_t(std::lround(std::log2(double(p))));
        ++count;
    }

    fb.size = count;
    fb.padded_size = (count + 31u) & ~31u;
    fb.max_prime = fb.prime[count - 1u];
    sh.cfg.fb_size = count;

    // Sentinel-fill padding lanes [count .. padded_size)
    for (uint32_t i = count; i < fb.padded_size; ++i) {
        fb.prime[i] = 0x7fffffffu;
        fb.sqrt_kn[i] = 0u;
        fb.pinv32[i] = 0u;
        fb.barrett_m[i] = 0u;
        fb.logp[i] = 0u;
    }

    // Record odd primes dividing multiplier k (sqrt_kn == 0)
    fb.num_k_facs = 0;
    for (uint32_t i = 1u; i < count; ++i) {
        if (fb.sqrt_kn[i] == 0u && fb.num_k_facs < 8u) fb.k_fac_idx[fb.num_k_facs++] = i;
    }

    // Locate med_end (first prime >= kBlockSize) and populate 16-bit Hensel resieve tables
    uint32_t med_end = 1u;
    while (med_end < count && fb.prime[med_end] < kBlockSize) ++med_end;
    sh.cfg.med_end = med_end;
    fb.med_pad = (med_end + 31u) & ~31u;
    SBN4_INVARIANT(fb.med_pad <= max_med_pad, "siqs: med_pad within allocated cap");
    fb.pinv16[0] = 0u;
    fb.qmax16[0] = 0u;
    for (uint32_t i = 1u; i < med_end; ++i) {
        const uint32_t p = fb.prime[i];
        fb.pinv16[i] = uint16_t(fb.pinv32[i]);
        fb.qmax16[i] = (fb.sqrt_kn[i] != 0u) ? uint16_t(65535u / p) : 0u;
    }
    for (uint32_t i = med_end; i < fb.med_pad; ++i) {
        fb.pinv16[i] = 0u;
        fb.qmax16[i] = 0u;
    }

    // Resolve spv_end (previously holding spv_min_p) to actual FB index (capped <= 64 for qmax32[])
    const uint32_t spv_min_p = sh.cfg.spv_end;
    uint32_t spv_idx = 1u;
    while (spv_idx < med_end && fb.prime[spv_idx] < spv_min_p) ++spv_idx;
    if (spv_idx > 64u) spv_idx = 64u;
    if (spv_idx < 4u && med_end > 4u) spv_idx = 4u;
    if (spv_idx >= count / 3u) spv_idx = count / 3u;
    if (spv_idx >= med_end) spv_idx = med_end > 1u ? (med_end - 1u) : 1u;
    sh.cfg.spv_end = spv_idx;

    std::memset(fb.qmax32, 0, sizeof(fb.qmax32));
    for (uint32_t i = 1u; i < spv_idx; ++i) {
        fb.qmax32[i] = (fb.sqrt_kn[i] != 0u) ? uint32_t(0xffffffffu / fb.prime[i]) : 0u;
    }

    // Partition large primes [med_end .. count) into <= 65536-prime slices with logp span <= 1 bit
    fb.num_slices = 0;
    uint32_t s_cur = med_end;
    while (s_cur < count && fb.num_slices < kMaxSlices) {
        const uint8_t base_log = fb.logp[s_cur];
        uint32_t s_end = s_cur;
        while (s_end < count && (s_end - s_cur) < kSlicePrimes && fb.logp[s_end] <= base_log + 1u) ++s_end;
        uint32_t log_split = s_cur;
        while (log_split < s_end && fb.logp[log_split] == base_log) ++log_split;
        fb.slice_start[fb.num_slices] = s_cur;
        fb.slice_log_split[fb.num_slices] = log_split;
        fb.slice_log_base[fb.num_slices] = base_log;
        ++fb.num_slices;
        s_cur = s_end;
    }
    fb.slice_start[fb.num_slices] = count;

    // Finalize 1LP & 2LP bounds
    const uint64_t lp_mult = sh.cfg.lp1_bound;
    uint64_t lp1 = uint64_t(fb.max_prime) * lp_mult;
    if (lp1 > (1ull << 31)) lp1 = 1ull << 31;
    sh.cfg.lp1_bound = lp1;
    const double dlp_exp =
        (sh.cfg.bits < 270u) ? 1.75 : ((sh.cfg.bits < 290u) ? 1.80 : ((sh.cfg.bits < 330u) ? 1.90 : 1.95));
    if (sh.cfg.use_dlp) {
        double mfb_bits = dlp_exp * std::log2(double(lp1));
        if (mfb_bits > 62.0) mfb_bits = 62.0;
        sh.cfg.lp2_bound = uint64_t(std::pow(2.0, mfb_bits));
    } else {
        sh.cfg.lp2_bound = 0;
    }

    // Compute exact target_a = isqrt(2*kN)/M (standard) or isqrt(kN/2)/M (Q2)
    core::limb kn_scaled[kMaxLimbs];
    size_t ksn = 0;
    if (sh.cfg.use_q2) {
        // kN / 2
        ksn = sh.kn.n;
        for (size_t i = 0; i < ksn; ++i) {
            kn_scaled[i] = (sh.kn.d[i] >> 1) | ((i + 1u < ksn) ? (sh.kn.d[i + 1u] << 63) : 0ull);
        }
        ksn = strip_limbs(kn_scaled, ksn);
    } else {
        // 2 * kN
        ksn = umul_u64(kn_scaled, sh.kn.d, sh.kn.n, 2u);
    }
    core::limb sq[kMaxLimbs];
    size_t sqn = (ksn + 1u) / 2u;
    {
        frame_scope sq_sc(e.stack);
        st = plan::fsqrt_residue(e, sq, nullptr, kn_scaled, ksn, plan::root_want::root);
        if (!st.ok()) return st;
    }
    core::limb ta[kMaxLimbs];
    size_t tan = 0;
    udivmod_u64(ta, tan, sq, sqn, sh.cfg.sieve_half);
    if (tan == 0) {
        ta[0] = 1;
        tan = 1;
    }
    sh.target_a.set_limbs(ta, tan, false);

    // Choose A-factor count `s` and FB window [a_fb_lo, a_fb_hi) so q_j ~ target_a^(1/s) lies nicely inside FB
    const double log2_ta = double(limb_bits(sh.target_a.d, sh.target_a.n)) - 0.5;
    uint32_t s = sh.cfg.a_factors;
    while (s > 3u && (log2_ta / double(s)) < 9.5) --s;
    while (s < kMaxAFactors && (log2_ta / double(s)) > 15.0) ++s;
    sh.cfg.a_factors = s;

    const double ideal_q = std::pow(2.0, log2_ta / double(s));
    uint32_t q_lo = uint32_t(ideal_q * 0.45);
    uint32_t q_hi = uint32_t(ideal_q * 2.20);
    if (q_lo < 100u) q_lo = 100u;
    if (q_hi > fb.max_prime) q_hi = fb.max_prime;

    uint32_t ilo = uint32_t(algo::lower_bound(fb.prime, fb.prime + count, q_lo) - fb.prime);
    uint32_t ihi = uint32_t(algo::lower_bound(fb.prime, fb.prime + count, q_hi) - fb.prime);
    if (ilo < sh.cfg.spv_end) ilo = sh.cfg.spv_end;
    if (ihi <= ilo + s + 8u) {
        ilo = sh.cfg.spv_end;
        ihi = count;
    }
    sh.cfg.a_fb_lo = ilo;
    sh.cfg.a_fb_hi = ihi;

    // Calibrate SPV bias and uint8 log2 sieve threshold
    double spv_avg = 0.0;
    for (uint32_t i = 1u; i < sh.cfg.spv_end; ++i) {
        if (fb.sqrt_kn[i] != 0u) spv_avg += 2.0 * double(fb.logp[i]) / double(fb.prime[i]);
    }
    // Add prime 2 average contribution (Q2 always divisible by 2 -> ~2.5 bits; standard -> ~1.0 bit)
    spv_avg += sh.cfg.use_q2 ? 2.5 : 1.0;
    // Smooth relations are conditioned on above-average small-prime divisibility (std ~6 bits for p < 256);
    // with 64-way AVX-512 IFMA batched cofactoring (~1.8 us/cof), generous 2LP margin maximizes yield per poly.
    const double spv_fudge = spv_avg + (sh.cfg.use_dlp ? 10.5 : 5.5);
    sh.cfg.spv_fudge = uint8_t(spv_fudge < 46.0 ? spv_fudge : 46.0);

    // Peak log2(|Q(x)|) at |x| = M (and x = 0):
    //   standard: log2(M * sqrt(kN/2)) = bits(kN)/2 + log2(M) - 0.5
    //   Q2:       log2(M * sqrt(kN/8)) = bits(kN)/2 + log2(M) - 1.5
    const double kn_bits = double(limb_bits(sh.kn.d, sh.kn.n));
    const double log2_M = std::log2(double(sh.cfg.sieve_half));
    const double q_peak = 0.5 * kn_bits + log2_M - (sh.cfg.use_q2 ? 1.5 : 0.5);
    const double lp_bits = sh.cfg.use_dlp ? (dlp_exp * std::log2(double(sh.cfg.lp1_bound)))
                                          : (1.02 * std::log2(double(sh.cfg.lp1_bound)));
    double base_thresh = q_peak - lp_bits - double(sh.cfg.spv_fudge);
    if (base_thresh < 10.0) base_thresh = 10.0;
    if (base_thresh > 230.0) base_thresh = 230.0;
    sh.cfg.sieve_thresh = uint8_t(base_thresh);

    // Per-block parabola adjustment: |Q(x)| / |Q_peak| ~= |2*(x/M)^2 - 1|.
    // Outer blocks (|x| ~ M) get tighter threshold (fewer false positives); root blocks (|x| ~ 0.7M) get looser threshold.
    const uint32_t nb = sh.cfg.num_blocks <= 128u ? sh.cfg.num_blocks : 128u;
    for (uint32_t blk = 0; blk < nb; ++blk) {
        const double t0 = -1.0 + 2.0 * double(blk) / double(nb);
        const double t1 = -1.0 + 2.0 * double(blk + 1u) / double(nb);
        double avg_f = 0.0;
        for (int s_pt = 0; s_pt < 8; ++s_pt) {
            const double tt = t0 + (t1 - t0) * (double(s_pt) + 0.5) / 8.0;
            avg_f += std::fabs(2.0 * tt * tt - 1.0);
        }
        avg_f *= 0.125;
        double adj = avg_f > 0.09 ? std::log2(avg_f) : -3.5;
        if (adj < -3.5) adj = -3.5;
        if (adj > 0.0) adj = 0.0;
        double bt = base_thresh + adj;
        if (bt < 10.0) bt = 10.0;
        if (bt > 230.0) bt = 230.0;
        sh.cfg.block_thresh[blk] = uint8_t(std::lround(bt));
    }

    return ok_status();
}

bool init_a_poly_params(const siqs_shared &sh, uint32_t seq, a_poly_rec &ap, sint &b0_out) noexcept {
    const factor_base &fb = sh.fb;
    const uint32_t s = sh.cfg.a_factors;
    const uint32_t ilo = sh.cfg.a_fb_lo;
    const uint32_t ihi = sh.cfg.a_fb_hi;
    const uint32_t span = ihi - ilo;
    if (span <= s) return false;

    uint64_t rng = sh.seed ^ (uint64_t(seq + 1u) * 0x9e3779b97f4a7c15ull);
    uint32_t chosen[kMaxAFactors];
    uint32_t best_chosen[kMaxAFactors];
    sint a_val, best_a;
    double best_err = 1e30;

    auto top_double = [](const sint &v) -> double {
        if (v.n == 0) return 0.0;
        if (v.n == 1) return double(v.d[0]);
        return std::ldexp(double(v.d[v.n - 1]) + std::ldexp(double(v.d[v.n - 2]), -64), int((v.n - 1) * 64));
    };
    const double target_d = top_double(sh.target_a);

    // Evaluate up to 16 random (s-1)-tuples + binary-searched last prime and keep the A closest to target_a!
    bool ok = false;
    for (int attempt = 0; attempt < 24; ++attempt) {
        a_val.set_u64(1);
        uint32_t picked = 0;
        int guard = 0;
        while (picked + 1u < s && guard < 256) {
            ++guard;
            uint32_t idx = ilo + uint32_t(splitmix64(rng) % span);
            if (fb.sqrt_kn[idx] == 0u) continue;
            bool dup = false;
            for (uint32_t k = 0; k < picked; ++k)
                if (chosen[k] == idx) {
                    dup = true;
                    break;
                }
            if (dup) continue;
            chosen[picked++] = idx;
            core::limb tmp[kMaxLimbs];
            size_t tn = umul_u64(tmp, a_val.d, a_val.n, fb.prime[idx]);
            a_val.set_limbs(tmp, tn, false);
        }
        if (picked + 1u < s) continue;

        const uint32_t tb = limb_bits(sh.target_a.d, sh.target_a.n);
        const uint32_t ab = limb_bits(a_val.d, a_val.n);
        if (tb + 4u < ab) continue;
        const double den = top_double(a_val);
        const double q_want = den > 0.0 ? target_d / den : 0.0;
        if (q_want < double(fb.prime[sh.cfg.spv_end]) * 0.5 || q_want > double(fb.max_prime) * 2.0) continue;

        uint32_t q_clamped = q_want > double(fb.max_prime) ? fb.max_prime : uint32_t(q_want);
        uint32_t last_idx = uint32_t(algo::lower_bound(fb.prime + sh.cfg.spv_end, fb.prime + fb.size, q_clamped) - fb.prime);
        if (last_idx >= fb.size) last_idx = fb.size - 1u;

        bool found_last = false;
        for (int delta = 0; delta < 64; ++delta) {
            uint32_t cand = (delta & 1) ? (last_idx > uint32_t(delta >> 1) ? last_idx - uint32_t(delta >> 1) : 1u)
                                        : (last_idx + uint32_t(delta >> 1));
            if (cand < sh.cfg.spv_end || cand >= fb.size) continue;
            if (fb.sqrt_kn[cand] == 0u) continue;
            bool dup = false;
            for (uint32_t k = 0; k < picked; ++k)
                if (chosen[k] == cand) {
                    dup = true;
                    break;
                }
            if (!dup) {
                chosen[picked++] = cand;
                core::limb tmp[kMaxLimbs];
                size_t tn = umul_u64(tmp, a_val.d, a_val.n, fb.prime[cand]);
                a_val.set_limbs(tmp, tn, false);
                found_last = true;
                break;
            }
        }
        if (found_last) {
            const double ratio = top_double(a_val) / target_d;
            const double err = std::fabs(std::log(ratio > 1e-30 ? ratio : 1e-30));
            if (!ok || err < best_err) {
                ok = true;
                best_err = err;
                best_a = a_val;
                std::memcpy(best_chosen, chosen, s * sizeof(uint32_t));
                if (best_err < 0.025) break;  // within 2.5% of ideal target_a
            }
        }
    }
    if (!ok) return false;
    a_val = best_a;
    std::memcpy(chosen, best_chosen, s * sizeof(uint32_t));

    algo::sort(chosen, chosen + s);
    ap.s = uint8_t(s);
    ap.is_q2 = sh.cfg.use_q2 ? 1u : 0u;
    ap.b0_plus_a = 0u;
    ap.a = a_val;
    for (uint32_t v = 0; v < s; ++v) ap.fb_idx[v] = chosen[v];

    // Compute B_0 .. B_{s-1}
    b0_out.zero();
    for (uint32_t v = 0; v < s; ++v) {
        const uint32_t idx = chosen[v];
        const uint32_t qv = fb.prime[idx];
        const uint32_t tv = fb.sqrt_kn[idx];
        core::limb av[kMaxLimbs];
        size_t avn = 0;
        udivmod_u64(av, avn, ap.a.d, ap.a.n, qv);
        const uint64_t av_mod = umod_barrett32(av, avn, qv, fb.barrett_m[idx]);
        const uint64_t inv = nt::invmod(av_mod, qv);
        uint64_t gamma = (uint64_t(tv) * inv) % qv;
        if (gamma > qv / 2u) gamma = qv - gamma;
        core::limb bv[kMaxLimbs];
        size_t bvn = umul_u64(bv, av, avn, gamma);
        ap.B[v].set_limbs(bv, bvn, false);
        sadd(b0_out, b0_out, ap.B[v]);
    }
    if (ap.is_q2 && ((b0_out.n == 0) || ((b0_out.d[0] & 1u) == 0u))) {
        sadd(b0_out, b0_out, ap.a);
        ap.b0_plus_a = 1u;
    }
    return true;
}

bool init_a_poly(const siqs_shared &sh, uint32_t seq, a_poly_rec &ap, siqs_worker_buf &wb) noexcept {
    sint b0;
    if (!init_a_poly_params(sh, seq, ap, b0)) return false;

    const factor_base &fb = sh.fb;
    const uint32_t s = ap.s;

    // Mark A-factor primes in worker buffer & prepare per-A-poly qmax16_eff for AVX-512 Hensel resieve
    const uint32_t fb_n = fb.size;
    const uint32_t fb_pad = fb.padded_size;
    std::memset(wb.is_a_fac, 0, fb_pad);
    std::memcpy(wb.qmax16_eff, fb.qmax16, fb.med_pad * sizeof(uint16_t));
    for (uint32_t v = 0; v < s; ++v) {
        const uint32_t idx = ap.fb_idx[v];
        wb.is_a_fac[idx] = 1u;
        if (idx < sh.cfg.med_end) wb.qmax16_eff[idx] = 0u;
    }

    // Prime 2 (index 0) and padding tail [fb_n .. fb_pad) get kDisabledRoot + zero delta.
    wb.soln1[0] = siqs_avx512::kDisabledRoot;
    wb.soln2[0] = siqs_avx512::kDisabledRoot;
    for (uint32_t v = 1u; v < s; ++v) wb.b_ainv[size_t(v) * fb_pad] = 0u;
    for (uint32_t i = fb_n; i < fb_pad; ++i) {
        wb.soln1[i] = siqs_avx512::kDisabledRoot;
        wb.soln2[i] = siqs_avx512::kDisabledRoot;
        for (uint32_t v = 1u; v < s; ++v) wb.b_ainv[size_t(v) * fb_pad + i] = 0u;
    }

    // Precompute initial shifted roots soln1[i], soln2[i] in [0, p) and Gray-code deltas b_ainv[v * fb_pad + i]
    // for ALL odd FB primes [1 .. fb_n), including [1 .. spv_end) for AVX-512 32-bit Hensel small-prime resieve.
    const uint32_t M = sh.cfg.sieve_half;
    for (uint32_t i = 1u; i < fb_n; ++i) {
        if (wb.is_a_fac[i] || fb.sqrt_kn[i] == 0u) {
            wb.soln1[i] = siqs_avx512::kDisabledRoot;
            wb.soln2[i] = siqs_avx512::kDisabledRoot;
            for (uint32_t v = 1u; v < s; ++v) wb.b_ainv[size_t(v) * fb_pad + i] = 0u;
            continue;
        }
        const uint32_t p = fb.prime[i];
        const uint64_t bm = fb.barrett_m[i];
        const uint32_t a_mod = uint32_t(umod_barrett32(ap.a.d, ap.a.n, p, bm));
        const uint32_t ainv = uint32_t(nt::invmod(a_mod, p));
        const uint32_t alpha = ap.is_q2 ? ((ainv & 1u) ? ((ainv + p) >> 1) : (ainv >> 1)) : ainv;

        const uint32_t b0_mod = uint32_t(umod_barrett32(b0.d, b0.n, p, bm));
        const uint32_t tp = fb.sqrt_kn[i];
        const uint32_t d1 = tp >= b0_mod ? (tp - b0_mod) : (tp + p - b0_mod);
        const uint32_t neg_tp = p - tp;
        const uint32_t d2 = neg_tp >= b0_mod ? (neg_tp - b0_mod) : (neg_tp + p - b0_mod);
        const uint32_t r1 = barrett_red64(uint64_t(alpha) * d1, p, bm);
        const uint32_t r2 = barrett_red64(uint64_t(alpha) * d2, p, bm);
        const uint32_t m_mod = barrett_red64(M, p, bm);

        uint32_t s1 = r1 + m_mod;
        if (s1 >= p) s1 -= p;
        uint32_t s2 = r2 + m_mod;
        if (s2 >= p) s2 -= p;
        wb.soln1[i] = s1;
        wb.soln2[i] = s2;

        // Precompute Gray-code deltas for v = 1 .. s-1:
        //   Q2:       delta = a^(-1) * B_v mod p
        //   standard: delta = 2 * a^(-1) * B_v mod p
        const uint32_t mult = ap.is_q2 ? ainv : ((ainv << 1) >= p ? ((ainv << 1) - p) : (ainv << 1));
        for (uint32_t v = 1u; v < s; ++v) {
            const uint32_t bv_mod = uint32_t(umod_barrett32(ap.B[v].d, ap.B[v].n, p, bm));
            wb.b_ainv[size_t(v) * fb_pad + i] = barrett_red64(uint64_t(mult) * bv_mod, p, bm);
        }
    }
    return true;
}

}  // namespace sbn4::factor::siqs_detail
