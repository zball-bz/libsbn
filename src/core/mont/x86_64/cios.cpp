// SPDX-License-Identifier: LGPL-3.0-or-later
// Fixed-width scalar ADX/BMI2 Montgomery kernels (dispatch + register-resident 128-bit pow_mont_2 / powmod_2)
// for odd moduli up to 16 limbs (1024 bits). Inline ADX assembly lives in x86_64/ per layout rules.
#include "core/mont/backend.hpp"
#include "core/bdiv.hpp"
#include "core/div_word.hpp"
#include "core/u52/u52.hpp"

namespace sbn4::core::mont::kernel {
namespace {

using u128 = unsigned __int128;

[[gnu::always_inline]] inline void mul1_inline(limb *r, const limb *a, const limb *b, const limb *m,
                                               limb inv) noexcept {
    const u128 p = u128(a[0]) * b[0];
    const limb q = limb(p) * inv;
    const u128 s = p + u128(q) * m[0];
    const limb cy = limb(s < p);
    const limb hi = limb(s >> 64);
    r[0] = (cy || hi >= m[0]) ? limb(hi - m[0]) : hi;
}

[[gnu::always_inline]] inline void redc1_inline(limb *r, const limb *t, const limb *m, limb inv) noexcept {
    const limb q = t[0] * inv;
    const u128 qm = u128(q) * m[0];
    const limb qm_hi = limb(qm >> 64);
    const limb cy0 = limb(t[0] != 0);
    const u128 sum = u128(t[1]) + qm_hi + cy0;
    const limb cy = limb(sum >> 64);
    const limb hi = limb(sum);
    r[0] = (cy || hi >= m[0]) ? limb(hi - m[0]) : hi;
}

[[gnu::noinline]] void mul_u52_redc_13_16(limb *r, const limb *a, const limb *b, const limb *m, limb inv,
                                          size_t n) noexcept {
    limb t[32];
    core::mul_u52(t, a, n, b, n);
    switch (n) {
    case 13: sbn4_mont_redc_13(r, t, m, inv); break;
    case 14: sbn4_mont_redc_14(r, t, m, inv); break;
    case 15: sbn4_mont_redc_15(r, t, m, inv); break;
    case 16: sbn4_mont_redc_16(r, t, m, inv); break;
    default: SBN4_INVARIANT(false, "mul_u52_redc_13_16: n in [13, 16]");
    }
}

[[gnu::noinline]] void sqr_redc_5_16(limb *r, const limb *a, const limb *m, limb inv, size_t n) noexcept {
    limb t[32];
    switch (n) {
    case 5: core::sqr_fixed[4](t, a); sbn4_mont_redc_5(r, t, m, inv); break;
    case 6: core::sqr_fixed[5](t, a); sbn4_mont_redc_6(r, t, m, inv); break;
    case 7: core::sqr_fixed[6](t, a); sbn4_mont_redc_7(r, t, m, inv); break;
    case 8: core::sqr_fixed[7](t, a); sbn4_mont_redc_8(r, t, m, inv); break;
    case 9: sbn4_sqr_9(t, a); sbn4_mont_redc_9(r, t, m, inv); break;
    case 10: sbn4_sqr_10(t, a); sbn4_mont_redc_10(r, t, m, inv); break;
    case 11: sbn4_sqr_11(t, a); sbn4_mont_redc_11(r, t, m, inv); break;
    case 12: sbn4_sqr_12(t, a); sbn4_mont_redc_12(r, t, m, inv); break;
    case 13: sbn4_sqr_13(t, a); sbn4_mont_redc_13(r, t, m, inv); break;
    case 14: sbn4_sqr_14(t, a); sbn4_mont_redc_14(r, t, m, inv); break;
    case 15: sbn4_sqr_15(t, a); sbn4_mont_redc_15(r, t, m, inv); break;
    case 16: sbn4_sqr_16(t, a); sbn4_mont_redc_16(r, t, m, inv); break;
    default: SBN4_INVARIANT(false, "sqr_redc_5_16: n in [5, 16]");
    }
}

// In-place 2-limb Montgomery square: (a0, a1) = (a0, a1)^2 * 2^(-128) mod M.
// Strict (Lazy=false): inputs < M -> output < M.
// Lazy   (Lazy=true):  M < 2^126 (m1 < 2^62), inputs < 2M -> output < 2M (skips final conditional sub).
template <bool Lazy>
[[gnu::always_inline]] inline void mont_sqr2_adx(limb &a0, limb &a1, limb m0, limb m1, limb inv) noexcept {
    limb r1, r2, tmp, hi;
    if constexpr (Lazy) {
        asm(
            "movq %[a0], %%rdx\n\t"
            "mulxq %[a1], %[r1], %[r2]\n\t"
            "mulxq %%rdx, %[a0], %[hi]\n\t"
            "movq %[a1], %%rdx\n\t"
            "mulxq %%rdx, %[a1], %[tmp]\n\t"
            "xorl %%edx, %%edx\n\t"
            "adcxq %[r1], %[r1]\n\t"
            "adoxq %[hi], %[r1]\n\t"
            "adcxq %[r2], %[r2]\n\t"
            "adoxq %[a1], %[r2]\n\t"
            "adcxq %%rdx, %[tmp]\n\t"
            "adoxq %%rdx, %[tmp]\n\t"
            // Reduction step 0: fold c2 <= 1 directly into tmp (r3 <= 2^64 - 2, cannot overflow)
            "movq %[a0], %%rdx\n\t"
            "imulq %[inv], %%rdx\n\t"
            "xorl %k[a1], %k[a1]\n\t"
            "mulxq %[m0], %[hi], %[a1]\n\t"
            "adcxq %[a0], %[hi]\n\t"
            "mulxq %[m1], %[hi], %[a0]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[a1], %[hi]\n\t"
            "adoxq %[r1], %[hi]\n\t"
            "adcxq %[r2], %[a0]\n\t"
            "adoxq %%rdx, %[a0]\n\t"
            "adcxq %%rdx, %[tmp]\n\t"
            "adoxq %%rdx, %[tmp]\n\t"
            // Reduction step 1 (result < 2M < 2^127, top carry = 0)
            "movq %[hi], %%rdx\n\t"
            "imulq %[inv], %%rdx\n\t"
            "xorl %k[r2], %k[r2]\n\t"
            "mulxq %[m0], %[a1], %[r2]\n\t"
            "adcxq %[hi], %[a1]\n\t"
            "mulxq %[m1], %[hi], %[a1]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[r2], %[hi]\n\t"
            "adoxq %[a0], %[hi]\n\t"
            "adcxq %[tmp], %[a1]\n\t"
            "adoxq %%rdx, %[a1]\n\t"
            "movq %[hi], %[a0]\n\t"
            : [a0] "+&r"(a0), [a1] "+&r"(a1), [r1] "=&r"(r1), [r2] "=&r"(r2), [tmp] "=&r"(tmp), [hi] "=&r"(hi)
            : [m0] "r"(m0), [m1] "r"(m1), [inv] "r"(inv)
            : "rdx", "cc");
    } else {
        asm(
            "movq %[a0], %%rdx\n\t"
            "mulxq %[a1], %[r1], %[r2]\n\t"
            "mulxq %%rdx, %[a0], %[hi]\n\t"
            "movq %[a1], %%rdx\n\t"
            "mulxq %%rdx, %[a1], %[tmp]\n\t"
            "xorl %%edx, %%edx\n\t"
            "adcxq %[r1], %[r1]\n\t"
            "adoxq %[hi], %[r1]\n\t"
            "adcxq %[r2], %[r2]\n\t"
            "adoxq %[a1], %[r2]\n\t"
            "adcxq %%rdx, %[tmp]\n\t"
            "adoxq %%rdx, %[tmp]\n\t"
            // Reduction step 0: keep c2 in r1 (when M = 2^128-1, a = M-1 has r3 = 2^64-1, so tmp+c2 can wrap!)
            "movq %[a0], %%rdx\n\t"
            "imulq %[inv], %%rdx\n\t"
            "xorl %k[a1], %k[a1]\n\t"
            "mulxq %[m0], %[hi], %[a1]\n\t"
            "adcxq %[a0], %[hi]\n\t"
            "mulxq %[m1], %[hi], %[a0]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[a1], %[hi]\n\t"
            "adoxq %[r1], %[hi]\n\t"
            "adcxq %[r2], %[a0]\n\t"
            "adoxq %%rdx, %[a0]\n\t"
            "movl $0, %k[r1]\n\t"
            "adcxq %%rdx, %[r1]\n\t"
            "adoxq %%rdx, %[r1]\n\t"
            // Reduction step 1
            "movq %[hi], %%rdx\n\t"
            "imulq %[inv], %%rdx\n\t"
            "xorl %k[r2], %k[r2]\n\t"
            "mulxq %[m0], %[a1], %[r2]\n\t"
            "adcxq %[hi], %[a1]\n\t"
            "mulxq %[m1], %[hi], %[a1]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[r2], %[hi]\n\t"
            "adoxq %[a0], %[hi]\n\t"
            "adcxq %[tmp], %[a1]\n\t"
            "adoxq %[r1], %[a1]\n\t"
            "movl $0, %k[r2]\n\t"
            "adcxq %%rdx, %[r2]\n\t"
            "adoxq %%rdx, %[r2]\n\t"
            // Conditional subtract M if (hi, a1, r2) >= M
            "movq %[hi], %[a0]\n\t"
            "subq %[m0], %[a0]\n\t"
            "movq %[a1], %[tmp]\n\t"
            "sbbq %[m1], %[tmp]\n\t"
            "sbbq $0, %[r2]\n\t"
            "cmovbq %[hi], %[a0]\n\t"
            "cmovncq %[tmp], %[a1]\n\t"
            : [a0] "+&r"(a0), [a1] "+&r"(a1), [r1] "=&r"(r1), [r2] "=&r"(r2), [tmp] "=&r"(tmp), [hi] "=&r"(hi)
            : [m0] "r"(m0), [m1] "r"(m1), [inv] "r"(inv)
            : "rdx", "cc");
    }
}

// In-place 2-limb CIOS Montgomery multiply: (a0, a1) = (a0, a1) * b[0..2) * 2^(-128) mod M.
template <bool Lazy>
[[gnu::always_inline]] inline void mont_mul2_adx(limb &a0, limb &a1, const limb *b, limb m0, limb m1,
                                                 limb inv) noexcept {
    limb t0, t1, t2, hi, tmp;
    if constexpr (Lazy) {
        asm(
            "movq 0(%[b]), %%rdx\n\t"
            "xorl %k[t2], %k[t2]\n\t"
            "mulxq %[a0], %[t0], %[hi]\n\t"
            "mulxq %[a1], %[t1], %[tmp]\n\t"
            "adcxq %[hi], %[t1]\n\t"
            "adcxq %[tmp], %[t2]\n\t"
            "movq %[t0], %%rdx\n\t"
            "imulq %[inv], %%rdx\n\t"
            "xorl %k[hi], %k[hi]\n\t"
            "mulxq %[m0], %[tmp], %[hi]\n\t"
            "adcxq %[t0], %[tmp]\n\t"
            "mulxq %[m1], %[tmp], %[t0]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[hi], %[tmp]\n\t"
            "adoxq %[t1], %[tmp]\n\t"
            "adcxq %[t2], %[t0]\n\t"
            "adoxq %%rdx, %[t0]\n\t"
            "movl $0, %k[t2]\n\t"
            "adcxq %%rdx, %[t2]\n\t"
            "adoxq %%rdx, %[t2]\n\t"
            "movq 8(%[b]), %%rdx\n\t"
            "xorl %k[hi], %k[hi]\n\t"
            "mulxq %[a0], %[t1], %[hi]\n\t"
            "adoxq %[tmp], %[t1]\n\t"
            "mulxq %[a1], %[tmp], %[a0]\n\t"
            "adcxq %[hi], %[tmp]\n\t"
            "adoxq %[t0], %[tmp]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[t2], %[a0]\n\t"
            "adoxq %%rdx, %[a0]\n\t"
            "movq %[t1], %%rdx\n\t"
            "imulq %[inv], %%rdx\n\t"
            "xorl %k[hi], %k[hi]\n\t"
            "mulxq %[m0], %[t2], %[hi]\n\t"
            "adcxq %[t1], %[t2]\n\t"
            "mulxq %[m1], %[t2], %[t1]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[hi], %[t2]\n\t"
            "adoxq %[tmp], %[t2]\n\t"
            "adcxq %[a0], %[t1]\n\t"
            "adoxq %%rdx, %[t1]\n\t"
            "movq %[t2], %[a0]\n\t"
            "movq %[t1], %[a1]\n\t"
            : [a0] "+&r"(a0), [a1] "+&r"(a1), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [hi] "=&r"(hi),
              [tmp] "=&r"(tmp)
            : [b] "r"(b), [m0] "r"(m0), [m1] "r"(m1), [inv] "r"(inv),
              [b_mem] "m"(*reinterpret_cast<const limb(*)[2]>(b))
            : "rdx", "cc");
    } else {
        asm(
            "movq 0(%[b]), %%rdx\n\t"
            "xorl %k[t2], %k[t2]\n\t"
            "mulxq %[a0], %[t0], %[hi]\n\t"
            "mulxq %[a1], %[t1], %[tmp]\n\t"
            "adcxq %[hi], %[t1]\n\t"
            "adcxq %[tmp], %[t2]\n\t"
            "movq %[t0], %%rdx\n\t"
            "imulq %[inv], %%rdx\n\t"
            "xorl %k[hi], %k[hi]\n\t"
            "mulxq %[m0], %[tmp], %[hi]\n\t"
            "adcxq %[t0], %[tmp]\n\t"
            "mulxq %[m1], %[tmp], %[t0]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[hi], %[tmp]\n\t"
            "adoxq %[t1], %[tmp]\n\t"
            "adcxq %[t2], %[t0]\n\t"
            "adoxq %%rdx, %[t0]\n\t"
            "movl $0, %k[t2]\n\t"
            "adcxq %%rdx, %[t2]\n\t"
            "adoxq %%rdx, %[t2]\n\t"
            "movq 8(%[b]), %%rdx\n\t"
            "xorl %k[hi], %k[hi]\n\t"
            "mulxq %[a0], %[t1], %[hi]\n\t"
            "adoxq %[tmp], %[t1]\n\t"
            "mulxq %[a1], %[tmp], %[a0]\n\t"
            "adcxq %[hi], %[tmp]\n\t"
            "adoxq %[t0], %[tmp]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[t2], %[a0]\n\t"
            "adoxq %%rdx, %[a0]\n\t"
            "movl $0, %k[t0]\n\t"
            "adcxq %%rdx, %[t0]\n\t"
            "adoxq %%rdx, %[t0]\n\t"
            "movq %[t1], %%rdx\n\t"
            "imulq %[inv], %%rdx\n\t"
            "xorl %k[hi], %k[hi]\n\t"
            "mulxq %[m0], %[t2], %[hi]\n\t"
            "adcxq %[t1], %[t2]\n\t"
            "mulxq %[m1], %[t2], %[t1]\n\t"
            "movl $0, %%edx\n\t"
            "adcxq %[hi], %[t2]\n\t"
            "adoxq %[tmp], %[t2]\n\t"
            "adcxq %[a0], %[t1]\n\t"
            "adoxq %%rdx, %[t1]\n\t"
            "adcxq %%rdx, %[t0]\n\t"
            "adoxq %%rdx, %[t0]\n\t"
            "movq %[t2], %[a0]\n\t"
            "subq %[m0], %[a0]\n\t"
            "movq %[t1], %[a1]\n\t"
            "sbbq %[m1], %[a1]\n\t"
            "sbbq $0, %[t0]\n\t"
            "cmovbq %[t2], %[a0]\n\t"
            "cmovbq %[t1], %[a1]\n\t"
            : [a0] "+&r"(a0), [a1] "+&r"(a1), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [hi] "=&r"(hi),
              [tmp] "=&r"(tmp)
            : [b] "r"(b), [m0] "r"(m0), [m1] "r"(m1), [inv] "r"(inv),
              [b_mem] "m"(*reinterpret_cast<const limb(*)[2]>(b))
            : "rdx", "cc");
    }
}

// Leave Montgomery form for 2-limb input (a0, a1) < 2M -> canonical residue in [0, M).
[[gnu::always_inline]] inline void mont_from2_adx(limb &a0, limb &a1, limb m0, limb m1, limb inv) noexcept {
    limb hi, t0, t1, ct;
    asm(
        "movq %[a0], %%rdx\n\t"
        "imulq %[inv], %%rdx\n\t"
        "xorl %k[ct], %k[ct]\n\t"
        "mulxq %[m0], %[t0], %[hi]\n\t"
        "adcxq %[a0], %[t0]\n\t"
        "mulxq %[m1], %[t0], %[t1]\n\t"
        "movl $0, %%edx\n\t"
        "adcxq %[hi], %[t0]\n\t"
        "adoxq %[a1], %[t0]\n\t"
        "adcxq %%rdx, %[t1]\n\t"
        "adoxq %%rdx, %[t1]\n\t"
        "movq %[t0], %%rdx\n\t"
        "imulq %[inv], %%rdx\n\t"
        "xorl %k[hi], %k[hi]\n\t"
        "mulxq %[m0], %[a0], %[hi]\n\t"
        "adcxq %[t0], %[a0]\n\t"
        "mulxq %[m1], %[t0], %[a1]\n\t"
        "movl $0, %%edx\n\t"
        "adcxq %[hi], %[t0]\n\t"
        "adoxq %[t1], %[t0]\n\t"
        "adcxq %%rdx, %[a1]\n\t"
        "adoxq %%rdx, %[a1]\n\t"
        "movq %[t0], %[a0]\n\t"
        "subq %[m0], %[a0]\n\t"
        "movq %[a1], %[t1]\n\t"
        "sbbq %[m1], %[t1]\n\t"
        "cmovbq %[t0], %[a0]\n\t"
        "cmovncq %[t1], %[a1]\n\t"
        : [a0] "+&r"(a0), [a1] "+&r"(a1), [hi] "=&r"(hi), [t0] "=&r"(t0), [t1] "=&r"(t1), [ct] "=&r"(ct)
        : [m0] "r"(m0), [m1] "r"(m1), [inv] "r"(inv)
        : "rdx", "cc");
}

template <bool Lazy>
[[gnu::noinline]] static void pow_mont_2_core(limb &acc0, limb &acc1, const limb *e, size_t en, limb m0, limb m1,
                                              limb inv) noexcept {
    const size_t ebits = 64 * (en - 1) + size_t(64 - unsigned(__builtin_clzll(e[en - 1])));
    const unsigned w = ebits < 8 ? 1 : ebits < 24 ? 2 : ebits < 64 ? 3 : ebits < 192 ? 4 : 5;
    limb tbl[16][2];
    tbl[0][0] = acc0;
    tbl[0][1] = acc1;
    if (w > 1) {
        limb a2[2]{acc0, acc1};
        mont_sqr2_adx<Lazy>(a2[0], a2[1], m0, m1, inv);
        const unsigned num_odd = 1u << (w - 1);
        limb cur0 = acc0, cur1 = acc1;
        for (unsigned k = 1; k < num_odd; ++k) {
            mont_mul2_adx<Lazy>(cur0, cur1, a2, m0, m1, inv);
            tbl[k][0] = cur0;
            tbl[k][1] = cur1;
        }
    }

    auto get_bits = [&](size_t lo, unsigned len) noexcept -> unsigned {
        const size_t wi = lo >> 6;
        const unsigned sh = unsigned(lo & 63);
        uint64_t v = e[wi] >> sh;
        if (sh + len > 64 && wi + 1 < en) v |= e[wi + 1] << (64 - sh);
        return unsigned(v) & ((1u << len) - 1u);
    };

    ptrdiff_t i = ptrdiff_t(ebits) - 1;
    bool init_acc = false;
    while (i >= 0) {
        if (((e[size_t(i) >> 6] >> (size_t(i) & 63)) & 1ull) == 0) {
            mont_sqr2_adx<Lazy>(acc0, acc1, m0, m1, inv);
            --i;
            continue;
        }
        ptrdiff_t lo = i - ptrdiff_t(w) + 1;
        if (lo < 0) lo = 0;
        const unsigned raw_len = unsigned(i - lo + 1);
        const unsigned raw = get_bits(size_t(lo), raw_len);
        const unsigned tz = unsigned(__builtin_ctz(raw));
        const unsigned val = raw >> tz;
        const unsigned win_len = raw_len - tz;
        if (!init_acc) {
            const unsigned idx = val >> 1;
            acc0 = tbl[idx][0];
            acc1 = tbl[idx][1];
            init_acc = true;
        } else {
            for (unsigned s = 0; s < win_len; ++s) mont_sqr2_adx<Lazy>(acc0, acc1, m0, m1, inv);
            mont_mul2_adx<Lazy>(acc0, acc1, tbl[val >> 1], m0, m1, inv);
        }
        i = lo + ptrdiff_t(tz) - 1;
    }
}

}  // namespace

void mul_cios(limb *r, const limb *a, const limb *b, const limb *m, limb inv, size_t n) noexcept {
    switch (n) {
    case 1: mul1_inline(r, a, b, m, inv); return;
    case 2: sbn4_mont_mul_2(r, a, b, m, inv); return;
    case 3: sbn4_mont_mul_3(r, a, b, m, inv); return;
    case 4: sbn4_mont_mul_4(r, a, b, m, inv); return;
    case 5: sbn4_mont_mul_5(r, a, b, m, inv); return;
    case 6: sbn4_mont_mul_6(r, a, b, m, inv); return;
    case 7: sbn4_mont_mul_7(r, a, b, m, inv); return;
    case 8: sbn4_mont_mul_8(r, a, b, m, inv); return;
    case 9: sbn4_mont_mul_9(r, a, b, m, inv); return;
    case 10: sbn4_mont_mul_10(r, a, b, m, inv); return;
    case 11: sbn4_mont_mul_11(r, a, b, m, inv); return;
    case 12: sbn4_mont_mul_12(r, a, b, m, inv); return;
    case 13:
    case 14:
    case 15:
    case 16: mul_u52_redc_13_16(r, a, b, m, inv, n); return;
    default: SBN4_INVARIANT(false, "mul_cios: n in [1, 16]");
    }
}

void sqr_mont(limb *r, const limb *a, const limb *m, limb inv, size_t n) noexcept {
    switch (n) {
    case 1: mul1_inline(r, a, a, m, inv); return;
    case 2: sbn4_mont_sqr_2(r, a, m, inv); return;
    case 3: sbn4_mont_sqr_3(r, a, m, inv); return;
    case 4: sbn4_mont_sqr_4(r, a, m, inv); return;
    default: sqr_redc_5_16(r, a, m, inv, n); return;
    }
}

void redc(limb *r, limb *t, const limb *m, limb inv, size_t n) noexcept {
    switch (n) {
    case 1: redc1_inline(r, t, m, inv); return;
    case 2: sbn4_mont_redc_2(r, t, m, inv); return;
    case 3: sbn4_mont_redc_3(r, t, m, inv); return;
    case 4: sbn4_mont_redc_4(r, t, m, inv); return;
    case 5: sbn4_mont_redc_5(r, t, m, inv); return;
    case 6: sbn4_mont_redc_6(r, t, m, inv); return;
    case 7: sbn4_mont_redc_7(r, t, m, inv); return;
    case 8: sbn4_mont_redc_8(r, t, m, inv); return;
    case 9: sbn4_mont_redc_9(r, t, m, inv); return;
    case 10: sbn4_mont_redc_10(r, t, m, inv); return;
    case 11: sbn4_mont_redc_11(r, t, m, inv); return;
    case 12: sbn4_mont_redc_12(r, t, m, inv); return;
    case 13: sbn4_mont_redc_13(r, t, m, inv); return;
    case 14: sbn4_mont_redc_14(r, t, m, inv); return;
    case 15: sbn4_mont_redc_15(r, t, m, inv); return;
    case 16: sbn4_mont_redc_16(r, t, m, inv); return;
    default: SBN4_INVARIANT(false, "redc: n in [1, 16]");
    }
}

void pow_mont_2(limb *r, const limb *a_mont, const limb *e, size_t en, const limb *m, limb inv) noexcept {
    const limb m0 = m[0], m1 = m[1];
    limb acc0 = a_mont[0], acc1 = a_mont[1];
    if (m1 < (limb(1) << 62)) {
        pow_mont_2_core<true>(acc0, acc1, e, en, m0, m1, inv);
        const u128 A = (u128(acc1) << 64) | acc0;
        const u128 M = (u128(m1) << 64) | m0;
        if (A >= M) {
            const u128 D = A - M;
            acc0 = limb(D);
            acc1 = limb(D >> 64);
        }
    } else {
        pow_mont_2_core<false>(acc0, acc1, e, en, m0, m1, inv);
    }
    r[0] = acc0;
    r[1] = acc1;
}

void powmod_2(limb *r, size_t &rn, const limb *a0, size_t a0n, const limb *e, size_t en, const limb *m) noexcept {
    const limb m0 = m[0], m1 = m[1];
    while (en > 0 && e[en - 1] == 0) --en;
    if (en == 0) {
        r[0] = 1;
        rn = 1;
        return;
    }
    const limb a_lo = a0n > 0 ? a0[0] : 0;
    const limb a_hi = a0n > 1 ? a0[1] : 0;
    if ((a_lo | a_hi) == 0) {
        rn = 0;
        return;
    }
    if (a_hi == 0 && a_lo == 1) {
        r[0] = 1;
        rn = 1;
        return;
    }

    const limb inv = limb(0) - core::binvert_limb(m0);
    // Compute a_mont = (a * 2^128) mod M directly via 2 div_3by2 steps (avoids __umodti3 and 7-sqr r2).
    const unsigned lz = unsigned(__builtin_clzll(m1));
    const limb d1 = lz ? ((m1 << lz) | (m0 >> (64 - lz))) : m1;
    const limb d0 = m0 << lz;
    const limb v = core::divword::reciprocal_3by2(d1, d0);
    limb r1 = lz ? ((a_hi << lz) | (a_lo >> (64 - lz))) : a_hi;
    limb r0 = a_lo << lz;
    (void)core::divword::div_3by2(r1, r0, r1, r0, 0, d1, d0, v);
    (void)core::divword::div_3by2(r1, r0, r1, r0, 0, d1, d0, v);
    limb acc0 = lz ? ((r0 >> lz) | (r1 << (64 - lz))) : r0;
    limb acc1 = r1 >> lz;

    if (m1 < (limb(1) << 62)) pow_mont_2_core<true>(acc0, acc1, e, en, m0, m1, inv);
    else pow_mont_2_core<false>(acc0, acc1, e, en, m0, m1, inv);
    mont_from2_adx(acc0, acc1, m0, m1, inv);

    if (acc1) {
        r[0] = acc0;
        r[1] = acc1;
        rn = 2;
    } else if (acc0) {
        r[0] = acc0;
        rn = 1;
    } else {
        rn = 0;
    }
}

}  // namespace sbn4::core::mont::kernel
