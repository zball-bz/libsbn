// SPDX-License-Identifier: LGPL-3.0-or-later
// The small GCD and Jacobi symbol (core/gcd/small.hpp), libsbn v3's (src/kernels/x86v4ifma/gcd_small.cpp,
// gcd_small_core.hpp, jacobi_small.cpp) on v4's word kernels.
#include "core/gcd/small.hpp"
#include "common/check.hpp"
#include "core/div_word.hpp"
#include "core/gcd/odd.hpp"
#include "core/gcd/rows.hpp"
#include "core/word.hpp"
#include "common/algo.hpp"
#include <cstring>
#include <immintrin.h>

namespace sbn4::core::gcd {

namespace {

namespace dw = core::divword;

size_t norm(const limb *a, size_t n) noexcept {
    while (n && !a[n - 1])
        --n;
    return n;
}

unsigned zeros128(u128 a) noexcept {
    return limb(a) ? unsigned(__builtin_ctzll(limb(a))) : 64 + unsigned(__builtin_ctzll(limb(a >> 64)));
}

u128 wide(const limb *a, size_t n) noexcept { return n ? u128(a[0]) | (n > 1 ? u128(a[1]) << 64 : 0) : 0; }

int compare(const limb *a, const limb *b, size_t n) noexcept {
    for (size_t i = n; i-- > 0;)
        if (a[i] != b[i])
            return a[i] > b[i] ? 1 : -1;
    return 0;
}

// The bits both a and b have zero at the bottom (a, b of n limbs, not both zero).
size_t shared_zeros(const limb *a, const limb *b, size_t n) noexcept {
    if (const limb v = a[0] | b[0])
        return unsigned(__builtin_ctzll(v));
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m512i v = _mm512_or_si512(_mm512_loadu_si512(a + j), _mm512_loadu_si512(b + j));
        if (const unsigned mask = _mm512_test_epi64_mask(v, v)) {
            j += unsigned(__builtin_ctz(mask));
            return 64 * j + unsigned(__builtin_ctzll(a[j] | b[j]));
        }
    }
    while (!(a[j] | b[j]))
        ++j;
    return 64 * j + unsigned(__builtin_ctzll(a[j] | b[j]));
}

// out = a >> bits (a nonzero of n limbs); the limbs returned.
size_t copy_shift(limb *out, const limb *a, size_t n, size_t bits) noexcept {
    const size_t skip = bits / 64;
    const unsigned s = bits % 64;
    a += skip;
    n -= skip;
    if (!s) {
        if (out != a)
            memmove(out, a, n * 8);
        return n;
    }
    for (size_t j = 0; j < n; ++j)
        out[j] = (a[j] >> s) | (j + 1 < n ? a[j + 1] << (64 - s) : 0);
    return n - unsigned(!out[n - 1]);
}

// out = a << shift (a of n limbs, a[n - 1] != 0 or n = 0); the limbs written.
size_t emit(limb *out, const limb *a, size_t n, size_t shift) noexcept {
    if (!n)
        return 0;
    const size_t lo = shift / 64;
    const unsigned s = shift % 64;
    memset(out, 0, lo * 8);
    limb c = 0;
    for (size_t j = 0; j < n; ++j) {
        const limb v = a[j];
        out[lo + j] = s ? (v << s) | c : v;
        c = s ? v >> (64 - s) : 0;
    }
    if (c)
        out[lo + n++] = c;
    return lo + n;
}

size_t emit2(limb *out, u128 g, size_t shift) noexcept {
    const limb v[2]{limb(g), limb(g >> 64)};
    return emit(out, v, 1 + bool(v[1]), shift);
}

limb lshift(limb *r, const limb *a, size_t n, unsigned s) noexcept {
    const limb out = a[n - 1] >> (64 - s);
    for (size_t j = n - 1; j > 0; --j)
        r[j] = (a[j] << s) | (a[j - 1] >> (64 - s));
    r[0] = a[0] << s;
    return out;
}

void rshift(limb *r, const limb *a, size_t n, unsigned s) noexcept {
    for (size_t j = 0; j + 1 < n; ++j)
        r[j] = (a[j] >> s) | (a[j + 1] << (64 - s));
    r[n - 1] = a[n - 1] >> s;
}

// a mod d (one word).
limb remainder_1(const limb *a, size_t n, limb d) noexcept {
    if (d == 1)
        return 0;
    const unsigned s = unsigned(__builtin_clzll(d));
    const limb D = d << s, v = dw::reciprocal_2by1(D);
    limb r = s ? a[n - 1] >> (64 - s) : 0;
    for (size_t j = n; j-- > 0;) {
        const limb lo = s ? (a[j] << s) | (j ? a[j - 1] >> (64 - s) : 0) : a[j];
        dw::div_2by1(r, r, lo, D, v);
    }
    return r >> s;
}

// a mod d (two words, d[1] != 0).
u128 remainder_2(const limb *a, size_t n, const limb *d) noexcept {
    const unsigned s = unsigned(__builtin_clzll(d[1]));
    const limb dh = s ? (d[1] << s) | (d[0] >> (64 - s)) : d[1], dl = d[0] << s;
    const limb v = dw::reciprocal_3by2(dh, dl);
    limb rh = 0, rl = s ? a[n - 1] >> (64 - s) : 0;
    for (size_t j = n; j-- > 0;) {
        const limb lo = s ? (a[j] << s) | (j ? a[j - 1] >> (64 - s) : 0) : a[j];
        dw::div_3by2(rh, rl, rh, rl, lo, dh, dl, v);
    }
    return ((u128(rh) << 64) | rl) >> s;
}

// gcd(a, d) for a long a and one word d.
limb gcd_word_operand(const limb *a, size_t n, limb d) noexcept {
    const unsigned z = unsigned(__builtin_ctzll(d)),
                   common = a[0] ? sbn4::algo::min(z, unsigned(__builtin_ctzll(a[0]))) : z;
    d >>= z;
    return gcd_1(d, odd_residue(a, n, d)) << common;
}

// a <- a mod b in place (an >= bn >= 3, b[bn - 1] != 0; a has room for an + 1 limbs; b is shifted and restored): the
// normalized schoolbook with the quotient limbs discarded (Capture: the lowest one into *q0, for the Jacobi state).
// The limbs of the remainder returned.
template <bool Capture = false>
size_t remainder(limb *a, size_t an, limb *b, size_t bn, limb *q0 = nullptr) noexcept {
    if constexpr (Capture)
        *q0 = 0;
    if (an < bn)
        return an;
    const unsigned s = unsigned(__builtin_clzll(b[bn - 1]));
    if (s) {
        const limb c = lshift(a, a, an, s);
        a[an] = c;
        an += bool(c);
        lshift(b, b, bn, s);
    }
    a[an] = 0;
    const limb v = dw::reciprocal_3by2(b[bn - 1], b[bn - 2]);
    // Each quotient limb's 3/2 estimate is at most two above; the add-back restores the exact residue.
    for (size_t pos = an - bn + 1; pos-- > 0;) {
        limb q = ~limb(0);
        if (a[pos + bn] != b[bn - 1] || a[pos + bn - 1] != b[bn - 2]) {
            limb r1, r0;
            q = dw::div_3by2(r1, r0, a[pos + bn], a[pos + bn - 1], a[pos + bn - 2], b[bn - 1], b[bn - 2], v);
        }
        const limb cy = core::submul_1(a + pos, b, bn, q);
        unsigned neg = a[pos + bn] < cy;
        a[pos + bn] -= cy;
        unsigned fixes = 0;
        while (neg) {
            SBN4_INVARIANT(++fixes <= 2, "gcd remainder: at most two add-backs");
            const limb c = core::add_n(a + pos, a + pos, b, bn), old = a[pos + bn];
            a[pos + bn] += c;
            neg -= unsigned(a[pos + bn] < old);
        }
        if constexpr (Capture)
            if (!pos)
                *q0 = q - fixes;
        SBN4_INVARIANT(!a[pos + bn], "gcd remainder: the window's top limb cancels");
    }
    if (s) {
        rshift(a, a, bn, s);
        rshift(b, b, bn, s);
    }
    return norm(a, bn);
}

size_t finish_short(limb *out, const limb *a, size_t an, const limb *b, size_t bn, size_t common) noexcept {
    if (!bn)
        return emit(out, a, an, common);
    if (an <= 2)
        return emit2(out, gcd_2(wide(a, an), wide(b, bn)), common);
    if (bn == 1) {
        const limb g = gcd_word_operand(a, an, b[0]);
        return emit(out, &g, 1, common);
    }
    return emit2(out, gcd_2(wide(b, 2), remainder_2(a, an, b)), common);
}

// The two top words of rows a, b of n >= 3 limbs, shifted together to normalize the larger.
void heads(const limb *a, const limb *b, size_t n, limb &ah, limb &al, limb &bh, limb &bl) noexcept {
    const unsigned sh = unsigned(__builtin_clzll(a[n - 1] | b[n - 1]));
    auto top = [&](const limb *x, size_t j) { return sh ? (x[j] << sh) | (x[j - 1] >> (64 - sh)) : x[j]; };
    ah = top(a, n - 1);
    al = top(a, n - 2);
    bh = top(b, n - 1);
    bl = top(b, n - 2);
}

// The persistent radix-2^52 digits.
constexpr limb mask52 = (limb(1) << 52) - 1;

limb read52(const limb *a, size_t n, size_t bit) noexcept {
    const size_t j = bit / 52;
    const unsigned s = bit % 52;
    limb v = j < n ? a[j] >> s : 0;
    if (j + 1 < n)
        v |= a[j + 1] << (52 - s);
    if (s > 40 && j + 2 < n)
        v |= a[j + 2] << (104 - s);
    return v;
}

// words limbs -> digits in place (from the top); the digits returned.
size_t expand52(limb *a, size_t words) noexcept {
    const size_t n = (64 * words + 51) / 52;
    for (size_t i = n; i-- > 0;) {
        const size_t bit = 52 * i, j = bit / 64;
        const unsigned s = bit % 64;
        a[i] = ((a[j] >> s) | (s && j + 1 < words ? a[j + 1] << (64 - s) : 0)) & mask52;
    }
    return norm(a, n);
}

size_t compact52(limb *a, size_t n) noexcept {
    const size_t words = (52 * n + 63) / 64;
    for (size_t i = 0; i < words; ++i)
        a[i] = read52(a, n, 64 * i);
    return norm(a, words);
}

size_t emit52(limb *out, const limb *a, size_t n, size_t shift) noexcept {
    if (!n)
        return 0;
    const size_t bits = 52 * (n - 1) + 64 - unsigned(__builtin_clzll(a[n - 1]));
    const size_t words = (bits + 63) / 64, offset = shift / 64;
    const unsigned s = shift % 64;
    memset(out, 0, offset * 8);
    limb carry = 0;
    for (size_t j = 0; j < words; ++j) {
        const limb v = read52(a, n, 64 * j);
        out[offset + j] = s ? (v << s) | carry : v;
        carry = s ? v >> (64 - s) : 0;
    }
    size_t used = offset + words;
    if (carry)
        out[used++] = carry;
    return norm(out, used);
}

size_t persistent_room(size_t n) noexcept { return (((64 * (n + 1) + 51) / 52) + 7) & ~size_t(7); }
size_t word_room(size_t n) noexcept { return (n + 9) & ~size_t(7); }

size_t gcd52(limb *out, const limb *aa, size_t an, const limb *bb, size_t bn, limb *work) noexcept {
    const size_t cap = persistent_room(sbn4::algo::max(an, bn));
    limb *a = work, *b = a + cap;
    const size_t common = shared_zeros(aa, bb, sbn4::algo::min(an, bn));
    an = copy_shift(a, aa, an, common);
    bn = copy_shift(b, bb, bn, common);
    size_t n = sbn4::algo::max(an, bn);
    memset(a + an, 0, (n - an + 1) * 8);
    memset(b + bn, 0, (n - bn + 1) * 8);
    // The conversion waits for a productive wide head: near-equal or unbalanced operands may collapse first.
    for (;;) {
        if (an < bn) {
            std::swap(a, b);
            std::swap(an, bn);
        }
        if (!bn)
            return emit(out, a, an, common);
        if (bn <= 2)
            return finish_short(out, a, an, b, bn, common);
        word_matrix m;
        limb ah, al, bh, bl;
        heads(a, b, n, ah, al, bh, bl);
        const bool wide = n >= rows_persistent_from;
        if (wide ? head_matrix<44>(ah, al, bh, bl, &m) : head_matrix<33>(ah, al, bh, bl, &m)) {
            if (wide) {
                an = expand52(a, an);
                bn = expand52(b, bn);
                n = sbn4::algo::max(an, bn);
                memset(a + an, 0, (n - an) * 8);
                memset(b + bn, 0, (n - bn) * 8);
                n = rows_reduce52(a, b, n, m);
                break;
            }
            n = rows_reduce(a, b, n, m, small_split(n));
            an = norm(a, n);
            bn = norm(b, n);
            n = sbn4::algo::max(an, bn);
            continue;
        }
        const int cmp = compare(a, b, n);
        if (!cmp)
            return emit(out, a, n, common);
        if (cmp < 0)
            std::swap(a, b);
        core::sub_n(a, a, b, n);
        an = norm(a, n);
        bn = norm(b, n);
        if (!an)
            return emit(out, b, bn, common);
        if (an < bn) {
            std::swap(a, b);
            std::swap(an, bn);
        }
        if (bn <= 2)
            return finish_short(out, a, an, b, bn, common);
        an = remainder(a, an, b, bn);
        if (!an)
            return emit(out, b, bn, common);
        n = sbn4::algo::max(an, bn);
        memset(a + an, 0, (n - an + 1) * 8);
        memset(b + bn, 0, (n - bn + 1) * 8);
    }
    for (;;) {
        const size_t bits = 52 * (n - 1) + 64 - unsigned(__builtin_clzll(a[n - 1] | b[n - 1]));
        if (bits <= 128) {
            const u128 av = u128(read52(a, n, 0)) | (u128(read52(a, n, 64)) << 64),
                       bv = u128(read52(b, n, 0)) | (u128(read52(b, n, 64)) << 64);
            return emit2(out, gcd_2(av, bv), common);
        }
        word_matrix m;
        if (head_matrix<44>(read52(a, n, bits - 64), read52(a, n, bits - 128), read52(b, n, bits - 64),
                            read52(b, n, bits - 128), &m)) {
            n = rows_reduce52(a, b, n, m);
            continue;
        }
        const int cmp = compare(a, b, n);
        if (!cmp)
            return emit52(out, a, n, common);
        if (cmp < 0)
            std::swap(a, b);
        int64_t borrow = 0;
        for (size_t j = 0; j < n; ++j) {
            const int64_t d = int64_t(a[j]) - int64_t(b[j]) - borrow;
            a[j] = limb(d) & mask52;
            borrow = d < 0;
        }
        SBN4_INVARIANT(!borrow, "gcd small: the larger u52 row minus the smaller");
        an = norm(a, n);
        bn = norm(b, n);
        if (!an)
            return emit52(out, b, bn, common);
        if (an < bn) {
            std::swap(a, b);
            std::swap(an, bn);
        }
        an = compact52(a, an);
        bn = compact52(b, bn);
        if (bn <= 2)
            return finish_short(out, a, an, b, bn, common);
        an = remainder(a, an, b, bn);
        if (!an)
            return emit(out, b, bn, common);
        an = expand52(a, an);
        bn = expand52(b, bn);
        n = sbn4::algo::max(an, bn);
        memset(a + an, 0, (n - an) * 8);
        memset(b + bn, 0, (n - bn) * 8);
    }
}

// The Jacobi symbol's short cases: one operand of at most two limbs.
u128 residue(const limb *a, size_t n, const limb *d, size_t dn) noexcept {
    if (!n)
        return 0;
    if (dn == 1)
        return remainder_1(a, n, d[0]);
    return remainder_2(a, n, d);
}

// (a/d), d odd of one or two limbs, a any.
int reduced_symbol(const limb *a, size_t n, const limb *d, size_t dn) noexcept {
    if (dn == 1) {
        if (d[0] == 1)
            return 1;
        // c = -a B^(-k) mod d: B is a square mod d, so only (-1/d) changes the symbol.
        const limb c = odd_residue(a, n, d[0]);
        return (d[0] & 2 ? -1 : 1) * jacobi_word(c, d[0]);
    }
    return jacobi_2(residue(a, n, d, dn), wide(d, dn));
}

// (a/b), b odd, one of them at most two limbs.
int short_symbol(const limb *a, size_t an, const limb *b, size_t bn) noexcept {
    if (bn == 1 && b[0] == 1)
        return 1;
    if (!an)
        return 0;
    if (bn <= 2)
        return an <= 2 ? jacobi_2(wide(a, an), wide(b, bn)) : reduced_symbol(a, an, b, bn);
    // a short, b long: a's twos, then reciprocity to (b/a').
    u128 av = wide(a, an);
    const unsigned t = zeros128(av);
    unsigned e = (t * unsigned((b[0] >> 1) ^ (b[0] >> 2))) & 1;
    av >>= t;
    if (av == 1)
        return 1 - 2 * int(e);
    e ^= unsigned((limb(av) & b[0]) >> 1) & 1;
    const limb d[2]{limb(av), limb(av >> 64)};
    return (1 - 2 * int(e)) * reduced_symbol(b, bn, d, 1 + bool(d[1]));
}

int short_state(const limb *a, size_t an, const limb *b, size_t bn, jacobi_state s) noexcept {
    return s.sign() * (s.numerator_is_a() ? short_symbol(a, an, b, bn) : short_symbol(b, bn, a, an));
}

}  // namespace

u128 gcd_2(u128 a, u128 b) noexcept {
    if (!a || !b)
        return a | b;
    const unsigned s = zeros128(a | b);
    a >>= zeros128(a);
    b >>= zeros128(b);
    // One full-precision head batch, then binary: short or nearly equal heads do not repay the head's setup.
    const limb ah = limb(a >> 64), bh = limb(b >> 64);
    if ((ah >> 32) && (bh >> 32) && (ah > bh ? ah - bh : bh - ah) >= 2) {
        word_matrix m;
        if (head_matrix<33>(ah, limb(a), bh, limb(b), &m)) {
            // The reduced values are nonnegative and below 2^128: the wrapped low products give them exactly.
            const u128 x = a * m.u[1][1] - b * m.u[0][1], y = b * m.u[0][0] - a * m.u[1][0];
            if (!x || !y)
                return (x | y) << s;
            a = x >> zeros128(x);
            b = y >> zeros128(y);
        }
    }
    while (a != b) {
        if (!(a >> 64) && !(b >> 64))
            return u128(gcd_1(limb(a), limb(b))) << s;
        const u128 d = a - b;
        const unsigned z = zeros128(d);
        const bool less = a < b;
        const u128 lo = less ? a : b;
        a = (less ? u128(0) - d : d) >> z;
        b = lo;
    }
    return a << s;
}

size_t small_work(size_t an, size_t bn) noexcept {
    const size_t n = sbn4::algo::max(an, bn);
    if (n <= 2 || sbn4::algo::min(an, bn) <= 2)
        return 0;
    return 2 * (n >= rows_persistent_from ? persistent_room(n) : word_room(n));
}

size_t gcd_small(limb *out, const limb *aa, size_t an, const limb *bb, size_t bn, limb *work) noexcept {
    SBN4_REQUIRE((an <= small_max && bn <= small_max) || sbn4::algo::min(an, bn) <= 2,
                 "gcd_small: operands of at most small_max limbs, or one of at most two");
    an = norm(aa, an);
    bn = norm(bb, bn);
    if (!an || !bn) {
        const limb *v = an ? aa : bb;
        const size_t vn = an | bn;
        if (vn)
            memcpy(out, v, vn * 8);
        return vn;
    }
    if (an == 1 && bn == 1) {
        out[0] = gcd_1(aa[0], bb[0]);
        return 1;
    }
    if (sbn4::algo::min(an, bn) == 1) {
        out[0] = gcd_word_operand(an == 1 ? bb : aa, an == 1 ? bn : an, an == 1 ? aa[0] : bb[0]);
        return 1;
    }
    if (an == bn && aa[an - 1] == bb[bn - 1] && !memcmp(aa, bb, an * 8)) {
        memcpy(out, aa, an * 8);
        return an;
    }
    if (sbn4::algo::max(an, bn) <= 2)
        return emit2(out, gcd_2(wide(aa, an), wide(bb, bn)), 0);
    if (sbn4::algo::min(an, bn) == 2) {
        const limb *d = an == 2 ? aa : bb;
        return emit2(out, gcd_2(wide(d, 2), remainder_2(an == 2 ? bb : aa, an == 2 ? bn : an, d)), 0);
    }
    if (sbn4::algo::max(an, bn) >= rows_persistent_from)
        return gcd52(out, aa, an, bb, bn, work);
    const size_t cap = word_room(sbn4::algo::max(an, bn));
    limb *a = work, *b = a + cap;
    const size_t common = shared_zeros(aa, bb, sbn4::algo::min(an, bn));
    an = copy_shift(a, aa, an, common);
    bn = copy_shift(b, bb, bn, common);
    size_t n = sbn4::algo::max(an, bn);
    memset(a + an, 0, (n - an + 1) * 8);
    memset(b + bn, 0, (n - bn + 1) * 8);
    while (n > 2) {
        word_matrix m;
        limb ah, al, bh, bl;
        heads(a, b, n, ah, al, bh, bl);
        if (head_matrix<33>(ah, al, bh, bl, &m)) {
            n = rows_reduce(a, b, n, m, small_split(n));
            while (n && !(a[n - 1] | b[n - 1]))
                --n;
            continue;
        }
        const int cmp = compare(a, b, n);
        if (!cmp)
            return emit(out, a, n, common);
        if (cmp < 0)
            std::swap(a, b);
        core::sub_n(a, a, b, n);
        an = norm(a, n);
        bn = norm(b, n);
        if (!an)
            return emit(out, b, bn, common);
        if (an < bn) {
            std::swap(a, b);
            std::swap(an, bn);
        }
        if (bn <= 2)
            return finish_short(out, a, an, b, bn, common);
        an = remainder(a, an, b, bn);
        if (!an)
            return emit(out, b, bn, common);
        n = sbn4::algo::max(an, bn);
        memset(a + an, 0, (n - an + 1) * 8);
        memset(b + bn, 0, (n - bn + 1) * 8);
    }
    return emit2(out, gcd_2(wide(a, n), wide(b, n)), common);
}

int jacobi_small(const limb *aa, size_t an, const limb *bb, size_t bn, limb *work, jacobi_state state) noexcept {
    SBN4_REQUIRE((an <= small_max && bn <= small_max) || sbn4::algo::min(an, bn) <= 2,
                 "jacobi_small: operands of at most small_max limbs, or one of at most two");
    an = norm(aa, an);
    bn = norm(bb, bn);
    if (sbn4::algo::min(an, bn) <= 2)
        return short_state(aa, an, bb, bn, state);
    const size_t cap = small_work(an, bn) / 2;
    limb *a = work, *b = a + cap;
    memcpy(a, aa, an * 8);
    memcpy(b, bb, bn * 8);
    bool packed = false;
    for (;;) {
        size_t n = sbn4::algo::max(an, bn);
        memset(a + an, 0, (n - an + 1) * 8);
        memset(b + bn, 0, (n - bn + 1) * 8);
        if (!packed && sbn4::algo::min(an, bn) <= 2)
            return short_state(a, an, b, bn, state);
        size_t bits = 0;
        if (packed) {
            bits = 52 * (n - 1) + 64 - unsigned(__builtin_clzll(a[n - 1] | b[n - 1]));
            if (bits <= 128) {
                limb x[2]{read52(a, n, 0), read52(a, n, 64)}, y[2]{read52(b, n, 0), read52(b, n, 64)};
                return short_state(x, norm(x, 2), y, norm(y, 2), state);
            }
        }
        word_matrix m;
        bool got;
        const bool convert = !packed && n >= rows_persistent_from;
        const jacobi_observer observe{&state};
        if (packed) {
            got = head_matrix<44>(read52(a, n, bits - 64), read52(a, n, bits - 128), read52(b, n, bits - 64),
                                  read52(b, n, bits - 128), &m, observe);
        } else {
            limb ah, al, bh, bl;
            heads(a, b, n, ah, al, bh, bl);
            got = convert ? head_matrix<44>(ah, al, bh, bl, &m, observe) : head_matrix<33>(ah, al, bh, bl, &m, observe);
        }
        if (got) {
            if (convert) {
                an = expand52(a, an);
                bn = expand52(b, bn);
                n = sbn4::algo::max(an, bn);
                memset(a + an, 0, (n - an) * 8);
                memset(b + bn, 0, (n - bn) * 8);
                packed = true;
            }
            n = packed ? rows_reduce52(a, b, n, m) : rows_reduce(a, b, n, m, small_split(n));
            an = norm(a, n);
            bn = norm(b, n);
            continue;
        }
        if (packed) {
            an = compact52(a, an);
            bn = compact52(b, bn);
            packed = false;
            n = sbn4::algo::max(an, bn);
            memset(a + an, 0, (n - an + 1) * 8);
            memset(b + bn, 0, (n - bn + 1) * 8);
            if (sbn4::algo::min(an, bn) <= 2)
                return short_state(a, an, b, bn, state);
        }
        const int cmp = compare(a, b, n);
        if (!cmp)
            return 0;
        limb *large = cmp > 0 ? a : b, *small = cmp > 0 ? b : a;
        size_t &ln = cmp > 0 ? an : bn, &sn = cmp > 0 ? bn : an;
        core::sub_n(large, large, small, n);
        ln = norm(large, n);
        state(cmp > 0 ? 1 : 0, 1);
        if (sbn4::algo::min(an, bn) <= 2)
            return short_state(a, an, b, bn, state);
        if (ln >= sn) {
            limb q;
            ln = remainder<true>(large, ln, small, sn, &q);
            state(cmp > 0 ? 1 : 0, q);
        }
    }
}

}  // namespace sbn4::core::gcd
