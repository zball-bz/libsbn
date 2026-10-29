// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix conversion of dyadic numbers (plan/radix.hpp, docs/design/radix.md sections 1 and 7).
#include "plan/radix.hpp"
#include "plan/radix_parse.hpp"
#include <algorithm>
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
namespace cr = core::radix;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }
constexpr uint64_t max_limbs = uint64_t(1) << 28, max_exponent = uint64_t(1) << 46, max_digits = uint64_t(1) << 36;
constexpr uint64_t round64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }

status limit(uint32_t id) noexcept { return {code::unsupported, subject::size_limit, id, 0, 0}; }

// The parts of a format shape. The integer part floor(X) has li limbs (int_bits bits): M itself when exponent is 0 or
// a whole number of limbs below 0 (int_view), else a shifted copy. The fraction frac(X) = y / B^yn, y = (M mod 2^fb) <<
// pad: M's low yn limbs when pad is 0 and fb <= 64 limbs (frac_view), else a copy; when y's top root limbs are all zero
// (zero_fraction) every fraction digit is 0.
struct format_parts {
    cr::base_info b;
    bool bits;                    // a power of two: the bit codecs
    uint64_t int_bits, fb;
    size_t li;
    bool int_view;
    uint64_t D;                   // the fraction digits returned at most
    size_t yn;
    unsigned pad;
    bool frac_view, zero_fraction;
};

bool parts_of(const format_shape &s, format_parts &p) noexcept {
    p = {};
    if (!cr::base_info_of(s.base, p.b) || !s.limbs || s.limbs > max_limbs) return false;
    if (uint64_t(s.exponent < 0 ? -s.exponent : s.exponent) > max_exponent || s.fraction_digits > max_digits) return false;
    if (s.mode == radix_mode::enclosed && s.exponent > 0) return false;
    p.bits = p.b.odd == 1;
    const int64_t width = int64_t(64) * int64_t(s.limbs) + s.exponent;
    p.int_bits = width > 0 ? uint64_t(width) : 0;
    p.fb = s.exponent < 0 ? uint64_t(-s.exponent) : 0;
    p.li = cr::limbs_for_bits(p.int_bits);
    p.int_view = s.exponent == 0 || (s.exponent < 0 && p.fb % 64 == 0);
    p.D = s.fraction_digits;
    if (s.mode == radix_mode::enclosed) {   // 2^-fb b^(D + 8) < 1/4 (bit codecs: 2^-fb b^D <= 1)
        uint64_t cap = 0;
        if (p.bits) {
            cap = p.fb / p.b.twos;
        } else if (p.fb > 2) {
            const uint64_t d = cr::fraction_digit_capacity(p.fb - 2, s.base);
            cap = d > cr::word_digits ? d - cr::word_digits : 0;
        }
        p.D = std::min(p.D, cap);
    }
    if (!p.bits && p.D && p.fb) {
        p.yn = size_t((p.fb + 63) / 64);
        p.pad = unsigned(64 * p.yn - p.fb);
        p.frac_view = !p.pad && p.fb <= 64 * s.limbs;
        const size_t ny = std::min<size_t>(p.yn, s.limbs + 1), L = cr::node_limbs(p.b, radix_fragments(p.D));
        p.zero_fraction = p.yn - ny >= L;
    }
    return true;
}

format_layout layout_of(const format_shape &s, const format_parts &p) noexcept {
    format_layout l;
    if (p.int_bits)
        l.integer_digits = p.bits ? round64((p.int_bits + p.b.twos - 1) / p.b.twos) : 64 * radix_int_fragments(s.base, p.li);
    l.fraction_digits = p.D;
    l.bytes = l.integer_digits + round64(p.D);
    return l;
}

uint64_t format_frame(const format_shape &s, const format_parts &p, const mul_rule &rule) noexcept {
    if (p.bits) return 0;
    uint64_t need = 0;
    if (p.int_bits) need = (p.int_view ? 0 : limbs_bytes(p.li)) + radix_format_int_bytes(s.base, p.li, rule);
    if (p.D && p.fb && !p.zero_fraction)
        need = std::max(need, (p.frac_view ? 0 : limbs_bytes(p.yn)) + radix_format_fraction_bytes(s.base, p.D, p.yn, rule));
    return need;
}

// r[0 .. n) = the limbs of M 2^-k from limb 0 (k >= 0; zero beyond M).
void shift_down(limb *r, size_t n, const limb *m, size_t mn, uint64_t k) noexcept {
    const size_t off = size_t(k / 64);
    const unsigned s = unsigned(k % 64);
    for (size_t i = 0; i < n; ++i) {
        const size_t j = i + off;
        const limb lo = j < mn ? m[j] : 0, hi = s && j + 1 < mn ? m[j + 1] : 0;
        r[i] = s ? lo >> s | hi << (64 - s) : lo;
    }
}
// r[0 .. n) = the limbs of M 2^k (k >= 0; truncated at n limbs).
void shift_up(limb *r, size_t n, const limb *m, size_t mn, uint64_t k) noexcept {
    const size_t off = size_t(k / 64);
    const unsigned s = unsigned(k % 64);
    for (size_t i = 0; i < n; ++i) {
        const limb lo = i >= off && i - off < mn ? m[i - off] : 0;
        const limb below = s && i >= off + 1 && i - off - 1 < mn ? m[i - off - 1] : 0;
        r[i] = s ? lo << s | below >> (64 - s) : lo;
    }
}

}  // namespace

format_layout format_layout_of(const format_shape &s) noexcept {
    format_parts p;
    return parts_of(s, p) ? layout_of(s, p) : format_layout{};
}

size_t parse_limbs_of(const parse_shape &s) noexcept {
    cr::base_info b;
    if (!cr::base_info_of(s.base, b)) return 0;
    if (b.odd == 1) return std::max<size_t>(1, cr::limbs_for_bits(b.twos * s.integer_digits + s.bits));
    return radix_parse_fraction_limbs(s.base, s.integer_digits, s.bits);
}

status format_query(const format_shape &s, const uint8_t *alphabet, const mul_limits &limits, format_plan &plan,
                    const tuning &tu) noexcept {
    format_parts p;
    if (!parts_of(s, p)) {
        if (s.limbs > max_limbs) return limit(1);
        if (uint64_t(s.exponent < 0 ? -s.exponent : s.exponent) > max_exponent) return limit(2);
        if (s.fraction_digits > max_digits) return limit(3);
        return {code::unsupported, subject::none, 0, 0, 0};
    }
    format_plan q;
    std::memset(static_cast<void *>(&q), 0, sizeof q);
    if (!cr::digit_plan_init(q.digits, s.base, alphabet)) return {code::unsupported, subject::none, 0, 0, 0};
    q.shape = s;
    q.layout = layout_of(s, p);
    q.threads = std::max(1u, limits.threads);
    q.frame_bytes = format_frame(s, p, mul_rule{&tu, q.threads, false});
    if (limits.memory_bytes && q.frame_bytes > limits.memory_bytes)
        return {code::insufficient, subject::memory_bytes, 0, q.frame_bytes, limits.memory_bytes};
    plan = q;
    return ok_status();
}

format_result format_execute(const format_plan &plan, const exec &e, uint8_t *out, const limb *m, const tuning &tu) noexcept {
    const format_shape &s = plan.shape;
    const cr::DigitPlan &dp = plan.digits;
    format_parts p;
    (void)parts_of(s, p);
    const mul_rule rule{&tu, plan.threads, false};
    const uint64_t area = plan.layout.integer_digits;
    uint8_t *fraction = out + area;
    format_result r;
    r.fraction_digits = p.D;
    if (p.bits) {   // integer digit j holds M's bits from t (area - 1 - j) - exponent, fraction digit j from -exponent - t (j + 1)
        const unsigned t = p.b.twos;
        if (area) {
            cr::format_bits(out, size_t(area), m, size_t(s.limbs), t, int64_t(t) * int64_t(area - 1) - s.exponent, dp.encode);
            r.integer_first = cr::first_nonzero_digit(out, size_t(area), dp.encode[0]);
        }
        if (p.D) cr::format_bits(fraction, size_t(p.D), m, size_t(s.limbs), t, -s.exponent - int64_t(t), dp.encode);
        return r;
    }
    frame_scope scope(e.stack);
    if (area) {
        const limb *I = m + (s.exponent < 0 ? p.fb / 64 : 0);
        if (!p.int_view) {
            limb *c = e.stack.take<limb>(p.li);
            if (s.exponent > 0) shift_up(c, p.li, m, size_t(s.limbs), uint64_t(s.exponent));
            else shift_down(c, p.li, m, size_t(s.limbs), p.fb);
            I = c;
        }
        r.integer_first = radix_format_int(e, out, I, p.li, dp, rule);
    }
    if (!p.D) return r;
    if (!p.fb || p.zero_fraction) {   // frac(X) = 0, or below b^-(D + 8): every digit is 0, in either mode
        std::memset(fraction, dp.encode[0], size_t(p.D));
        return r;
    }
    const limb *y = m;
    if (!p.frac_view) {
        limb *c = e.stack.take<limb>(p.yn);
        shift_up(c, p.yn, m, size_t(s.limbs), p.pad);   // (M << pad) mod B^yn = (M mod 2^fb) << pad
        y = c;
    }
    r.fraction_digits = radix_format_fraction(e, fraction, y, p.yn, p.D, dp, rule, s.mode);
    return r;
}

status parse_query(const parse_shape &s, const uint8_t *alphabet, const mul_limits &limits, parse_plan &plan,
                   const tuning &tu) noexcept {
    cr::base_info b;
    if (!cr::base_info_of(s.base, b)) return {code::unsupported, subject::none, 0, 0, 0};
    if (s.integer_digits > max_digits || s.fraction_digits > max_digits) return limit(3);
    if (s.bits > max_exponent) return limit(2);
    parse_plan q;
    std::memset(static_cast<void *>(&q), 0, sizeof q);
    if (!cr::digit_plan_init(q.digits, s.base, alphabet)) return {code::unsupported, subject::none, 0, 0, 0};
    q.shape = s;
    q.limbs = parse_limbs_of(s);
    q.threads = std::max(1u, limits.threads);
    q.frame_bytes = b.odd == 1 || !(s.integer_digits + s.fraction_digits)
                        ? 0
                        : radix_parse_fraction_bytes(s.base, s.integer_digits, s.fraction_digits, s.bits,
                                                     mul_rule{&tu, q.threads, false});
    if (limits.memory_bytes && q.frame_bytes > limits.memory_bytes)
        return {code::insufficient, subject::memory_bytes, 0, q.frame_bytes, limits.memory_bytes};
    plan = q;
    return ok_status();
}

uint64_t parse_execute(const parse_plan &plan, const exec &e, limb *out, const uint8_t *digits, const tuning &tu) noexcept {
    const parse_shape &s = plan.shape;
    const cr::DigitPlan &dp = plan.digits;
    const uint64_t count = s.integer_digits + s.fraction_digits;
    if (!count) {
        std::memset(out, 0, size_t(plan.limbs) * sizeof(limb));
        return 0;
    }
    const unsigned base = s.base;
    if (!(base & (base - 1))) {   // digit j holds the bits [bits + t (integer_digits - 1 - j), + t) of M
        const unsigned t = unsigned(__builtin_ctz(base));
        const uint8_t *decode = dp.identity ? nullptr : dp.decode;
        const uint64_t bad = cr::validate_digits(digits, size_t(count), base, decode);
        if (bad != count) return bad;
        cr::parse_bits_range(out, size_t(plan.limbs), 0, size_t((plan.limbs + t - 1) / t), digits, size_t(count), t,
                             int64_t(s.bits) - int64_t(t) * int64_t(s.fraction_digits), decode);
        return count;
    }
    const mul_rule rule{&tu, plan.threads, false};
    if (radix_parse_fraction(e, out, digits, s.integer_digits, s.fraction_digits, s.bits, dp, rule)) return count;
    return radix_first_invalid(digits, count, dp);
}

status format_dyadic(const exec &e, uint8_t *out, format_result &r, const limb *m, const format_shape &s,
                     const uint8_t *alphabet, const tuning &tu) noexcept {
    format_plan plan;
    const uint64_t room = e.stack.room(1);
    const status st = format_query(s, alphabet, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, plan, tu);
    if (!st.ok()) return st;
    r = format_execute(plan, e, out, m, tu);
    return ok_status();
}

status parse_dyadic(const exec &e, limb *out, uint64_t &first_invalid, const uint8_t *digits, const parse_shape &s,
                    const uint8_t *alphabet, const tuning &tu) noexcept {
    parse_plan plan;
    const uint64_t room = e.stack.room(1);
    const status st = parse_query(s, alphabet, mul_limits{room ? room : 1, e.team.t ? e.team.width : 1u}, plan, tu);
    if (!st.ok()) return st;
    first_invalid = parse_execute(plan, e, out, digits, tu);
    return ok_status();
}

}  // namespace sbn4::plan
