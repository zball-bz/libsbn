// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix conversion of dyadic numbers (plan/radix.hpp, docs/design/radix.md sections 1 and 7).
#include "plan/radix.hpp"
#include "common/query_count.hpp"
#include "common/overlap.hpp"
#include "core/radix/decimal.hpp"
#include "core/radix/word_base.hpp"
#include "gen/entries.hpp"
#include "plan/radix_parse.hpp"
#include "plan/radix_small.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
namespace cr = core::radix;

constexpr uint64_t limbs_bytes(uint64_t n) noexcept { return n ? take_bytes(n * sizeof(limb)) : 0; }
constexpr uint64_t max_limbs = uint64_t(1) << 30, max_exponent = uint64_t(1) << 46, max_digits = uint64_t(1) << 36;
constexpr uint64_t round64(uint64_t n) noexcept { return (n + 63) & ~uint64_t(63); }

status limit(uint32_t id) noexcept { return {code::unsupported, subject::size_limit, id, 0, 0}; }

// e on at most `threads` ranks: the plan's (its frames are the forks' at that width), the first of e's team.
exec narrowed(const exec &e, unsigned threads) noexcept {
    return {e.stack, e.team.t && e.team.width > threads ? team_part(e.team, 0, threads) : e.team};
}

// The methods of a part (docs/design/radix.md section 6): the bit codecs (powers of two), the direct methods (no frame;
// decimal: core/radix/decimal.hpp's ASCII kernels, words: plan/radix_small.hpp) below the crossovers, else the trees.
// serial: core::radix::serial_fraction_emit (IFMA, radix 2^51, carries deferred), on the integer's root
// (radix_format_int_serial) or the fraction itself.
enum class method : uint8_t { none, bits, decimal, words, serial, tree };
// The crossovers (bench/runs/2026-10-29_radix/methods*.tsv, pinned 4.55 GHz, bases 3, 10, 36, 63): integers of one limb
// by core::radix::format_limb, decimal ASCII of 2..8 limbs by v3's kernel, by words to 20 limbs (decimal: 11, where the
// serial leaf's root is one product by gen::radix_recip10; methods5.tsv); EXACT fractions by
// decimal ASCII to 24 limbs, by words to 32 limbs while yn ceil(D / K) <= 11000 limb-word steps (D <= 2560); then the
// serial leaf while its work N rounds (N lanes of 51 bits, 8 ceil(64 n / 408); rounds ceil(D / q)) is at most 12000
// (about 80 limbs at D = 64 n log_b 2 in every base, since the small trees fill one leaf call: methods6.tsv), else
// the trees.
constexpr size_t int_decimal_limbs = 8, int_words_limbs = 20, int_words_limbs_decimal = 11, frac_decimal_limbs = 24,
                 frac_words_limbs = 32;
constexpr uint64_t frac_words_steps = 11000, serial_work = 12000;
uint64_t serial_work_of(size_t n, uint64_t digits, unsigned base) noexcept {
    const uint64_t lanes = 8 * ((64 * uint64_t(n) + 407) / 408);
    return lanes * (cr::serial_fraction_words(n, digits, base) - lanes);
}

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
    method int_method, frac_method;
};

// The ranks a conversion takes on a team of `threads`: at most radix_narrow below the sizes where 16 ranks overtook 8
// (bench/runs/2026-10-30_divmt/radixw1.tsv, decimal, 4, 8 and 16 ranks of bh's w16 set interleaved in one process):
// format's integer part below 262144 limbs (16 / 8 ranks 1.10-1.29 to 92K limbs, 1.03 at 131K-185K, 0.98 at 262K),
// its fraction below 65536 limbs (1.12-1.41 to 16K, 1.03-1.08 at 32K-65K, 0.94-0.96 from 92K), a parse below 8192
// limbs (1.02-1.30 to 5793, 0.85-0.94 at 8192). The trees fork their subtrees onto halves of the ranks (section 8);
// 16 ranks reach the other CCD (bh's ranks 8-15), whose parts pull their operands across the fabric. Below the
// crossovers 4 ranks ran as fast as 8.
constexpr unsigned radix_narrow = 8;
constexpr uint64_t radix_wide_int = 262144, radix_wide_fraction = 65536, radix_wide_parse = 8192;
unsigned narrow_width(bool small, unsigned threads) noexcept { return small && threads > radix_narrow ? radix_narrow : threads; }
unsigned format_threads(const format_parts &p, unsigned threads) noexcept {
    return narrow_width(p.li < radix_wide_int && p.yn < radix_wide_fraction, threads);
}
unsigned parse_threads(size_t limbs, unsigned threads) noexcept { return narrow_width(limbs < radix_wide_parse, threads); }
bool parts_of(const format_shape &s, format_parts &p, bool decimal_ascii) noexcept {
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
        p.D = sbn4::algo::min(p.D, cap);
    }
    if (!p.bits && p.D && p.fb) {
        p.yn = size_t((p.fb + 63) / 64);
        p.pad = unsigned(64 * p.yn - p.fb);
        p.frac_view = !p.pad && p.fb <= 64 * s.limbs;
        const size_t ny = sbn4::algo::min<size_t>(p.yn, s.limbs + 1), L = cr::node_limbs(p.b, radix_fragments(p.D));
        p.zero_fraction = p.yn - ny >= L;
    }
    if (p.int_bits) {
        const uint64_t F = p.bits ? 0 : radix_int_fragments(s.base, p.li);
        p.int_method = p.bits ? method::bits
                       : decimal_ascii && p.li >= 2 && p.li <= int_decimal_limbs ? method::decimal
                       : p.li <= (s.base == 10 ? int_words_limbs_decimal : int_words_limbs) ? method::words
                       : serial_work_of(cr::node_limbs(p.b, F), 64 * F, s.base) <= serial_work ? method::serial
                                                                                                : method::tree;
    }
    if (p.D && p.fb && !p.zero_fraction) {
        const bool exact = s.mode == radix_mode::exact, short_digits = p.D <= radix_words_max_digits;
        const uint64_t steps = uint64_t(p.yn) * ((p.D + cr::word_bases[s.base].digits - 1) / cr::word_bases[s.base].digits);
        p.frac_method = p.bits ? method::bits
                        : exact && short_digits && decimal_ascii && p.yn <= frac_decimal_limbs ? method::decimal
                        : exact && short_digits && p.yn <= frac_words_limbs && steps <= frac_words_steps ? method::words
                        : exact && p.yn <= radix_words_max_limbs && serial_work_of(p.yn, p.D, s.base) <= serial_work
                            ? method::serial
                            : method::tree;
    } else if (p.bits && p.D) {
        p.frac_method = method::bits;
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

// The trees' frames (the bit codecs and the direct methods take none: their copies sit on the machine stack).
uint64_t format_frame(const format_shape &s, const format_parts &p, const mul_rule &rule) noexcept {
    uint64_t need = 0;
    if (p.int_method == method::tree) need = (p.int_view ? 0 : limbs_bytes(p.li)) + radix_format_int_bytes(s.base, p.li, rule);
    if (p.int_method == method::serial)   // its copy on the machine stack to radix_words_max_limbs
        need = (p.int_view || p.li <= radix_words_max_limbs ? 0 : limbs_bytes(p.li)) + radix_format_int_serial_bytes(s.base, p.li, rule);
    if (p.frac_method == method::tree)
        need = sbn4::algo::max(need, (p.frac_view ? 0 : limbs_bytes(p.yn)) + radix_format_fraction_bytes(s.base, p.D, p.yn, rule));
    if (p.frac_method == method::serial) need = sbn4::algo::max(need, limbs_bytes(cr::serial_fraction_words(p.yn, p.D, s.base)));
    return need;
}
bool framed(const format_parts &p) noexcept {
    return p.int_method == method::tree || p.int_method == method::serial || p.frac_method == method::tree ||
           p.frac_method == method::serial;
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

// The conversion of a shape's parts (format_execute and the one call).
format_result format_run(const format_shape &s, const format_parts &p, uint64_t area, const cr::DigitPlan &dp,
                         const mul_rule &rule, const exec &e, uint8_t *out, const limb *m) noexcept {
    SBN4_EXECUTION_SCOPE();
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
        limb small[radix_words_max_limbs];
        if (!p.int_view) {
            limb *c = p.int_method == method::tree || p.li > radix_words_max_limbs ? e.stack.take<limb>(p.li) : small;
            if (s.exponent > 0) shift_up(c, p.li, m, size_t(s.limbs), uint64_t(s.exponent));
            else shift_down(c, p.li, m, size_t(s.limbs), p.fb);
            I = c;
        }
        if (p.int_method == method::decimal) r.integer_first = cr::decimal_write_padded(out, size_t(area), I, p.li);
        else if (p.int_method == method::words) r.integer_first = radix_format_int_words(out, area, I, p.li, dp);
        else if (p.int_method == method::serial) r.integer_first = radix_format_int_serial(e, out, I, p.li, dp, rule);
        else r.integer_first = radix_format_int(e, out, I, p.li, dp, rule);
    }
    if (!p.D) return r;
    if (p.frac_method == method::none) {   // frac(X) = 0, or below b^-(D + 8): every digit is 0, in either mode
        std::memset(fraction, dp.encode[0], size_t(p.D));
        return r;
    }
    const limb *y = m;
    limb small[radix_words_max_limbs];
    if (!p.frac_view) {
        limb *c = p.frac_method == method::tree ? e.stack.take<limb>(p.yn) : small;
        shift_up(c, p.yn, m, size_t(s.limbs), p.pad);   // (M << pad) mod B^yn = (M mod 2^fb) << pad
        y = c;
    }
    if (p.frac_method == method::decimal) cr::decimal_fraction_write(fraction, size_t(p.D), y, p.yn);
    else if (p.frac_method == method::words) radix_format_fraction_words(fraction, p.D, y, p.yn, dp);
    else if (p.frac_method == method::serial)
        cr::serial_fraction_emit(fraction, nullptr, y, p.yn, p.D, 0, dp,
                                 e.stack.take<limb>(cr::serial_fraction_words(p.yn, p.D, dp.base)));
    else r.fraction_digits = radix_format_fraction(e, fraction, y, p.yn, p.D, dp, rule, s.mode);
    return r;
}

// The digit plan of a base and alphabet without building one where a constant exists (digit values, decimal ASCII).
// encode_only (the direct methods and the bit codecs of format read only encode): the identity plan with the
// alphabet's encode, its bytes still checked distinct (the decode table is not built).
const cr::DigitPlan *digit_plan_of(unsigned base, const uint8_t *alphabet, cr::DigitPlan &room, bool encode_only) noexcept {
    if (base < 2 || base > 64) return nullptr;
    if (!alphabet) return &cr::identity_digit_plan(base);
    if (base == 10 && cr::decimal_alphabet(alphabet)) return &cr::decimal_ascii_plan();
    if (!encode_only) return cr::digit_plan_init(room, base, alphabet) ? &room : nullptr;
    if (!cr::alphabet_distinct(alphabet, base)) return nullptr;
    std::memcpy(static_cast<void *>(&room), &cr::identity_digit_plan(base), sizeof room);
    std::memcpy(room.encode, alphabet, base);
    room.identity = false;
    return &room;
}

// The parse of a shape (parse_execute and the one call): the bit codecs, decimal ASCII pure fractions of at most 10
// limbs (core::radix::decimal_fraction_read, v3's bound: at most 1920 digits and 120 limb-word steps), else
// radix_parse_fraction (integers: radix_parse_int, no frame to 128 digits).
enum class parse_method : uint8_t { empty, bits, decimal, tree };
constexpr uint64_t small_int_digits = 8192, small_int_room = 65536;   // the one call's room shortcut (parse_dyadic)
parse_method parse_method_of(const parse_shape &s, const cr::DigitPlan &dp) noexcept {
    if (!(s.integer_digits + s.fraction_digits)) return parse_method::empty;
    if (!(s.base & (s.base - 1))) return parse_method::bits;
    const uint64_t n = s.bits / 64;
    if (dp.decimal_ascii && !s.integer_digits && s.bits % 64 == 0 && n && n <= cr::decimal_fraction_read_limbs &&
        s.fraction_digits <= 1920 && n * ((s.fraction_digits + 18) / 19) <= 120)
        return parse_method::decimal;
    return parse_method::tree;
}
uint64_t parse_frame(const parse_shape &s, parse_method m, const mul_rule &rule) noexcept {
    return m == parse_method::tree ? radix_parse_fraction_bytes(s.base, s.integer_digits, s.fraction_digits, s.bits, rule) : 0;
}
uint64_t parse_run(const parse_shape &s, parse_method m, size_t limbs, const cr::DigitPlan &dp, const mul_rule &rule,
                   const exec &e, limb *out, const uint8_t *digits) noexcept {
    SBN4_EXECUTION_SCOPE();
    const uint64_t count = s.integer_digits + s.fraction_digits;
    switch (m) {
    case parse_method::empty:
        std::memset(out, 0, limbs * sizeof(limb));
        return 0;
    case parse_method::bits: {   // digit j holds the bits [bits + t (integer_digits - 1 - j), + t) of M
        const unsigned t = unsigned(__builtin_ctz(s.base));
        const uint8_t *decode = dp.identity ? nullptr : dp.decode;
        const uint64_t bad = cr::validate_digits(digits, size_t(count), s.base, decode);
        if (bad != count) return bad;
        cr::parse_bits_range(out, limbs, 0, (limbs + t - 1) / t, digits, size_t(count), t,
                             int64_t(s.bits) - int64_t(t) * int64_t(s.fraction_digits), decode);
        return count;
    }
    case parse_method::decimal:
        if (cr::decimal_fraction_read(out, size_t(s.bits / 64), digits, size_t(count))) return count;
        break;
    case parse_method::tree:
        if (radix_parse_fraction(e, out, digits, s.integer_digits, s.fraction_digits, s.bits, dp, rule)) return count;
        break;
    }
    return radix_first_invalid(digits, count, dp);
}

}  // namespace

format_layout format_layout_of(const format_shape &s) noexcept {
    format_parts p;
    return parts_of(s, p, false) ? layout_of(s, p) : format_layout{};
}

size_t parse_limbs_of(const parse_shape &s) noexcept {
    cr::base_info b;
    if (!cr::base_info_of(s.base, b)) return 0;
    if (b.odd == 1) return sbn4::algo::max<size_t>(1, cr::limbs_for_bits(b.twos * s.integer_digits + s.bits));
    return radix_parse_fraction_limbs(s.base, s.integer_digits, s.bits);
}

status format_query(const format_shape &s, const uint8_t *alphabet, const mul_limits &limits, format_plan &plan,
                    const tuning &tu) noexcept {
    SBN4_COUNT_QUERY(format);
    format_parts p;
    if (!parts_of(s, p, false)) {
        if (s.limbs > max_limbs) return limit(spec::limit_radix_limbs.id);
        if (uint64_t(s.exponent < 0 ? -s.exponent : s.exponent) > max_exponent) return limit(spec::limit_radix_exponent.id);
        if (s.fraction_digits > max_digits) return limit(spec::limit_radix_digits.id);
        return {code::unsupported, subject::none, 0, 0, 0};
    }
    format_plan q;
    std::memset(static_cast<void *>(&q), 0, sizeof q);
    if (!cr::digit_plan_init(q.digits, s.base, alphabet)) return {code::unsupported, subject::none, 0, 0, 0};
    (void)parts_of(s, p, q.digits.decimal_ascii);
    q.shape = s;
    q.layout = layout_of(s, p);
    const unsigned w0 = format_threads(p, sbn4::algo::max(1u, limits.threads));
    struct step_cfg {
        unsigned threads;
        bool lean;
        uint8_t ntt_lean;
    };
    const step_cfg steps[6] = {
        {w0, false, 0},
        {w0, true, 0},
        {w0, true, 4},
        {w0, true, 2},
        {w0, true, 1},
        {1, true, 1},
    };
    uint64_t smallest = UINT64_MAX;
    for (unsigned si = 0; si < 6; ++si) {
        if (si && steps[si].threads == steps[si - 1].threads && steps[si].lean == steps[si - 1].lean &&
            steps[si].ntt_lean == steps[si - 1].ntt_lean)
            continue;
        status beyond = ok_status();   // an inner product past the L tier (mul_rule)
        const mul_rule r{&tu, steps[si].threads, steps[si].lean, false, &beyond, steps[si].ntt_lean};
        const uint64_t fb = format_frame(s, p, r);
        if (!beyond.ok()) return beyond;
        smallest = sbn4::algo::min(smallest, fb);
        if (!limits.memory_bytes || fb <= limits.memory_bytes) {
            q.threads = steps[si].threads;
            q.lean = steps[si].lean ? 1 : 0;
            q.ntt_lean = steps[si].ntt_lean;
            q.frame_bytes = fb;
            plan = q;
            return ok_status();
        }
    }
    return {code::insufficient, subject::memory_bytes, 0, smallest, limits.memory_bytes};
}

format_result format_execute(const format_plan &plan, const exec &e, uint8_t *out, const limb *m, const tuning &tu) noexcept {
    SBN4_REQUIRE(disjoint_bytes(out, plan.layout.bytes, m, plan.shape.limbs * 8), "format execute: out does not overlap m");
    format_parts p;
    (void)parts_of(plan.shape, p, plan.digits.decimal_ascii);
    return format_run(plan.shape, p, plan.layout.integer_digits, plan.digits,
                      mul_rule{&tu, plan.threads, plan.lean != 0, false, nullptr, plan.ntt_lean},
                      narrowed(e, plan.threads), out, m);
}

status parse_query(const parse_shape &s, const uint8_t *alphabet, const mul_limits &limits, parse_plan &plan,
                   const tuning &tu) noexcept {
    SBN4_COUNT_QUERY(parse);
    cr::base_info b;
    if (!cr::base_info_of(s.base, b)) return {code::unsupported, subject::none, 0, 0, 0};
    if (s.integer_digits > max_digits || s.fraction_digits > max_digits) return limit(spec::limit_radix_digits.id);
    if (s.bits > max_exponent) return limit(spec::limit_radix_exponent.id);
    parse_plan q;
    std::memset(static_cast<void *>(&q), 0, sizeof q);
    if (!cr::digit_plan_init(q.digits, s.base, alphabet)) return {code::unsupported, subject::none, 0, 0, 0};
    q.shape = s;
    q.limbs = parse_limbs_of(s);
    q.threads = parse_threads(size_t(q.limbs), sbn4::algo::max(1u, limits.threads));
    status beyond = ok_status();   // an inner product past the L tier (mul_rule)
    q.frame_bytes = parse_frame(s, parse_method_of(s, q.digits), mul_rule{&tu, q.threads, false, false, &beyond});
    if (!beyond.ok()) return beyond;
    if (limits.memory_bytes && q.frame_bytes > limits.memory_bytes)
        return {code::insufficient, subject::memory_bytes, 0, q.frame_bytes, limits.memory_bytes};
    plan = q;
    return ok_status();
}

uint64_t parse_execute(const parse_plan &plan, const exec &e, limb *out, const uint8_t *digits, const tuning &tu) noexcept {
    SBN4_REQUIRE(disjoint_bytes(out, plan.limbs * 8, digits, plan.shape.integer_digits + plan.shape.fraction_digits),
                 "parse execute: out does not overlap the digits");
    return parse_run(plan.shape, parse_method_of(plan.shape, plan.digits), size_t(plan.limbs), plan.digits,
                     mul_rule{&tu, plan.threads, false}, narrowed(e, plan.threads), out, digits);
}

status format_dyadic(const exec &e, uint8_t *out, format_result &r, const limb *m, const format_shape &s,
                     const uint8_t *alphabet, const tuning &tu) noexcept {
    format_parts p;
    const bool decimal = s.base == 10 && alphabet && cr::decimal_alphabet(alphabet);
    cr::DigitPlan room;
    const cr::DigitPlan *dp = parts_of(s, p, decimal) ? digit_plan_of(s.base, alphabet, room,
                                                                        p.int_method != method::tree && p.frac_method != method::tree)
                                                      : nullptr;
    if (!dp) {   // the query's refusal
        format_plan plan;
        return format_query(s, alphabet, mul_limits{}, plan, tu);
    }
    SBN4_REQUIRE(disjoint_bytes(out, layout_of(s, p).bytes, m, s.limbs * 8), "format: out does not overlap m");
    const unsigned threads = format_threads(p, e.team.t ? e.team.width : 1u);
    const mul_rule rule{&tu, threads, false};
    if (framed(p)) {   // the trees and the serial leaves: the frame's quote against the room
        status beyond = ok_status();
        const uint64_t need = format_frame(s, p, mul_rule{&tu, threads, false, false, &beyond}), room_bytes = e.stack.room(1);
        if (!beyond.ok()) return beyond;
        if (need > room_bytes) {
            format_plan plan;
            const status qs = format_query(s, alphabet, mul_limits{room_bytes ? room_bytes : 1, threads}, plan, tu);
            if (!qs.ok()) return qs;
            r = format_execute(plan, e, out, m, tu);
            return ok_status();
        }
    }
    r = format_run(s, p, layout_of(s, p).integer_digits, *dp, rule, narrowed(e, threads), out, m);
    return ok_status();
}

status parse_dyadic(const exec &e, limb *out, uint64_t &first_invalid, const uint8_t *digits, const parse_shape &s,
                    const uint8_t *alphabet, const tuning &tu) noexcept {
    cr::DigitPlan room;
    const cr::DigitPlan *dp = digit_plan_of(s.base, alphabet, room, false);
    if (!dp || s.integer_digits > max_digits || s.fraction_digits > max_digits || s.bits > max_exponent) {
        parse_plan plan;
        return parse_query(s, alphabet, mul_limits{}, plan, tu);
    }
    const parse_method m = parse_method_of(s, *dp);
    const size_t limbs = parse_limbs_of(s);
    SBN4_REQUIRE(disjoint_bytes(out, limbs * 8, digits, s.integer_digits + s.fraction_digits),
                 "parse: out does not overlap the digits");
    const unsigned threads = parse_threads(limbs, e.team.t ? e.team.width : 1u);
    const mul_rule rule{&tu, threads, false};
    const exec en = narrowed(e, threads);
    if (m == parse_method::tree) {
        // integers of at most 8192 digits take at most 59 KB (radix_parse_gate): with 64 KB of room no exact quote
        const uint64_t count = s.integer_digits + s.fraction_digits, room_bytes = e.stack.room(1);
        if (s.fraction_digits || s.bits || count > small_int_digits || room_bytes < small_int_room) {
            status beyond = ok_status();
            const uint64_t need = parse_frame(s, m, mul_rule{&tu, threads, false, false, &beyond});
            if (!beyond.ok()) return beyond;
            if (need > room_bytes) return {code::insufficient, subject::memory_bytes, 0, need, room_bytes};
        }
        if (!s.fraction_digits && !s.bits) {   // an integer: radix_parse_int itself
            first_invalid = radix_parse_int(en, out, digits, count, *dp, rule) ? count : radix_first_invalid(digits, count, *dp);
            return ok_status();
        }
    }
    first_invalid = parse_run(s, m, limbs, *dp, rule, en, out, digits);
    return ok_status();
}

}  // namespace sbn4::plan
