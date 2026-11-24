// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct methods for short conversions (plan/radix_small.hpp, docs/design/radix.md section 6).
#include "plan/radix_small.hpp"
#include "core/div_word.hpp"
#include "core/radix/word_base.hpp"
#include "core/word.hpp"
#include "common/algo.hpp"
#include <cstring>

namespace sbn4::plan {

namespace {

using core::limb;
namespace cr = core::radix;

// Words of K digits: the most 2560 digits need (K >= 10, base 63) and above 128 limbs' (8192 bits, K log2 b >= 58).
constexpr size_t max_words = 256;
static_assert(radix_words_max_digits <= 10 * max_words && radix_words_max_limbs * 64 / 58 < max_words);

// out[0 .. room) = the digits of words[0 .. count) (MSD first, K digits each), skipping the first `skip` (zeros) and
// writing at most `room`.
void emit(uint8_t *out, uint64_t room, const limb *words, size_t count, uint64_t skip, const cr::DigitPlan &dp) noexcept {
    const unsigned K = cr::word_bases[dp.base].digits;
    uint64_t at = 0;
    for (size_t j = 0; j < count; j += 8) {
        const unsigned c = unsigned(sbn4::algo::min<size_t>(8, count - j));
        const uint64_t n = uint64_t(c) * K;
        if (!skip && at + n <= room) {
            cr::emit_word_chunks(out + at, words + j, c, dp);
            at += n;
            continue;
        }
        uint8_t chunk[8 * 64];
        cr::emit_word_chunks(chunk, words + j, c, dp);
        const uint64_t from = sbn4::algo::min(skip, n), take = sbn4::algo::min(n - from, room - at);
        std::memcpy(out + at, chunk + from, size_t(take));
        at += take;
        skip -= from;
        if (at == room) return;
    }
}

}  // namespace

size_t radix_format_int_words(uint8_t *out, uint64_t area, const limb *a, size_t an, const cr::DigitPlan &dp) noexcept {
    SBN4_REQUIRE(an <= radix_words_max_limbs && area % 64 == 0 && area, "radix words: at most 128 limbs, a 64-digit area");
    size_t top = an;
    while (top && !a[top - 1]) --top;
    if (top <= 1 && area == 64) return cr::format_limb(out, top ? a[0] : 0, dp);
    const auto &wb = cr::word_bases[dp.base];
    const limb d = wb.power << wb.shift;
    const unsigned s = wb.shift;
    limb x[radix_words_max_limbs], words[max_words];
    std::memcpy(x, a, top * sizeof(limb));
    size_t produced = 0;
    while (top) {   // x = floor(x / b^K), its remainder the next word up
        limb r = s ? x[top - 1] >> (64 - s) : 0;
        for (size_t i = top; i-- > 0;) {
            const limb u = s ? x[i] << s | (i ? x[i - 1] >> (64 - s) : 0) : x[i];
            x[i] = core::divword::div_2by1(r, r, u, d, wb.inverse);
        }
        SBN4_INVARIANT(produced < max_words, "radix words: within the word count");
        words[max_words - 1 - produced++] = r >> s;
        while (top && !x[top - 1]) --top;
    }
    const uint64_t emitted = uint64_t(produced) * wb.digits;
    const uint64_t at = emitted < area ? area - emitted : 0;
    std::memset(out, dp.encode[0], size_t(at));
    emit(out + at, area - at, words + max_words - produced, produced, emitted > area ? emitted - area : 0, dp);
    uint64_t first = at;
    while (first < area && out[first] == dp.encode[0]) ++first;
    return size_t(first);
}

void radix_format_fraction_words(uint8_t *out, uint64_t digits, const limb *y, size_t yn, const cr::DigitPlan &dp) noexcept {
    SBN4_REQUIRE(yn <= radix_words_max_limbs && digits <= radix_words_max_digits && yn,
                 "radix words: at most 128 limbs, 2560 digits");
    const auto &wb = cr::word_bases[dp.base];
    limb x[radix_words_max_limbs], words[max_words];
    std::memcpy(x, y, yn * sizeof(limb));
    size_t lo = 0;
    while (lo < yn && !x[lo]) ++lo;
    const size_t count = size_t((digits + wb.digits - 1) / wb.digits);
    SBN4_INVARIANT(count <= max_words, "radix words: within the word count");
    for (size_t w = 0; w < count; ++w) {
        words[w] = lo < yn ? core::mul_1(x + lo, x + lo, yn - lo, wb.power) : 0;
        while (lo < yn && !x[lo]) ++lo;
    }
    emit(out, 64 * ((digits + 63) / 64), words, count, 0, dp);
}

}  // namespace sbn4::plan
