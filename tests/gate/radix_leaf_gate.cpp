// SPDX-License-Identifier: LGPL-3.0-or-later
// Radix leaf kernels (core/radix/leaf.hpp, decimal.hpp; docs/design/radix.md sections 3.7, 4, 6), against references
// written here with u128 loops (no library arithmetic, no GMP): for every base 3..63 that is not a power of two, with
// digit values, an alphabet and a scrambled table:
// - word codecs: emit_words / parse_words against their scalar references and digit by digit, emit_word_chunks,
//   format_limb (its first nonzero digit), invalid bytes at every position class, repeated alphabet bytes rejected;
// - integer blocks: parse_integer_blocks of 1..512 digits in 64 / 128-digit blocks against Horner, guards untouched,
//   every byte value at every position of short decimal inputs (validity), reads that end at a PROT_NONE page;
// - the block tree leaf: 1..16 fragments, 1..8 lanes, the 64F + 8 digits exact or one below (one-sided), its first and
//   overlap words, fractions of all ones, zero, single bits and random;
// - the serial leaf: serial_fraction_emit exact digit for digit, with guard digits;
// - bit codecs for bases 2^s: format_bits, parse_bits_range, validate_digits;
// - the digit capacities and the word bases; the small decimal kernels (u64, u128, 1..8 limbs, fractions).
#include "core/radix/decimal.hpp"
#include "core/radix/leaf.hpp"
#include "core/radix/word_base.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include <initializer_list>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace sbn4::core::radix;
using u128 = unsigned __int128;
using vec = std::vector<uint64_t>;
gate::rng R(0x243f6a88);
const char alphabet[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+";
unsigned blocks_checked, leaves_checked, serial_checked, bits_checked;

// x[0 .. n) *= m, returns the carry (the next digit of a fraction).
uint64_t mul_1(uint64_t *x, size_t n, uint64_t m) {
    uint64_t carry = 0;
    for (size_t j = 0; j < n; ++j) {
        const u128 t = u128(x[j]) * m + carry;
        x[j] = uint64_t(t);
        carry = uint64_t(t >> 64);
    }
    return carry;
}
// The first `count` digits of the fraction y / 2^(64 n), exactly (digit values).
std::vector<uint8_t> fraction_digits(const uint64_t *y, size_t n, size_t count, unsigned base) {
    vec x(y, y + n);
    std::vector<uint8_t> d(count);
    for (size_t j = 0; j < count; ++j) d[j] = uint8_t(mul_1(x.data(), n, base));
    return d;
}
// a - 1 for a digit string (a > 0).
void decrement(std::vector<uint8_t> &d, unsigned base) {
    for (size_t j = d.size(); j-- > 0;) {
        if (d[j]) {
            --d[j];
            return;
        }
        d[j] = uint8_t(base - 1);
    }
}

void word_codecs(unsigned base, const DigitPlan &values, const DigitPlan &text, const DigitPlan &scrambled) {
    const auto wb = word_bases[base];
    for (unsigned trial = 0; trial < 64; ++trial)
        for (const auto *p : {&values, &text, &scrambled}) {
            const uint64_t value = trial == 0 ? 0 : trial == 1 ? ~uint64_t(0) : trial == 2 ? values.b8 : trial == 3 ? values.b8 - 1 : R();
            uint8_t actual[64], expected[64];
            uint64_t q = value;
            for (unsigned j = 64; j-- > 0;) {
                expected[j] = p->encode[q % base];
                q /= base;
            }
            const unsigned first = format_limb(actual, value, *p);
            unsigned lead = 0;
            while (lead < 64 && expected[lead] == p->encode[0]) ++lead;
            CHECK_MSG(first == lead && !memcmp(actual, expected, 64), "format_limb base %u", base);
        }
    for (unsigned count = 1; count <= 8; ++count)
        for (unsigned trial = 0; trial < 8; ++trial) {
            uint64_t wide[8];
            for (unsigned j = 0; j < count; ++j) wide[j] = trial == 0 ? 0 : trial == 1 ? wb.power - 1 : R() % wb.power;
            for (const auto *p : {&values, &text, &scrambled}) {
                uint8_t actual[512], expected[512];
                memset(actual, 0xcc, sizeof actual);
                emit_word_chunks(actual, wide, count, *p);
                for (unsigned j = 0; j < count; ++j) {
                    uint64_t q = wide[j];
                    for (unsigned k = wb.digits; k-- > 0;) {
                        expected[j * wb.digits + k] = p->encode[q % base];
                        q /= base;
                    }
                }
                bool tail = true;
                for (size_t j = count * wb.digits; j < sizeof actual; ++j) tail = tail && actual[j] == 0xcc;
                CHECK_MSG(!memcmp(actual, expected, count * wb.digits) && tail, "emit_word_chunks base %u count %u", base, count);
            }
        }
    uint64_t words[64], back[64];
    uint8_t fast[512], slow[512];
    for (unsigned trial = 0; trial < 20; ++trial) {
        for (unsigned i = 0; i < 64; ++i) {
            const unsigned kind = (trial + i) % 7;
            words[i] = kind == 0 ? 0 : kind == 1 ? values.b8 - 1 : kind == 2 ? values.b4 : kind == 3 ? values.b4 - 1 : R() % values.b8;
        }
        for (const auto *p : {&values, &text, &scrambled}) {
            emit_words(fast, words, 64, *p);
            emit_words_reference(slow, words, 64, *p);
            bool digits = true;
            for (unsigned i = 0; i < 64; ++i) {
                uint64_t q = words[i];
                for (unsigned j = 8; j-- > 0;) {
                    digits = digits && slow[8 * i + j] == p->encode[q % base];
                    q /= base;
                }
            }
            CHECK_MSG(!memcmp(fast, slow, 512) && digits, "emit_words base %u", base);
            CHECK_MSG(parse_words(back, fast, 64, *p) && !memcmp(back, words, sizeof words), "parse_words base %u", base);
            CHECK(parse_words_reference(back, fast, 64, *p) && !memcmp(back, words, sizeof words));
        }
    }
    gate::watched([&] { emit_words(fast, words, 8, values); }, "emit_words");
    for (unsigned position : {0u, 7u, 31u, 63u}) {
        uint8_t broken[64];
        memcpy(broken, fast, 64);
        broken[position] = uint8_t(base);
        CHECK(!parse_words(back, broken, 8, values) && !parse_words_reference(back, broken, 8, values));
        broken[position] = 0xff;
        CHECK(!parse_words(back, broken, 8, values));
    }
    emit_words(fast, words, 8, text);
    fast[5] = '/';
    CHECK(!parse_words(back, fast, 8, text));
    uint8_t repeated[64];
    memcpy(repeated, alphabet, 64);
    repeated[base - 1] = repeated[0];
    DigitPlan rejected{};
    CHECK(!digit_plan_init(rejected, base, repeated));
}

void integer_blocks(unsigned base, const DigitPlan &values, const DigitPlan &text, const DigitPlan &scrambled) {
    for (unsigned count : {1u, 7u, 8u, 9u, 15u, 16u, 17u, 19u, 31u, 32u, 33u, 38u, 39u, 63u, 64u, 65u, 77u, 81u, 127u, 128u, 129u,
                           255u, 256u, 257u, 511u, 512u})
        for (unsigned block : {64u, 128u})
            for (unsigned trial = 0; trial < 3; ++trial)
                for (const auto *p : {&values, &text, &scrambled}) {
                    uint8_t input[512];
                    uint64_t actual[66], expected[64]{};
                    for (unsigned j = 0; j < count; ++j) input[j] = p->encode[trial == 0 ? 0 : trial == 1 ? base - 1 : R() % base];
                    const unsigned stride = block / 8;
                    unsigned length = (count - 1) % block + 1, at = 0, fragment = 0;
                    while (at < count) {
                        for (unsigned j = 0; j < length; ++j) {
                            uint64_t carry = p->decode[input[at + j]];
                            for (unsigned k = 0; k < stride; ++k) {
                                const u128 t = u128(expected[fragment * stride + k]) * base + carry;
                                expected[fragment * stride + k] = uint64_t(t);
                                carry = uint64_t(t >> 64);
                            }
                        }
                        at += length;
                        length = block;
                        ++fragment;
                    }
                    memset(actual, 0xa5, sizeof actual);
                    const bool ok = parse_integer_blocks(actual + 1, stride, input, count, block, *p);
                    CHECK_MSG(ok && !memcmp(actual + 1, expected, fragment * stride * 8) && actual[0] == 0xa5a5a5a5a5a5a5a5ULL &&
                                  actual[fragment * stride + 1] == 0xa5a5a5a5a5a5a5a5ULL,
                              "parse_integer_blocks base %u count %u block %u", base, count, block);
                    input[count - 1] = p->identity ? uint8_t(base) : uint8_t(0);
                    if (p->decode[input[count - 1]] == 0xff) CHECK(!parse_integer_blocks(actual + 1, stride, input, count, block, *p));
                    ++blocks_checked;
                }
}

// The block tree leaf: one-sided (exact or one below over 64F + 8 digits), its first word and overlap word.
void block_tree(unsigned base, const DigitPlan &values, const DigitPlan &text, sbn4::frame &space) {
    base_info info;
    CHECK(base_info_of(base, info));
    const FractionBlockPlan &plan = fraction_block_plan(base);
    for (unsigned fragments = 1; fragments <= 16; ++fragments) {
        const size_t limbs = node_limbs(info, fragments);
        if (limbs > fraction_block_tree_limbs) break;
        for (unsigned count : {1u, 3u, 8u})
            for (unsigned trial = 0; trial < 4; ++trial)
                for (const auto *p : {&values, &text}) {
                    std::vector<vec> value(count, vec(limbs));
                    std::vector<std::vector<uint8_t>> out(count, std::vector<uint8_t>(64 * fragments));
                    uint64_t first[8], overlap[8];
                    FractionBlock blocks[8];
                    for (unsigned u = 0; u < count; ++u) {
                        for (size_t j = 0; j < limbs; ++j)
                            value[u][j] = trial == 0 ? ~uint64_t(0) : trial == 1 ? 0 : trial == 2 ? (j == limbs - 1 ? uint64_t(1) << (u * 7) : 0) : R();
                        blocks[u] = {value[u].data(), unsigned(limbs), fragments, out[u].data(), first + u, overlap + u};
                    }
                    gate::watched([&] { emit_fraction_block_tree(blocks, count, *p, plan, space); }, "emit_fraction_block_tree");
                    for (unsigned u = 0; u < count; ++u) {
                        std::vector<uint8_t> exact = fraction_digits(value[u].data(), limbs, 64 * fragments + 8, base);
                        std::vector<uint8_t> got(64 * fragments + 8);
                        for (size_t j = 0; j < 64 * fragments; ++j) got[j] = p->decode[out[u][j]];
                        uint64_t o = overlap[u];
                        for (unsigned j = 8; j-- > 0;) {
                            got[64 * fragments + j] = uint8_t(o % base);
                            o /= base;
                        }
                        bool any = false;
                        for (auto v : exact) any = any || v;
                        std::vector<uint8_t> below = exact;
                        if (any) decrement(below, base);
                        uint64_t head = 0;
                        for (unsigned j = 0; j < 8; ++j) head = head * base + got[j];
                        CHECK_MSG((got == exact || got == below) && head == first[u],
                                  "block tree base %u fragments %u lanes %u trial %u lane %u", base, fragments, count, trial, u);
                        ++leaves_checked;
                    }
                }
    }
}

// The block tree's in-leaf seams (docs/proofs/exact-integer.md, the block leaf): a value just above a base-b point
// whose true digits from a seam's overlap word (x, or the word after it) to the end are zero: the right suffix may
// come out one below with its borrow through those zeros while the left fragment is exact (next = o - 1). V =
// ceil(value 2^(64 L)) by a backward Horner with ceilings (within 2 ulps above the point; the bases not powers of two,
// so the point itself is never a binary value), plus a few ulps more.
unsigned seam_cases;
vec seam_value(unsigned base, size_t limbs, unsigned fragments, unsigned f, bool x_zero, uint64_t extra) {
    const size_t D = 64 * size_t(fragments) + 8, cut = 64 * size_t(f + 1) + (x_zero ? 0 : 8);
    std::vector<uint8_t> d(D, 0);
    for (size_t j = 0; j < cut; ++j) d[j] = uint8_t(R.below(base));
    if (!x_zero) d[cut - 1 - R.below(8)] = uint8_t(1 + R.below(base - 1));   // x nonzero
    vec y(limbs + 1, 0);
    for (size_t j = D; j-- > 0;) {
        y[limbs] = d[j];
        u128 r = 0;
        for (size_t i = limbs + 1; i-- > 0;) {
            const u128 t = r << 64 | y[i];
            y[i] = uint64_t(t / base);
            r = t % base;
        }
        if (r)
            for (size_t i = 0; i <= limbs && !++y[i]; ++i) {
            }
    }
    for (size_t i = 0; i < limbs && extra; ++i) {   // + extra ulps
        const u128 t = u128(y[i]) + extra;
        y[i] = uint64_t(t);
        extra = uint64_t(t >> 64);
    }
    y.resize(limbs);
    return y;
}
// rounds: the gate's few, or a probe's many (argument `seams N`); progress every 1000 rounds (a probe that stops on
// "block tree seam" names its round)
void seams(unsigned base, const DigitPlan &values, sbn4::frame &space, unsigned rounds, bool progress) {
    base_info info;
    CHECK(base_info_of(base, info));
    const FractionBlockPlan &plan = fraction_block_plan(base);
    for (unsigned round = 0; round < rounds; ++round) {
        if (progress && round % 1000 == 0) std::printf("seams base %u round %u\n", base, round), std::fflush(stdout);
        for (unsigned fragments = 2; fragments <= 16; ++fragments) {
            const size_t limbs = node_limbs(info, fragments);
            if (limbs > fraction_block_tree_limbs) break;
            std::vector<vec> value(8);
            std::vector<std::vector<uint8_t>> out(8, std::vector<uint8_t>(64 * fragments));
            uint64_t first[8], overlap[8];
            FractionBlock blocks[8];
            for (unsigned u = 0; u < 8; ++u) {
                value[u] = seam_value(base, limbs, fragments, unsigned(R.below(fragments - 1)), R.below(2), R.below(4) ? 0 : R.below(64));
                blocks[u] = {value[u].data(), unsigned(limbs), fragments, out[u].data(), first + u, overlap + u};
            }
            emit_fraction_block_tree(blocks, 8, values, plan, space);
            for (unsigned u = 0; u < 8; ++u) {
                std::vector<uint8_t> exact = fraction_digits(value[u].data(), limbs, 64 * fragments + 8, base);
                std::vector<uint8_t> got(64 * fragments + 8);
                for (size_t j = 0; j < 64 * fragments; ++j) got[j] = values.decode[out[u][j]];
                uint64_t o = overlap[u];
                for (unsigned j = 8; j-- > 0;) got[64 * fragments + j] = uint8_t(o % base), o /= base;
                std::vector<uint8_t> below = exact;
                decrement(below, base);
                CHECK_MSG(got == exact || got == below, "block tree seams base %u fragments %u round %u lane %u", base, fragments, round, u);
                ++seam_cases;
            }
        }
    }
}

// The serial leaf: exact digits, the guard digits after them.
void serial(unsigned base, const DigitPlan &values, const DigitPlan &text) {
    for (size_t limbs : {size_t(1), size_t(2), size_t(5), size_t(17), size_t(40)})
        for (uint64_t digits : {uint64_t(1), uint64_t(19), uint64_t(64), uint64_t(200), uint64_t(64 * limbs)})
            for (unsigned trial = 0; trial < 3; ++trial)
                for (const auto *p : {&values, &text}) {
                    vec y(limbs);
                    for (auto &v : y) v = trial == 0 ? ~uint64_t(0) : trial == 1 ? uint64_t(1) << 63 : R();
                    const unsigned guards = trial == 2 ? 8 : 0;
                    vec work(serial_fraction_words(limbs, digits + guards, base) + 8);
                    std::vector<uint8_t> out(digits + 64), guard(8 + 64);
                    serial_fraction_emit(out.data(), guards ? guard.data() : nullptr, y.data(), limbs, digits, guards, *p, work.data());
                    const std::vector<uint8_t> exact = fraction_digits(y.data(), limbs, digits + guards, base);
                    bool same = true;
                    for (uint64_t j = 0; j < digits; ++j) same = same && p->decode[out[j]] == exact[j];
                    for (unsigned j = 0; j < guards; ++j) same = same && p->decode[guard[j]] == exact[digits + j];
                    CHECK_MSG(same, "serial_fraction_emit base %u limbs %zu digits %llu", base, limbs, (unsigned long long)digits);
                    ++serial_checked;
                }
}

// Bases 2^s: bit emission and parsing against bit extraction, validation.
void bit_codecs() {
    for (unsigned s = 1; s <= 6; ++s) {
        const unsigned base = 1u << s;
        uint8_t table[64];
        for (unsigned j = 0; j < 64; ++j) table[j] = uint8_t(alphabet[j]);
        uint8_t decode[256];
        memset(decode, 0xff, sizeof decode);
        for (unsigned j = 0; j < base; ++j) decode[table[j]] = uint8_t(j);
        for (size_t an : {size_t(1), size_t(3), size_t(17)})
            for (int64_t first : {int64_t(-5), int64_t(0), int64_t(63), int64_t(64 * an - 1), int64_t(64 * an + 70)}) {
                vec a(an);
                for (auto &v : a) v = R();
                const size_t digits = 150;
                std::vector<uint8_t> out(digits);
                format_bits(out.data(), digits, a.data(), an, s, first, table);
                bool same = true;
                for (size_t j = 0; j < digits; ++j) {
                    const int64_t low = first - int64_t(j) * s;   // digit j's low bit
                    unsigned v = 0;
                    for (unsigned k = 0; k < s; ++k) {
                        const int64_t bit = low + k;
                        if (bit >= 0 && bit < int64_t(64 * an) && ((a[size_t(bit) / 64] >> (bit % 64)) & 1)) v |= 1u << k;
                    }
                    same = same && out[j] == table[v];
                }
                CHECK_MSG(same, "format_bits s %u an %zu first %lld", s, an, (long long)first);
                ++bits_checked;
            }
        // parse: digits (MSD first) -> words with the last digit's low bit at `origin` (here 0), every output chunk.
        for (size_t count : {size_t(1), size_t(63), size_t(64), size_t(65), size_t(200)}) {
            std::vector<uint8_t> text(count);
            for (auto &c : text) c = table[R() % base];
            const size_t words = (count * s + 63) / 64 + 1, chunks = (words + s - 1) / s;
            vec out(chunks * s + 8, 0x5a5a);
            gate::watched([&] { parse_bits_range(out.data(), words, 0, chunks, text.data(), count, s, 0, decode); }, "parse_bits_range");
            vec want(words, 0);
            for (size_t j = 0; j < count; ++j) {
                const uint64_t v = decode[text[count - 1 - j]];
                for (unsigned k = 0; k < s; ++k)
                    if ((v >> k) & 1) want[(j * s + k) / 64] |= uint64_t(1) << ((j * s + k) % 64);
            }
            CHECK_MSG(std::equal(want.begin(), want.end(), out.begin()), "parse_bits s %u count %zu", s, count);
            text[count / 2] = '/';
            CHECK(validate_digits(text.data(), count, base, decode) == count / 2);
            ++bits_checked;
        }
    }
}

// The small decimal kernels against u128 and multiword references.
void decimal_small() {
    char buf[200];
    for (int i = 0; i < 4000; ++i) {
        const uint64_t v = i < 64 ? uint64_t(1) << i : i < 128 ? (uint64_t(1) << (i - 64)) - 1 : i < 148 ? uint64_t(1) : R() >> R.below(64);
        uint64_t w = v;
        if (i >= 128 && i < 148) for (int k = 0; k < i - 128; ++k) w *= 10;
        const std::string want = std::to_string(w);
        char *end = decimal_write_u64(buf, w);
        CHECK_MSG(std::string(buf, end) == want, "decimal_write_u64 %llu", (unsigned long long)w);
        uint64_t back = 0;
        CHECK(decimal_read_u64(&back, want.data(), want.size()) == decimal_status::ok && back == w);
        const u128pair x{R(), R() >> R.below(64)};
        u128 y = u128(x.hi) << 64 | x.lo;
        std::string s;
        do {
            s.insert(s.begin(), char('0' + int(y % 10)));
            y /= 10;
        } while (y);
        end = decimal_write_u128(buf, x);
        CHECK_MSG(std::string(buf, end) == s, "decimal_write_u128");
        u128pair r{};
        CHECK(decimal_read_u128(&r, s.data(), s.size()) == decimal_status::ok && r.lo == x.lo && r.hi == x.hi);
    }
    CHECK(decimal_read_u64(nullptr, "", 0) == decimal_status::invalid);
    uint64_t sink;
    CHECK(decimal_read_u64(&sink, "18446744073709551616", 20) == decimal_status::overflow);
    CHECK(decimal_read_u64(&sink, "1844674407370955161x", 20) == decimal_status::invalid);
    for (size_t n = 1; n <= decimal_small_limbs; ++n)
        for (int trial = 0; trial < 40; ++trial) {
            vec a(n);
            for (auto &v : a) v = trial == 0 ? ~uint64_t(0) : trial == 1 ? 0 : R();
            vec q(a);
            std::string want;
            bool zero;
            do {   // repeated division by 10
                u128 rem = 0;
                for (size_t j = n; j-- > 0;) {
                    const u128 cur = rem << 64 | q[j];
                    q[j] = uint64_t(cur / 10);
                    rem = cur % 10;
                }
                want.insert(want.begin(), char('0' + int(rem)));
                zero = true;
                for (auto v : q) zero = zero && !v;
            } while (!zero);
            char *end = decimal_write_small(buf, a.data(), n);
            CHECK_MSG(std::string(buf, end) == want, "decimal_write_small n %zu", n);
            vec back(n, 0x5a);
            CHECK(decimal_read_small(back.data(), n, want.data(), want.size()) == decimal_status::ok && back == a);
            // fractions: exactly `count` truncated digits, read back as floor(0.digits 2^(64 n))
            const size_t count = 5 + size_t(trial) * 3;
            end = decimal_write_fraction(buf, a.data(), n, count);
            const std::vector<uint8_t> exact = fraction_digits(a.data(), n, count, 10);
            bool same = size_t(end - buf) == count;
            for (size_t j = 0; j < count && same; ++j) same = buf[j] == char('0' + exact[j]);
            CHECK_MSG(same, "decimal_write_fraction n %zu count %zu", n, count);
        }
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 26;
    CHECK(reg.create(o).ok());
    if (argc > 2 && !std::strcmp(argv[1], "seams")) {   // a probe: many rounds of the seam values
        const unsigned rounds = unsigned(std::strtoul(argv[2], nullptr, 10));
        for (unsigned base : {10u, 3u, 7u, 36u, 62u}) {
            DigitPlan values;
            CHECK(digit_plan_init(values, base, nullptr));
            seams(base, values, reg.stack(), rounds, true);
        }
        std::printf("radix_leaf_gate seams: %u values\n", seam_cases);
        return gate::finish("radix_leaf_gate seams");
    }
    unsigned bases = 0;
    for (unsigned base = 2; base <= 64; ++base) {
        const auto wb = word_bases[base];
        uint64_t b8 = 1, power = 1;
        for (unsigned j = 0; j < 8; ++j) b8 *= base;
        for (unsigned j = 0; j < wb.digits; ++j) power *= base;
        CHECK(power == wb.power && u128(power) * base > ~uint64_t(0));
        for (unsigned j = 0; j < 256; ++j) {
            const uint64_t x = j == 0 ? 0 : j == 1 ? 1 : j == 2 ? b8 - 1 : j == 3 ? b8 : j == 4 ? b8 + 1 : j == 5 ? wb.power - 1 : j == 6 ? ~uint64_t(0) : R();
            uint64_t q = x;
            const auto r = split_radix_word(q, b8, wb.reciprocal8);
            CHECK(q == x / b8 && r == x % b8);
        }
        DigitPlan values{}, text{}, scrambled{};
        CHECK(digit_plan_init(values, base, nullptr) == (base >= 2 && base <= 64));   // every base; word kernels: odd parts
        {   // alphabet_distinct against the scalar answer: distinct bytes, then one pair made equal at every distance
            uint8_t a[64];
            for (unsigned j = 0; j < 64; ++j) a[j] = uint8_t((j * 37 + base) & 0xff);
            CHECK(alphabet_distinct(a, base));
            for (unsigned i = 0; i + 1 < base; ++i) {
                const unsigned j = i + 1 + unsigned(R() % (base - 1 - i));
                const uint8_t keep = a[j];
                a[j] = a[i];
                CHECK(!alphabet_distinct(a, base));
                a[j] = keep;
            }
            if (base < 64) {
                a[base] = a[0];   // beyond the base: ignored
                CHECK(alphabet_distinct(a, base));
            }
        }
        if (base < 3 || base > 63 || !(base & (base - 1))) continue;
        for (unsigned bits = 1; bits <= 120; ++bits) {
            const u128 target = u128(1) << bits;
            u128 p = 1;
            unsigned digits = 0;
            while (p < target) p *= base, ++digits;
            const unsigned lower = digits - (p != target);
            CHECK(integer_digit_capacity(bits, base) >= digits && integer_digit_capacity(bits, base) <= digits + 1);
            CHECK(fraction_digit_capacity(bits, base) <= lower && fraction_digit_capacity(bits, base) + 1 >= lower);
        }
        CHECK(digit_plan_init(text, base, reinterpret_cast<const uint8_t *>(alphabet)));
        uint8_t table[64];
        for (unsigned j = 0; j < 64; ++j) table[j] = uint8_t(73 * j + 151);
        CHECK(digit_plan_init(scrambled, base, table));
        ++bases;
        word_codecs(base, values, text, scrambled);
        integer_blocks(base, values, text, scrambled);
        block_tree(base, values, text, reg.stack());
        if (base & (base - 1)) seams(base, values, reg.stack(), 2, false);
        serial(base, values, text);
    }
    // short decimal inputs: every byte value at every position (validity); reads ending at a PROT_NONE page
    DigitPlan numeric, ascii;
    CHECK(digit_plan_init(numeric, 10, nullptr) && digit_plan_init(ascii, 10, reinterpret_cast<const uint8_t *>(alphabet)));
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    auto *memory = static_cast<uint8_t *>(mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(memory != MAP_FAILED && mprotect(memory + page, page, PROT_NONE) == 0);
    for (const auto *p : {&numeric, &ascii})
        for (unsigned n = 1; n <= 128; ++n) {
            auto *input = memory + page - n;
            uint64_t want[16]{}, out[18];
            for (unsigned j = 0; j < n; ++j) {
                const uint64_t digit = R() % 10;
                input[j] = p->encode[digit];
                uint64_t carry = digit;
                for (auto &v : want) {
                    const u128 x = u128(v) * 10 + carry;
                    v = uint64_t(x);
                    carry = uint64_t(x >> 64);
                }
            }
            memset(out, 0xa5, sizeof out);
            CHECK_MSG(parse_integer_blocks(out + 1, 16, input, n, 128, *p) && !memcmp(out + 1, want, sizeof want) &&
                          out[0] == 0xa5a5a5a5a5a5a5a5ULL && out[17] == out[0],
                      "decimal blocks n %u", n);
            if (n <= 38)
                for (unsigned j = 0; j < n; ++j) {
                    const auto saved = input[j];
                    for (unsigned byte = 0; byte < 256; byte += (n > 8 ? 17 : 1)) {
                        input[j] = uint8_t(byte);
                        CHECK(parse_integer_blocks(out + 1, 16, input, n, 128, *p) == (p->decode[byte] != 0xff));
                    }
                    input[j] = saved;
                }
        }
    CHECK(munmap(memory, 2 * page) == 0);
    for (unsigned q = 0; q < 10000; q += 7)
        for (const auto *p : {&numeric, &ascii}) {   // every 4-digit quotient class of the decimal emitter
            uint64_t words[8];
            uint8_t got[64], want[64];
            for (unsigned j = 0; j < 8; ++j) words[j] = q * 10000 + ((j & 1) ? 9999 : j);
            emit_words(got, words, 8, *p);
            emit_words_reference(want, words, 8, *p);
            CHECK(!memcmp(got, want, 64));
        }
    bit_codecs();
    decimal_small();
    std::printf("radix_leaf_gate: %u bases; %u integer block parses, %u block tree lanes, %u serial leaves, %u bit codec cases; "
                "%.2f s\n",
                bases, blocks_checked, leaves_checked, serial_checked, bits_checked, gate::seconds() - t0);
    CHECK(bases == 57);
    return gate::finish("radix_leaf_gate");
}
