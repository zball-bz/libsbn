// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer parsing (plan/radix_parse.hpp; docs/design/radix.md section 4): the value of `count` digits against Horner
// with u128 loops (to 2000 digits) and, beyond, against Horner modulo two fresh 61-bit primes (the digit string's residue
// computed from the bytes, the result's by oracle::mod_words), with its limbs within radix_int_limbs. Bases 3, 5, 7, 10,
// 12, 36, 63 with digit values, decimal ASCII and an alphabet; every count 1..300, then quarter octaves to 2^20 digits;
// random digits, all zero, all b - 1, leading zeros. Each call in a frame of exactly radix_parse_int_bytes ending at a
// PROT_NONE page, nothing allocated, the frame rewound. Invalid bytes: false, and radix_first_invalid finds the first.
#include "plan/radix_parse.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include <cmath>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
namespace cr = sbn4::core::radix;
using u128 = unsigned __int128;
gate::rng R(0x9a95e);
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 28;
uint64_t prime_state = 0x7a11;
unsigned cases, exact_cases, modular_cases, invalid_cases;
const char alphabet[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+";

uint64_t mod_digits(const std::vector<uint8_t> &d, const cr::DigitPlan &dp, uint64_t p) {
    uint64_t r = 0;
    for (uint8_t c : d) r = uint64_t((u128(r) * dp.base + dp.decode[c]) % p);
    return r;
}

void one(const std::vector<uint8_t> &digits, const cr::DigitPlan &dp) {
    using namespace sbn4::plan;
    const uint64_t count = digits.size();
    const sbn4::plan::mul_rule rule{&default_tuning(), 1, false};
    const size_t n = radix_int_limbs(dp.base, count);
    const uint64_t bytes = radix_parse_int_bytes(dp.base, count, rule);
    CHECK(bytes <= guard_room);
    std::vector<limb> out(n + 2, 0x5a5a5a5a5a5a5a5aULL);
    sbn4::frame f(guard + guard_room - bytes, bytes);
    allocation_watch_start();
    const bool ok = radix_parse_int(sbn4::exec{f}, out.data() + 1, digits.data(), count, dp, rule);
    CHECK(allocation_watch_stop() == 0 && f.used() == 0);
    CHECK_MSG(ok && out[0] == 0x5a5a5a5a5a5a5a5aULL && out[n + 1] == out[0], "radix parse base %u count %llu", dp.base,
              (unsigned long long)count);
    ++cases;
    if (count <= 2000) {
        std::vector<limb> want(n, 0);
        for (uint8_t c : digits) {
            uint64_t carry = dp.decode[c];
            for (auto &v : want) {
                const u128 t = u128(v) * dp.base + carry;
                v = limb(t);
                carry = uint64_t(t >> 64);
            }
            CHECK(!carry);
        }
        CHECK_MSG(!memcmp(want.data(), out.data() + 1, n * 8), "radix parse exact base %u count %llu", dp.base,
                  (unsigned long long)count);
        ++exact_cases;
    } else {
        for (int k = 0; k < 2; ++k) {
            const uint64_t p = oracle::random_prime61(prime_state);
            CHECK_MSG(oracle::mod_words(out.data() + 1, n, p) == mod_digits(digits, dp, p), "radix parse residue base %u count %llu",
                      dp.base, (unsigned long long)count);
        }
        ++modular_cases;
    }
    if (count >= 2 && (count < 400 || R.below(4) == 0)) {   // an invalid byte
        std::vector<uint8_t> broken(digits);
        const uint64_t at = R.below(unsigned(std::min<uint64_t>(count, 1u << 30)));
        uint8_t bad = 0;
        while (dp.decode[bad] != 0xff) ++bad;
        broken[at] = bad;
        const uint64_t b2 = radix_parse_int_bytes(dp.base, count, rule);
        sbn4::frame g(guard + guard_room - b2, b2);
        CHECK(!radix_parse_int(sbn4::exec{g}, out.data() + 1, broken.data(), count, dp, rule) &&
              radix_first_invalid(broken.data(), count, dp) == at && g.used() == 0);
        ++invalid_cases;
    }
}

std::vector<uint8_t> make(uint64_t count, unsigned pattern, const cr::DigitPlan &dp) {
    std::vector<uint8_t> d(count);
    for (uint64_t j = 0; j < count; ++j) {
        unsigned v;
        switch (pattern % 4) {
        case 0: v = unsigned(R() % dp.base); break;
        case 1: v = 0; break;
        case 2: v = dp.base - 1; break;
        default: v = j < count / 2 ? 0 : unsigned(R() % dp.base); break;   // leading zeros
        }
        d[j] = dp.encode[v];
    }
    return d;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan;
    for (unsigned base : {3u, 5u, 7u, 10u, 12u, 36u, 63u}) {
        cr::DigitPlan values{}, text{};
        CHECK(cr::digit_plan_init(values, base, nullptr));
        CHECK(cr::digit_plan_init(text, base, reinterpret_cast<const uint8_t *>(alphabet)));
        for (uint64_t count = 1; count <= 300; ++count)
            one(make(count, unsigned(count), count % 2 ? values : text), count % 2 ? values : text);
        for (int i = 33; i <= (slow ? 64 : 80); ++i) {   // quarter octaves 2^8.25 .. 2^20 digits
            const uint64_t count = uint64_t(std::llround(std::pow(2.0, i / 4.0)));
            if (count > (uint64_t(1) << 18) && base != 10 && base != 63) continue;
            for (unsigned pattern = 0; pattern < (count < 20000 ? 4u : 1u); ++pattern) one(make(count, pattern, text), text);
        }
    }
    std::printf("radix_parse_gate: %u parses (%u exact, %u by residues), %u invalid bytes located; %.2f s\n", cases, exact_cases,
                modular_cases, invalid_cases, gate::seconds() - t0);
    CHECK(exact_cases && modular_cases && invalid_cases);
    return gate::finish("radix_parse_gate");
}
