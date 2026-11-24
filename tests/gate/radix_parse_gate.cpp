// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer parsing (plan/radix_parse.hpp; docs/design/radix.md section 4): the value of `count` digits against Horner
// with u128 loops (to 2000 digits) and, beyond, against Horner modulo two fresh 61-bit primes (the digit string's residue
// computed from the bytes, the result's by oracle::mod_words), with its limbs within radix_int_limbs. Bases 3, 5, 7, 10,
// 12, 36, 63 with digit values, decimal ASCII and an alphabet; every count 1..300, then quarter octaves to 2^20 digits;
// random digits, all zero, all b - 1, leading zeros. Each call in a frame of exactly radix_parse_int_bytes ending at a
// PROT_NONE page, nothing allocated, the frame rewound. Invalid bytes: false, and radix_first_invalid finds the first.
// Fixed-point parsing (radix_parse_fraction): M = floor(value 2^bits) against the integer N of all digits times 2^bits,
// divided by the base f times (u128 loops) to 600 digits and 4096 bits, beyond by N 2^bits - M b^f in [0, b^f) with
// the oracle product; integer digits 0..3000, fractions 1..60000 digits, bits from 1 to four times the digits' and
// below t f (the right-shift branch); random digits, all zero, all b - 1, the truncated expansions of j / 2^k (exact
// where the base is even) with the last digit stepped down and a digit 1 appended (just below and above a boundary).
#include "plan/radix_parse.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <sched.h>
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
unsigned cases, exact_cases, modular_cases, invalid_cases, fixed_cases, fixed_exact, fixed_bound;
using vec = std::vector<limb>;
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

// The integer of digits[0 .. count) in `limbs` limbs, by Horner in chunks (base^k < 2^64).
vec horner(const uint8_t *d, uint64_t count, const cr::DigitPlan &dp, size_t limbs) {
    vec x(limbs, 0);
    size_t used = 1;
    for (uint64_t j = 0; j < count;) {
        uint64_t mult = 1, chunk = 0;
        for (; j < count && mult <= ~uint64_t(0) / dp.base; ++j) chunk = chunk * dp.base + dp.decode[d[j]], mult *= dp.base;
        const limb c = oracle::mul_1(x.data(), x.data(), used, mult, chunk, false);
        if (c) {
            CHECK(used < limbs);
            x[used++] = c;
        }
    }
    return x;
}
vec shifted(const vec &a, uint64_t bits, size_t limbs) {
    vec r(limbs, 0);
    const size_t off = size_t(bits / 64);
    const unsigned k = unsigned(bits % 64);
    for (size_t i = 0; i < a.size(); ++i) {
        if (!a[i]) continue;
        CHECK(off + i + (k ? 1 : 0) < limbs || (off + i < limbs && !(k && a[i] >> (64 - k))));
        r[off + i] |= a[i] << k;
        if (k && a[i] >> (64 - k)) r[off + i + 1] |= a[i] >> (64 - k);
    }
    return r;
}

void fixed(const std::vector<uint8_t> &digits, uint64_t di, uint64_t bits, const cr::DigitPlan &dp) {
    using namespace sbn4::plan;
    const uint64_t count = digits.size(), f = count - di;
    const mul_rule rule{&default_tuning(), 1, false};
    const size_t n = radix_parse_fraction_limbs(dp.base, di, bits);
    const uint64_t bytes = radix_parse_fraction_bytes(dp.base, di, f, bits, rule);
    CHECK(bytes <= guard_room);
    vec out(n + 2, 0x5a5a5a5a5a5a5a5aULL);
    sbn4::frame fr(guard + guard_room - bytes, bytes);
    allocation_watch_start();
    const bool ok = radix_parse_fraction(sbn4::exec{fr}, out.data() + 1, digits.data(), di, f, bits, dp, rule);
    CHECK(allocation_watch_stop() == 0 && fr.used() == 0);
    CHECK_MSG(ok && out[0] == 0x5a5a5a5a5a5a5a5aULL && out[n + 1] == out[0], "radix parse fixed base %u di %llu f %llu bits %llu",
              dp.base, (unsigned long long)di, (unsigned long long)f, (unsigned long long)bits);
    const vec M(out.begin() + 1, out.begin() + 1 + n);
    const size_t nl = size_t((count * 6 + 63) / 64 + 1), ul = nl + size_t(bits / 64) + 2;
    const vec U = shifted(horner(digits.data(), count, dp, nl), bits, ul);   // N 2^bits
    if (count <= 600 && bits <= 4096) {
        vec q(U);
        for (uint64_t j = 0; j < f; ++j) {
            u128 rem = 0;
            for (size_t i = q.size(); i-- > 0;) {
                const u128 cur = rem << 64 | q[i];
                q[i] = limb(cur / dp.base);
                rem = cur % dp.base;
            }
        }
        bool same = true;
        for (size_t i = 0; i < q.size(); ++i) same = same && q[i] == (i < n ? M[i] : 0);
        for (size_t i = q.size(); i < n; ++i) same = same && !M[i];
        CHECK_MSG(same, "radix parse fixed exact base %u di %llu f %llu bits %llu", dp.base, (unsigned long long)di,
                  (unsigned long long)f, (unsigned long long)bits);
        ++fixed_exact;
    } else {   // 0 <= N 2^bits - M b^f < b^f
        std::vector<uint8_t> one(f + 1, dp.encode[0]);
        one[0] = dp.encode[1];
        const vec P = horner(one.data(), f + 1, dp, size_t((f + 1) * 6 / 64 + 2));
        vec T(n + P.size(), 0);
        oracle::mul(T.data(), M.data(), n, P.data(), P.size());
        const size_t w = std::max(T.size(), U.size());
        vec Ue(U), Te(T), R(w, 0);
        Ue.resize(w, 0), Te.resize(w, 0);
        const bool below = oracle::sub_n(R.data(), Ue.data(), Te.data(), w, 0) == 0;
        vec Pe(P);
        Pe.resize(w, 0);
        vec D(w, 0);
        const bool under = oracle::sub_n(D.data(), R.data(), Pe.data(), w, 0) == 1;
        CHECK_MSG(below && under, "radix parse fixed bound base %u di %llu f %llu bits %llu", dp.base, (unsigned long long)di,
                  (unsigned long long)f, (unsigned long long)bits);
        ++fixed_bound;
    }
    ++fixed_cases;
    if (count >= 2 && (count < 200 || R.below(4) == 0)) {   // an invalid byte, either region
        std::vector<uint8_t> broken(digits);
        const uint64_t at = R.below(unsigned(std::min<uint64_t>(count, 1u << 30)));
        uint8_t bad = 0;
        while (dp.decode[bad] != 0xff) ++bad;
        broken[at] = bad;
        sbn4::frame g(guard + guard_room - bytes, bytes);
        CHECK(!radix_parse_fraction(sbn4::exec{g}, out.data() + 1, broken.data(), di, f, bits, dp, rule) &&
              radix_first_invalid(broken.data(), count, dp) == at && g.used() == 0);
        ++invalid_cases;
    }
}
// f digits of the truncated expansion of j / 2^k (k <= 64), after di digits of an integer part; variant 1 steps the last
// digit down (when nonzero), 2 appends a digit 1.
std::vector<uint8_t> expansion(uint64_t di, uint64_t f, uint64_t j, unsigned k, unsigned variant, const cr::DigitPlan &dp) {
    std::vector<uint8_t> d;
    for (uint64_t i = 0; i < di; ++i) d.push_back(dp.encode[R() % dp.base]);
    const u128 mask = (u128(1) << k) - 1;
    u128 x = u128(j) & mask;
    for (uint64_t i = 0; i < f; ++i) {
        x *= dp.base;
        d.push_back(dp.encode[unsigned(x >> k)]);
        x &= mask;
    }
    if (variant == 1 && dp.decode[d.back()]) d.back() = dp.encode[dp.decode[d.back()] - 1];
    if (variant == 2) d.push_back(dp.encode[1]);
    return d;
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

// A team (section 8): the forked trees on w ranks give the one-rank limbs, integers and fractions, each in a frame of
// exactly its quote on w ranks.
unsigned team_cases;
void on_team(sbn4::team *tm, unsigned w, const cr::DigitPlan &dp) {
    using namespace sbn4::plan;
    const mul_rule one_rank{&default_tuning(), 1, false}, ranks{&default_tuning(), w, false};
    for (uint64_t count : {uint64_t(30000), uint64_t(200000), uint64_t(600000)}) {
        if (gate::tsan && count > 200000) break;   // the race detector: the forks, at smaller sizes
        const std::vector<uint8_t> d = make(count, 0, dp);
        for (int fraction = 0; fraction < 2; ++fraction) {
            const uint64_t di = fraction ? 0 : count, fd = fraction ? count : 0, bits = fraction ? count * 3 : 0;
            const size_t n = radix_parse_fraction_limbs(dp.base, di, bits);
            std::vector<limb> out[2] = {std::vector<limb>(n), std::vector<limb>(n)};
            for (int pass = 0; pass < 2; ++pass) {
                const mul_rule &rule = pass ? ranks : one_rank;
                const uint64_t bytes = radix_parse_fraction_bytes(dp.base, di, fd, bits, rule);
                CHECK(bytes <= guard_room);
                sbn4::frame f(guard + guard_room - bytes, bytes);
                const sbn4::exec e = pass ? sbn4::exec{f, sbn4::team_view{tm, 0, w}} : sbn4::exec{f};
                CHECK(radix_parse_fraction(e, out[pass].data(), d.data(), di, fd, bits, dp, rule) && f.used() == 0);
            }
            CHECK_MSG(out[0] == out[1], "radix parse on %u ranks, %llu digits, fraction %d", w, (unsigned long long)count, fraction);
            ++team_cases;
        }
    }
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
    for (unsigned base : {3u, 5u, 7u, 10u, 12u, 36u, 63u}) {   // fixed point
        cr::DigitPlan values{}, text{};
        CHECK(cr::digit_plan_init(values, base, nullptr));
        CHECK(cr::digit_plan_init(text, base, reinterpret_cast<const uint8_t *>(alphabet)));
        const double lg = std::log2(double(base));
        for (uint64_t f = 1; f <= 60; ++f)
            for (uint64_t di : {0u, 2u}) {
                const uint64_t matched = uint64_t(std::ceil(double(f) * lg));
                for (uint64_t bits : {f % 70 + 1, matched + (f % 3) * 32, 64 * (f % 5 + 1)})
                    fixed(make(di + f, unsigned(f + bits), f % 2 ? values : text), di, bits, f % 2 ? values : text);
            }
        for (unsigned k = 1; k <= 64; k += (k < 8 ? 1 : 7))
            for (unsigned variant = 0; variant < 3; ++variant) {
                const uint64_t j = (R() | 1) & (k == 64 ? ~uint64_t(0) : (uint64_t(1) << k) - 1);
                const uint64_t f = k + 3;   // past the terminating length of an even base (t >= 1)
                for (uint64_t bits : {uint64_t(k), uint64_t(k) + 5, uint64_t(k) + 64})
                    fixed(expansion(variant, f, j, k, variant, text), variant, bits, text);
            }
        for (int i = 28; i <= 44; ++i) {   // quarter octaves 2^7 .. 2^11 digits
            const uint64_t f = uint64_t(std::llround(std::pow(2.0, i / 4.0)));
            const uint64_t matched = uint64_t(std::ceil(double(f) * lg));
            fixed(make(f + (i % 2 ? 100 : 0), 0, text), i % 2 ? 100 : 0, matched + 64, text);
            fixed(make(f, unsigned(i), text), 0, matched / 3 + 1, text);
        }
    }
    {
        cr::DigitPlan ascii{};
        CHECK(cr::digit_plan_init(ascii, 10, reinterpret_cast<const uint8_t *>(alphabet)));
        for (uint64_t f : {5000u, 20000u, 60000u}) fixed(make(f, 0, ascii), 0, uint64_t(std::ceil(f * std::log2(10.0))) + 64, ascii);
        fixed(make(3000 + 12000, 0, ascii), 3000, 40000, ascii);
        fixed(make(20000, 3, ascii), 0, 100, ascii);     // bits << t f: the right shift
        fixed(make(5000, 0, ascii), 0, 66439, ascii);    // bits ~ 4 f log2 10
    }
    {   // plan/radix.cpp parse_dyadic: integers of at most 8192 digits skip the exact quote with 64 KB of room
        const sbn4::plan::mul_rule rule{&sbn4::plan::default_tuning(), 1, false};
        uint64_t most = 0;
        for (unsigned base = 3; base < 64; ++base) {
            if (!(base & (base - 1))) continue;
            for (uint64_t count = 1; count <= 8192; count += count < 300 ? 1 : 11)
                most = std::max(most, sbn4::plan::radix_parse_int_bytes(base, count, rule));
            most = std::max(most, sbn4::plan::radix_parse_int_bytes(base, 8192, rule));
        }
        CHECK_MSG(most <= 65536, "radix parse: the small integers' quote %llu above the one call's 64 KB", (unsigned long long)most);
    }
    if (!gate::asan) {   // teams of 2, 3 and 4 ranks (the gate's CPUs)
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        const unsigned most = cpus.size() >= 4 ? 4 : unsigned(cpus.size());
        if (most >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            sbn4::team_options to;
            to.cpus = cpus.data();
            to.width = most;
            std::vector<uint8_t> store(sbn4::team_storage_bytes(to));
            sbn4::team *tm = nullptr;
            CHECK(sbn4::team_prepare(&tm, to, store.data(), store.size()).ok());
            cr::DigitPlan dec{}, b36{};
            CHECK(cr::digit_plan_init(dec, 10, reinterpret_cast<const uint8_t *>("0123456789")));
            CHECK(cr::digit_plan_init(b36, 36, reinterpret_cast<const uint8_t *>(alphabet)));
            for (unsigned w = 2; w <= most; ++w) on_team(tm, w, w == 3 ? b36 : dec);
            sbn4::team_destroy(tm);
        }
    }
    std::printf("radix_parse_gate: %u parses (%u exact, %u by residues), %u fixed point (%u exact, %u by the bound), %u invalid "
                "bytes located, %u on teams; %.2f s\n", cases, exact_cases, modular_cases, fixed_cases, fixed_exact, fixed_bound,
                invalid_cases, team_cases, gate::seconds() - t0);
    CHECK(exact_cases && modular_cases && invalid_cases && fixed_exact && fixed_bound);
    return gate::finish("radix_parse_gate");
}
