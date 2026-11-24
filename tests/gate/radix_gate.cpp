// SPDX-License-Identifier: LGPL-3.0-or-later
// The radix API (api/radix.hpp; docs/design/radix.md sections 1 and 7) on dyadic numbers X = M 2^e: bases 2, 3, 4, 7,
// 8, 10, 16, 32, 36, 63, 64, digit values and the conventional alphabet; exponents from 130 to beyond -64 limbs (whole
// limbs, odd bit counts, fractions with leading zero limbs, digits that are all zero). The references are the gate's own
// limb loops (tests/support/oracle, no library code): the integer area by repeated division by the base, the fraction by
// repeated multiplication of frac(X) 2^fb by the base.
//   EXACT format: every byte of both areas, integer_first, result.fraction_digits = the layout's.
//   ENCLOSED format: the certified prefix c is that of floor(v b^c) for both ends of [X, X + 2^e) (the digits of
//   floor(M b^c / 2^fb) and of ceil((M + 1) b^c / 2^fb) - 1 agree with the output); inputs placed just below and just
//   above digit boundaries reach both strip rules, and random inputs keep every digit.
//   parse: M = floor(value 2^bits) against Horner, shift and repeated division, both bit codecs and trees; invalid bytes
//   located; the round trip parse(format(X)) = M in even bases with enough digits.
// Each call in a frame of exactly the quote ending at a PROT_NONE page, nothing allocated, the frame rewound, the output
// within its layout; a frame one byte short is insufficient with the output untouched; refused shapes are unsupported.
#include "api/radix.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cmath>
#include <sched.h>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
namespace cr = sbn4::core::radix;
using u128 = unsigned __int128;
using vec = std::vector<limb>;
gate::rng R(0x7ad1c5);
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 28;
unsigned exact_cases, enclosed_cases, enclosed_cut, parse_cases, round_trips, invalid_cases, team_plans;

vec trim(vec a) {
    while (a.size() > 1 && !a.back()) a.pop_back();
    return a;
}
bool is_zero(const vec &a) {
    for (auto v : a)
        if (v) return false;
    return true;
}
// a 2^k (k >= 0) or floor(a 2^k) (k < 0)
vec shifted(const vec &a, int64_t k) {
    vec r(a.size() + (k > 0 ? size_t(k / 64) + 1 : 0), 0);
    for (size_t i = 0; i < a.size(); ++i)
        for (unsigned b = 0; b < 64; ++b) {
            if (!(a[i] >> b & 1)) continue;
            const int64_t at = int64_t(64 * i + b) + k;
            if (at >= 0) r[size_t(at / 64)] |= limb(1) << (at % 64);
        }
    return r;
}
// a mod 2^k
vec low_bits(vec a, uint64_t k) {
    for (size_t i = 0; i < a.size(); ++i) {
        if (64 * i >= k) a[i] = 0;
        else if (64 * i + 64 > k) a[i] &= (limb(1) << (k % 64)) - 1;
    }
    return a;
}
unsigned div_small(vec &a, unsigned d) {
    u128 rem = 0;
    for (size_t i = a.size(); i-- > 0;) {
        const u128 cur = rem << 64 | a[i];
        a[i] = limb(cur / d);
        rem = cur % d;
    }
    return unsigned(rem);
}
void mul_small(vec &a, unsigned d) {
    const limb c = oracle::mul_1(a.data(), a.data(), a.size(), d, 0, false);
    if (c) a.push_back(c);
}
void add_small(vec &a, limb v) {
    const limb c = oracle::mul_1(a.data(), a.data(), a.size(), 1, v, false);
    if (c) a.push_back(c);
}
// The first n digits of y / 2^fb (y < 2^fb), and floor(y b^n / 2^fb) itself.
std::vector<unsigned> fraction_digits(vec y, uint64_t fb, uint64_t n, unsigned base) {
    std::vector<unsigned> d;
    y.resize(size_t(fb / 64) + 2, 0);
    const size_t w = size_t(fb / 64);
    const unsigned s = unsigned(fb % 64);
    for (uint64_t j = 0; j < n; ++j) {
        mul_small(y, base);
        y.resize(size_t(fb / 64) + 2, 0);
        d.push_back(unsigned(s ? y[w] >> s | y[w + 1] << (64 - s) : y[w]));   // y < base 2^fb
        y[w] = s ? y[w] & ((limb(1) << s) - 1) : 0;
        y[w + 1] = 0;
    }
    return d;
}
// a b^n
vec times_power(vec a, unsigned base, uint64_t n) {
    for (uint64_t j = 0; j < n; ++j) mul_small(a, base);
    return a;
}

struct frame_run {
    uint64_t bytes;
    sbn4::frame f;
    explicit frame_run(uint64_t b) : bytes(b), f(guard + guard_room - b, b) {}
};

const uint8_t *alphabet_of(unsigned base, bool use, uint8_t (&table)[64]) {
    if (!use) return nullptr;
    sbn4::radix_alphabet(base, table);
    return table;
}
unsigned value_of(uint8_t byte, const uint8_t *alphabet) {
    if (!alphabet) return byte;
    for (unsigned v = 0; v < 64; ++v)
        if (alphabet[v] == byte) return v;
    return 0xff;
}

// One format of M 2^e: EXACT checked digit by digit, ENCLOSED by the two ends of the interval.
void format_one(const vec &M, int64_t e, uint64_t D, unsigned base, sbn4::radix_mode mode, bool use_alphabet) {
    using namespace sbn4;
    uint8_t table[64];
    const uint8_t *alphabet = alphabet_of(base, use_alphabet, table);
    const format_shape s{base, M.size(), e, D, mode};
    const format_layout l = format_layout_of(s);
    plan::format_plan p;
    const status st = plan::format_query(s, alphabet, plan::mul_limits{0, 1}, p);
    CHECK_MSG(st.ok() && p.frame_bytes <= guard_room, "radix format query base %u limbs %zu e %lld", base, M.size(), (long long)e);
    CHECK(p.layout.bytes == l.bytes && p.layout.integer_digits == l.integer_digits && l.integer_digits % 64 == 0);
    std::vector<uint8_t> out(l.bytes + 2, 0xc3);
    format_result r;
    {
        frame_run fr(p.frame_bytes);
        allocation_watch_start();
        const status s2 = format(exec{fr.f}, out.data() + 1, r, M.data(), s, alphabet);
        CHECK(allocation_watch_stop() == 0 && s2.ok() && fr.f.used() == 0);
    }
    CHECK(out[0] == 0xc3 && out[l.bytes + 1] == 0xc3);
    const uint8_t *o = out.data() + 1;
    // the integer area
    const uint64_t fb = e < 0 ? uint64_t(-e) : 0;
    vec I = trim(shifted(M, e));
    const bool int_zero = is_zero(I);
    std::vector<unsigned> idig(size_t(l.integer_digits));
    for (uint64_t j = l.integer_digits; j-- > 0;) idig[size_t(j)] = div_small(I, base);
    CHECK_MSG(is_zero(I), "radix format: the integer area holds floor(X) (base %u)", base);
    bool same = true;
    uint64_t first = l.integer_digits;
    for (uint64_t j = 0; j < l.integer_digits; ++j) {
        same = same && value_of(o[j], alphabet) == idig[size_t(j)];
        if (first == l.integer_digits && idig[size_t(j)]) first = j;
    }
    CHECK_MSG(same && r.integer_first == first && (l.integer_digits || int_zero), "radix format int base %u limbs %zu e %lld",
              base, M.size(), (long long)e);
    // the fraction area
    const vec y = low_bits(M, fb);
    const uint8_t *f = o + l.integer_digits;
    if (mode == radix_mode::exact) {
        CHECK(l.fraction_digits == D && r.fraction_digits == D);
        const auto want = fb ? fraction_digits(y, fb, D, base) : std::vector<unsigned>(size_t(D), 0);
        bool ok = true;
        for (uint64_t j = 0; j < D; ++j) ok = ok && value_of(f[j], alphabet) == want[size_t(j)];
        CHECK_MSG(ok, "radix format exact base %u limbs %zu e %lld D %llu", base, M.size(), (long long)e, (unsigned long long)D);
        ++exact_cases;
        return;
    }
    // ENCLOSED: c digits; floor(y b^c / 2^fb) and ceil((y + 1) b^c / 2^fb) - 1 both equal the output's c digits
    const uint64_t c = r.fraction_digits;
    CHECK(c <= l.fraction_digits && l.fraction_digits <= D);
    vec digits_value{0};
    for (uint64_t j = 0; j < c; ++j) {
        mul_small(digits_value, base);
        const unsigned v = value_of(f[j], alphabet);
        CHECK(v < base);
        add_small(digits_value, v);
    }
    digits_value = trim(digits_value);
    const vec lo = trim(shifted(times_power(y, base, c), -int64_t(fb)));
    vec y1 = y;
    add_small(y1, 1);
    const vec top = times_power(y1, base, c);
    vec hi = trim(shifted(top, -int64_t(fb)));                           // floor((y + 1) b^c / 2^fb)
    if (is_zero(low_bits(top, fb))) {                                   // exact: ceil - 1 = floor - 1
        hi.push_back(0);
        for (size_t i = 0; i < hi.size() && hi[i]-- == 0; ++i) {}
        hi = trim(hi);
    }
    CHECK_MSG(lo == digits_value && hi == digits_value, "radix format enclosed base %u limbs %zu e %lld D %llu c %llu", base,
              M.size(), (long long)e, (unsigned long long)D, (unsigned long long)c);
    ++enclosed_cases;
    if (c < l.fraction_digits) ++enclosed_cut;
}

// One parse: M = floor(value 2^bits) against Horner, shift and repeated division; then an invalid byte.
void parse_one(const std::vector<uint8_t> &digits, uint64_t di, uint64_t bits, unsigned base, bool use_alphabet) {
    using namespace sbn4;
    uint8_t table[64];
    const uint8_t *alphabet = alphabet_of(base, use_alphabet, table);
    const uint64_t count = digits.size(), fd = count - di;
    const parse_shape s{base, di, fd, bits};
    const size_t n = parse_limbs_of(s);
    plan::parse_plan p;
    CHECK(plan::parse_query(s, alphabet, plan::mul_limits{0, 1}, p).ok() && p.limbs == n && p.frame_bytes <= guard_room);
    vec out(n + 2, 0x5a5a5a5a5a5a5a5aULL);
    uint64_t bad = 0;
    {
        frame_run fr(p.frame_bytes);
        allocation_watch_start();
        CHECK(parse(exec{fr.f}, out.data() + 1, bad, digits.data(), s, alphabet).ok());
        CHECK(allocation_watch_stop() == 0 && fr.f.used() == 0);
    }
    CHECK(bad == count && out[0] == 0x5a5a5a5a5a5a5a5aULL && out[n + 1] == out[0]);
    {   // a large frame: the one call's shortcuts (no exact quote for small integers) give the same limbs
        vec again(n + 2, 0x5a5a5a5a5a5a5a5aULL);
        uint64_t bad2 = 0;
        frame_run fr(guard_room);
        CHECK(parse(exec{fr.f}, again.data() + 1, bad2, digits.data(), s, alphabet).ok() && bad2 == count && again == out &&
              fr.f.used() == 0);
    }
    vec N{0};
    for (uint8_t byte : digits) {
        mul_small(N, base);
        add_small(N, value_of(byte, alphabet));
    }
    vec want = shifted(N, int64_t(bits));
    for (uint64_t j = 0; j < fd; ++j) (void)div_small(want, base);
    want = trim(want);
    const vec got = trim(vec(out.begin() + 1, out.begin() + 1 + long(n)));
    CHECK_MSG(got == want, "radix parse base %u di %llu fd %llu bits %llu", base, (unsigned long long)di, (unsigned long long)fd,
              (unsigned long long)bits);
    ++parse_cases;
    if (count >= 1) {
        std::vector<uint8_t> broken(digits);
        const uint64_t at = R.below(unsigned(count));
        broken[at] = alphabet ? uint8_t('*') : uint8_t(base);
        frame_run fr(p.frame_bytes);
        CHECK(parse(exec{fr.f}, out.data() + 1, bad, broken.data(), s, alphabet).ok() && bad == at);
        ++invalid_cases;
    }
}

vec random_limbs(size_t n, unsigned pattern) {
    vec a(n);
    for (auto &v : a) v = pattern % 3 == 1 ? ~limb(0) : R();
    if (pattern % 3 == 2) a.back() = 0;   // a top zero
    return a;
}

}  // namespace

int main() {
    using namespace sbn4;
    const double t0 = gate::seconds();
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const unsigned bases[] = {2, 3, 4, 7, 8, 10, 16, 32, 36, 63, 64};
    unsigned k = 0;
    for (unsigned base : bases)
        for (size_t n : {size_t(1), size_t(2), size_t(3), size_t(5), size_t(9)})
            for (int64_t e : {int64_t(0), int64_t(5), int64_t(64), int64_t(130), int64_t(-1), int64_t(-63), int64_t(-64),
                              int64_t(-65), -int64_t(64 * n) + 3, -int64_t(64 * n), -int64_t(64 * n) - 70, -int64_t(64 * n) * 3})
                for (uint64_t D : {uint64_t(0), uint64_t(1), uint64_t(19), uint64_t(64), uint64_t(100), uint64_t(300)}) {
                    ++k;
                    if (k % 3) continue;   // a third of the grid, rotating over the patterns
                    const vec M = random_limbs(n, k / 3);
                    format_one(M, e, D, base, radix_mode::exact, k % 2);
                    if (e <= 0) format_one(M, e, D, base, radix_mode::enclosed, k % 2 == 0);
                }
    // ENCLOSED next to digit boundaries: M = floor(q 2^fb / b^D) +- small, so X b^D sits just below or above q; one
    // leaf group (to 640 bits, about 190 digits) and several (4000, 20000 bits: about 1200 and 6000 decimal digits,
    // their seams' induction from the certified last group, docs/proofs/exact-integer.md#radix)
    for (unsigned base : {3u, 10u, 36u, 63u})
        for (uint64_t fb : {uint64_t(128), uint64_t(300), uint64_t(640), uint64_t(4000), uint64_t(20000)})
            for (int delta = -2; delta <= 2; ++delta) {
                if (fb > 640 && base != 10 && base != 63 && delta != 0) continue;
                const double lg = std::log2(double(base));
                const uint64_t D = uint64_t(double(fb - 2) / lg) - 8;
                vec q = random_limbs(size_t(D * lg / 64), 0);
                q = trim(q);
                vec M = shifted(q, int64_t(fb));
                for (uint64_t j = 0; j < D; ++j) (void)div_small(M, base);   // floor(q 2^fb / b^D)
                if (delta > 0) add_small(M, limb(delta));
                for (int j = 0; j < -delta; ++j)
                    for (size_t i = 0; i < M.size() && M[i]-- == 0; ++i) {}
                M.resize(size_t((fb + 63) / 64));
                format_one(M, -int64_t(fb), D, base, radix_mode::enclosed, delta & 1);
                format_one(M, -int64_t(fb), D, base, radix_mode::exact, delta & 1);
            }
    // X within a few units of 0 or of 1 at the tree's own 64 F + 8 places, D = 64 F digits (several groups past 640
    // bits): M = k and M = 2^fb - k, k = 1..3 (a group computed below 0 wraps to all b - 1: certified, corrected)
    for (unsigned base : {3u, 10u, 63u})
        for (uint64_t fb : {uint64_t(640), uint64_t(4000), uint64_t(20000)}) {
            const double lg = std::log2(double(base));
            uint64_t D = uint64_t(double(fb - 2) / lg) - 8;
            D -= D % 64;   // D = 64 F
            for (limb k = 1; k <= 3; ++k)
                for (bool top : {false, true}) {
                    vec M(size_t((fb + 63) / 64), 0);
                    if (top) {   // 2^fb - k
                        for (auto &w : M) w = ~limb(0);
                        if (fb % 64) M.back() = (limb(1) << (fb % 64)) - 1;
                        M[0] -= k - 1;
                    } else {
                        M[0] = k;
                    }
                    format_one(M, -int64_t(fb), D, base, radix_mode::enclosed, top);
                    format_one(M, -int64_t(fb), D, base, radix_mode::exact, !top);
                }
        }
    // the serial leaves (integers above 20 limbs, fractions above 32, to about 120) and their edges
    for (unsigned base : {3u, 10u, 63u})
        for (size_t n : {size_t(21), size_t(24), size_t(33), size_t(40), size_t(64), size_t(100), size_t(119), size_t(127)})
            for (bool use : {false, true}) {
                const vec M = random_limbs(n, unsigned(n));
                format_one(M, 0, 0, base, radix_mode::exact, use);
                format_one(M, -int64_t(64 * n), uint64_t(double(64 * n) / std::log2(double(base))), base, radix_mode::exact, use);
                format_one(M, -int64_t(64 * n) - 9, 150, base, radix_mode::exact, use);
            }
    // larger: 300 and 3000 limbs, decimal and base 16
    for (size_t n : {size_t(300), size_t(3000)})
        for (unsigned base : {10u, 16u}) {
            const vec M = random_limbs(n, 0);
            format_one(M, 0, 0, base, radix_mode::exact, true);
            format_one(M, -int64_t(64 * n / 2) - 7, n < 1000 ? 2000 : 200, base, radix_mode::exact, false);
            format_one(M, -int64_t(64 * n / 2) - 7, n < 1000 ? 2000 : 200, base, radix_mode::enclosed, false);
        }
    // parse: both regions, bit codecs and trees
    for (unsigned base : bases)
        for (uint64_t di : {uint64_t(0), uint64_t(1), uint64_t(7), uint64_t(40)})
            for (uint64_t fd : {uint64_t(0), uint64_t(1), uint64_t(9), uint64_t(64), uint64_t(150)})
                for (uint64_t bits : {uint64_t(0), uint64_t(1), uint64_t(63), uint64_t(64), uint64_t(200), uint64_t(700)}) {
                    if (!(di + fd) || (++k % 2)) continue;
                    std::vector<uint8_t> d(size_t(di + fd));
                    const bool use = k % 4 == 0;
                    uint8_t table[64];
                    const uint8_t *alphabet = alphabet_of(base, use, table);
                    for (auto &c : d) {
                        const unsigned v = k % 7 == 0 ? base - 1 : unsigned(R() % base);
                        c = alphabet ? alphabet[v] : uint8_t(v);
                    }
                    parse_one(d, di, bits, base, use);
                }
    // round trip in even bases: parse(format(X)) = M with D >= fb / t digits
    for (unsigned base : {2u, 4u, 10u, 12u, 36u, 64u})
        for (size_t n : {size_t(1), size_t(4), size_t(40)})
            for (int64_t e : {int64_t(0), int64_t(-70), -int64_t(64 * n), -int64_t(64 * n) - 5}) {
                const vec M = random_limbs(n, 0);
                const unsigned t = unsigned(__builtin_ctz(base));
                const uint64_t fb = e < 0 ? uint64_t(-e) : 0, D = (fb + t - 1) / t;
                const format_shape s{base, n, e, D, radix_mode::exact};
                const format_layout l = format_layout_of(s);
                plan::format_plan fp;
                CHECK(plan::format_query(s, nullptr, plan::mul_limits{0, 1}, fp).ok());
                std::vector<uint8_t> out(l.bytes);
                format_result r;
                {
                    frame_run fr(fp.frame_bytes);
                    CHECK(format(exec{fr.f}, out.data(), r, M.data(), s).ok());
                }
                std::vector<uint8_t> text(out.begin() + long(r.integer_first), out.begin() + long(l.integer_digits + D));
                const uint64_t di = l.integer_digits - r.integer_first;
                const parse_shape ps{base, di, D, fb};
                plan::parse_plan pp;
                CHECK(plan::parse_query(ps, nullptr, plan::mul_limits{0, 1}, pp).ok());
                vec back(pp.limbs);
                uint64_t bad = 0;
                if (!text.empty()) {
                    frame_run fr(pp.frame_bytes);
                    CHECK(parse(exec{fr.f}, back.data(), bad, text.data(), ps).ok() && bad == text.size());
                } else {
                    std::fill(back.begin(), back.end(), 0);
                }
                CHECK_MSG(trim(back) == trim(M), "radix round trip base %u limbs %zu e %lld", base, n, (long long)e);
                ++round_trips;
            }
    // the ENCLOSED certificate on synthetic digits (decimal, b^8 = 10^8): the predecessor rule (guard digits 0) cannot be
    // reached end to end, as it needs the tree's +1 error across a boundary
    {
        cr::DigitPlan dp;
        CHECK(cr::digit_plan_init(dp, 10, nullptr));
        const uint64_t b8 = 100000000;
        uint8_t d[64] = {1, 2, 3};   // 1 2 3 0 0 ... 0
        CHECK(plan::radix_enclosed_digits(d, 64, 1, 0, dp) == 2);             // predecessor: 1 2 2 9 9 ... -> "1 2"
        CHECK(plan::radix_enclosed_digits(d, 64, 1, 1, dp) == 64);
        CHECK(plan::radix_enclosed_digits(d, 64, 1, b8 - 4, dp) == 64);        // h = 3 at D = 64 F
        CHECK(plan::radix_enclosed_digits(d, 64, 1, b8 - 3, dp) == 63);        // successor of ...0: the last digit goes
        uint8_t z[64] = {};
        CHECK(plan::radix_enclosed_digits(z, 64, 1, 0, dp) == 64);             // all zero: no predecessor
        uint8_t n9[64];
        std::memset(n9, 9, 64);
        CHECK(plan::radix_enclosed_digits(n9, 64, 1, b8 - 1, dp) == 64);       // all b - 1: no successor below floor(X) + 1
        n9[10] = 4;
        CHECK(plan::radix_enclosed_digits(n9, 64, 1, b8 - 1, dp) == 10);       // ... 4 9 9 ... 9 -> the 4 and the 9s go
        uint8_t m[64] = {5, 5, 5};                                            // D = 56 < 64 F (h = 2): guard digits from out
        std::memset(m + 56, 9, 8);
        m[63] = 7;                                                            // 9999997 = b^8 - 3: no cut
        CHECK(plan::radix_enclosed_digits(m, 56, 1, 0, dp) == 56);
        m[63] = 8;                                                            // b^8 - 2: the successor
        CHECK(plan::radix_enclosed_digits(m, 56, 1, 0, dp) == 55);            // successor of ...0: the last digit goes
        std::memset(m + 56, 0, 8);
        CHECK(plan::radix_enclosed_digits(m, 56, 1, 123, dp) == 2);           // guard 0 from out: the predecessor
        std::memset(m + 56, 0, 4);
        m[60] = 1;
        CHECK(plan::radix_enclosed_digits(m, 60, 1, 0, dp) == 60);            // 4 from out, 4 from g = 0: guard 10000
    }
    // plans on a team (plan/radix.cpp narrowed): a plan of fewer threads than e.team's ranks runs on its own width, in
    // its frame, and gives the one-rank bytes and limbs
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        const unsigned w = cpus.size() >= 4 ? 4 : unsigned(cpus.size());
        if (w >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            team_options to;
            to.cpus = cpus.data();
            to.width = w;
            std::vector<uint8_t> store(team_storage_bytes(to));
            team *tm = nullptr;
            CHECK(team_prepare(&tm, to, store.data(), store.size()).ok());
            const vec M = random_limbs(3000, 0);
            const format_shape fs{10, 3000, -64 * 1500, 30000, radix_mode::exact};
            std::vector<uint8_t> text(40000);
            for (auto &c : text) c = uint8_t(R() % 10);
            const parse_shape ps{10, 30000, 10000, 1000};
            for (unsigned threads : {1u, 2u, w}) {
                plan::format_plan fp;
                plan::parse_plan pp;
                CHECK(plan::format_query(fs, nullptr, plan::mul_limits{0, threads}, fp).ok() && fp.threads == threads);
                CHECK(plan::parse_query(ps, nullptr, plan::mul_limits{0, threads}, pp).ok() && pp.threads == threads);
                static std::vector<uint8_t> out1;
                static vec limbs1;
                std::vector<uint8_t> out(fp.layout.bytes);
                vec limbs(size_t(pp.limbs));
                {
                    frame_run fr(fp.frame_bytes);
                    (void)plan::format_execute(fp, exec{fr.f, team_view{tm, 0, w}}, out.data(), M.data());
                    CHECK(fr.f.used() == 0);
                }
                {
                    frame_run fr(pp.frame_bytes);
                    CHECK(plan::parse_execute(pp, exec{fr.f, team_view{tm, 0, w}}, limbs.data(), text.data()) == text.size());
                    CHECK(fr.f.used() == 0);
                }
                if (threads == 1) out1 = out, limbs1 = limbs;
                CHECK_MSG(out == out1 && limbs == limbs1, "radix on a team: plan of %u threads on %u ranks", threads, w);
                ++team_plans;
            }
            team_destroy(tm);
        }
    }
    // refusals: unsupported shapes, a repeated alphabet byte, a frame one byte short
    {
        plan::format_plan fp;
        CHECK(plan::format_query(format_shape{1, 1, 0, 0, radix_mode::exact}, nullptr, plan::mul_limits{}, fp).c == code::unsupported);
        CHECK(plan::format_query(format_shape{65, 1, 0, 0, radix_mode::exact}, nullptr, plan::mul_limits{}, fp).c == code::unsupported);
        CHECK(plan::format_query(format_shape{10, 1, 3, 5, radix_mode::enclosed}, nullptr, plan::mul_limits{}, fp).c == code::unsupported);
        CHECK(plan::format_query(format_shape{10, (uint64_t(1) << 30) + 1, 0, 0, radix_mode::exact}, nullptr, plan::mul_limits{}, fp).about ==
              subject::size_limit);
        uint8_t twice[64];
        radix_alphabet(10, twice);
        twice[3] = twice[7];
        CHECK(plan::format_query(format_shape{10, 1, 0, 0, radix_mode::exact}, twice, plan::mul_limits{}, fp).c == code::unsupported);
        const vec M = random_limbs(400, 0);
        const format_shape s{10, 400, -64 * 200, 3000, radix_mode::exact};
        CHECK(plan::format_query(s, nullptr, plan::mul_limits{}, fp).ok() && fp.frame_bytes > 0);
        std::vector<uint8_t> out(fp.layout.bytes, 0x77);
        format_result r;
        frame_run fr(fp.frame_bytes - 1);
        const status st = format(exec{fr.f}, out.data(), r, M.data(), s);
        CHECK(st.c == code::insufficient && st.about == subject::memory_bytes && st.needed == fp.frame_bytes);
        bool untouched = true;
        for (auto c : out) untouched = untouched && c == 0x77;
        CHECK(untouched);
        // tight memory_bytes budget ladder in format_query + format_dyadic fallback
        const vec Mb = random_limbs(3000, 0);
        const format_shape sb{10, 3000, -64 * 1500, 30000, radix_mode::exact};
        plan::format_plan fp_unlim{}, fp_min{};
        CHECK(plan::format_query(sb, nullptr, plan::mul_limits{0, 1}, fp_unlim).ok());
        const status st_low = plan::format_query(sb, nullptr, plan::mul_limits{1, 1}, fp_min);
        CHECK(st_low.c == code::insufficient && st_low.about == subject::memory_bytes &&
              st_low.needed > 0 && st_low.needed <= fp_unlim.frame_bytes);
        CHECK(plan::format_query(sb, nullptr, plan::mul_limits{st_low.needed, 1}, fp_min).ok() &&
              fp_min.frame_bytes == st_low.needed);
        std::vector<uint8_t> out_u(fp_unlim.layout.bytes), out_m(fp_min.layout.bytes), out_d(fp_min.layout.bytes);
        {
            frame_run fr_u(fp_unlim.frame_bytes);
            (void)plan::format_execute(fp_unlim, exec{fr_u.f}, out_u.data(), Mb.data());
            CHECK(fr_u.f.used() == 0);
        }
        {
            frame_run fr_m(fp_min.frame_bytes);
            allocation_watch_start();
            (void)plan::format_execute(fp_min, exec{fr_m.f}, out_m.data(), Mb.data());
            CHECK(allocation_watch_stop() == 0 && fr_m.f.used() == 0 && out_m == out_u);
        }
        {
            frame_run fr_d(fp_min.frame_bytes);
            format_result rd{};
            allocation_watch_start();
            CHECK(format(exec{fr_d.f}, out_d.data(), rd, Mb.data(), sb).ok());
            CHECK(allocation_watch_stop() == 0 && fr_d.f.used() == 0 && out_d == out_u);
        }
    }
    std::printf("radix_gate: %u exact formats, %u enclosed (%u cut short), %u parses, %u round trips, %u invalid bytes "
                "located, %u plans on a team; %.2f s\n", exact_cases, enclosed_cases, enclosed_cut, parse_cases, round_trips,
                invalid_cases, team_plans, gate::seconds() - t0);
    CHECK(exact_cases && enclosed_cases && enclosed_cut && parse_cases && round_trips && invalid_cases);
    return gate::finish("radix_gate");
}
