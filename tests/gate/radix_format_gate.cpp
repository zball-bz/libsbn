// SPDX-License-Identifier: LGPL-3.0-or-later
// Fraction formatting (plan/radix_format.hpp; docs/design/radix.md section 3): the digits of f = y / B^yn are exactly
// floor(f b^D) (EXACT). To 30000 digits against digits extracted with u128 loops (y times b, carry out); beyond, the
// digit string N (by plan::radix_parse_int, its own gate) satisfies N B^yn <= y b^D < (N + 1) B^yn, b^D by squares
// with sbn4::mul in this file. Bases 3, 5, 7, 10, 12, 36, 63 with digit values, decimal ASCII and an alphabet; every
// D 1..200 (and 64 F +- 1), quarter octaves to 2^20 digits for decimal; fractions random, all ones, zero, single bits,
// terminating (low limbs zero) and within one unit of a terminating base-b fraction on both sides (the certification
// and the seams' carries). Each call in a frame of exactly radix_format_fraction_bytes ending at a PROT_NONE page,
// nothing allocated, the frame rewound; the bytes past D untouched by the check (the call may write 64 F).
#include "api/mul.hpp"
#include "plan/radix_format.hpp"
#include "plan/radix_parse.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include "support/oracle.hpp"
#include "team/team.hpp"
#include <cmath>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

namespace {

using sbn4::core::limb;
namespace cr = sbn4::core::radix;
using u128 = unsigned __int128;
using vec = std::vector<limb>;
gate::rng R(0xf0a7);
sbn4::region reg;
uint8_t *guard = nullptr;
constexpr size_t guard_room = size_t(1) << 29;
unsigned cases, exact_cases, bound_cases, int_cases;
const char alphabet[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+";

uint64_t mul_1(limb *x, size_t n, uint64_t m) {
    uint64_t carry = 0;
    for (size_t j = 0; j < n; ++j) {
        const u128 t = u128(x[j]) * m + carry;
        x[j] = limb(t);
        carry = uint64_t(t >> 64);
    }
    return carry;
}

vec product(const vec &a, const vec &b) {
    vec p(a.size() + b.size());
    if (a.size() * b.size() <= 250000) oracle::mul(p.data(), a.data(), a.size(), b.data(), b.size());
    else CHECK(sbn4::mul(reg.exec(), p.data(), a.data(), a.size(), b.data(), b.size()).ok());
    return p;
}
vec trim(vec x) {
    while (x.size() > 1 && !x.back()) x.pop_back();
    return x;
}
// base^D by squares and products (independent of plan/radix_powers).
vec power(unsigned base, uint64_t D) {
    vec r{1}, b{base};
    for (uint64_t e = D; e; e >>= 1) {
        if (e & 1) r = trim(product(r, b));
        if (e > 1) b = trim(product(b, b));
    }
    return r;
}
int compare(const vec &x, const vec &y) {
    const vec a = trim(x), b = trim(y);
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t j = a.size(); j-- > 0;)
        if (a[j] != b[j]) return a[j] < b[j] ? -1 : 1;
    return 0;
}

void one(const vec &y, uint64_t D, const cr::DigitPlan &dp) {
    using namespace sbn4::plan;
    const size_t yn = y.size();
    const mul_rule rule{&default_tuning(), 1, false};
    const uint64_t F = radix_fragments(D);
    const uint64_t bytes = radix_format_fraction_bytes(dp.base, D, yn, rule);
    CHECK(bytes <= guard_room);
    std::vector<uint8_t> out(64 * F + 2, 0xcd);
    sbn4::frame f(guard + guard_room - bytes, bytes);
    allocation_watch_start();
    radix_format_fraction(sbn4::exec{f}, out.data() + 1, y.data(), yn, D, dp, rule);
    CHECK(allocation_watch_stop() == 0 && f.used() == 0);
    CHECK_MSG(out[0] == 0xcd && out[64 * F + 1] == 0xcd, "radix format bounds base %u D %llu", dp.base, (unsigned long long)D);
    ++cases;
    if (D <= 30000) {
        vec x(y);
        bool same = true;
        for (uint64_t j = 0; j < D && same; ++j) same = out[1 + j] == dp.encode[mul_1(x.data(), yn, dp.base)];
        CHECK_MSG(same, "radix format exact base %u D %llu yn %zu", dp.base, (unsigned long long)D, yn);
        ++exact_cases;
        return;
    }
    // N B^yn <= y b^D < (N + 1) B^yn
    vec N(radix_int_limbs(dp.base, D));
    const uint64_t pb = radix_parse_int_bytes(dp.base, D, rule);
    sbn4::frame g(guard + guard_room - pb, pb);
    CHECK(radix_parse_int(sbn4::exec{g}, N.data(), out.data() + 1, D, dp, rule));
    const vec bD = power(dp.base, D), yb = product(y, bD);
    vec lo(yn, 0), hi(yn, 0);
    lo.insert(lo.end(), N.begin(), N.end());
    vec N1(N);
    N1.push_back(0);
    for (size_t j = 0; j < N1.size() && ++N1[j] == 0; ++j) {}
    hi.insert(hi.end(), N1.begin(), N1.end());
    CHECK_MSG(compare(lo, yb) <= 0 && compare(yb, hi) < 0, "radix format bound base %u D %llu", dp.base, (unsigned long long)D);
    ++bound_cases;
}

// A fraction of yn limbs by pattern; 4 and 5 sit one unit below / above a terminating base-b fraction c / b^m.
vec make(size_t yn, unsigned pattern, unsigned base, uint64_t m) {
    vec y(yn, 0);
    switch (pattern % 6) {
    case 0: for (auto &v : y) v = R(); break;
    case 1: for (auto &v : y) v = ~limb(0); break;
    case 2: break;
    case 3: y[yn - 1] = limb(1) << R.below(64); if (yn > 1 && R.below(2)) y[R.below(unsigned(yn))] |= 1; break;
    default: {   // c / b^m rounded to yn limbs, minus or plus one unit: y = floor(c B^yn / b^m) + (0 | 1) - (1 | 0)
        vec bm{1};
        for (uint64_t j = 0; j < m; ++j) bm.push_back(0), bm.back() = mul_1(bm.data(), bm.size() - 1, base);
        bm = trim(bm);
        // y = floor(B^yn c / b^m) with c = 1: a long division of B^yn by b^m, by digits of y (schoolbook on u128 is too
        // slow for long b^m; m is small here)
        vec num(yn + 1, 0);
        num[yn] = 1;
        vec q(yn + 1, 0);
        if (bm.size() == 1) {
            u128 r = 0;
            for (size_t j = yn + 1; j-- > 0;) {
                const u128 cur = r << 64 | num[j];
                q[j] = limb(cur / bm[0]);
                r = cur % bm[0];
            }
        } else {
            q[0] = 1;
        }
        for (size_t j = 0; j < yn; ++j) y[j] = q[j];
        if (pattern % 6 == 4) {
            for (size_t j = 0; j < yn && y[j]-- == 0; ++j) {}
        } else {
            for (size_t j = 0; j < yn && ++y[j] == 0; ++j) {}
        }
        break;
    }
    }
    return y;
}

// Integer formatting: 64 F digits with leading zeros, the first nonzero index; to 2000 limbs against repeated division by
// the base (u128 loops), beyond by parsing the digits back (plan::radix_parse_int) to a exactly.
void integer(const vec &a, const cr::DigitPlan &dp) {
    using namespace sbn4::plan;
    const size_t an = a.size();
    const mul_rule rule{&default_tuning(), 1, false};
    const uint64_t F = radix_int_fragments(dp.base, an), count = 64 * F;
    const uint64_t bytes = radix_format_int_bytes(dp.base, an, rule);
    CHECK(bytes <= guard_room);
    std::vector<uint8_t> out(count + 2, 0xcd);
    sbn4::frame f(guard + guard_room - bytes, bytes);
    allocation_watch_start();
    const size_t first = radix_format_int(sbn4::exec{f}, out.data() + 1, a.data(), an, dp, rule);
    CHECK(allocation_watch_stop() == 0 && f.used() == 0 && out[0] == 0xcd && out[count + 1] == 0xcd);
    size_t lead = 0;
    while (lead < count && out[1 + lead] == dp.encode[0]) ++lead;
    CHECK_MSG(first == lead, "radix format int first base %u an %zu", dp.base, an);
    if (an <= 2000) {
        vec q(a);
        bool same = true, zero = false;
        for (uint64_t j = count; j-- > 0 && same;) {
            u128 rem = 0;
            for (size_t i = an; i-- > 0;) {
                const u128 cur = rem << 64 | q[i];
                q[i] = limb(cur / dp.base);
                rem = cur % dp.base;
            }
            same = out[1 + j] == dp.encode[unsigned(rem)];
        }
        zero = true;
        for (auto v : q) zero = zero && !v;
        CHECK_MSG(same && zero, "radix format int exact base %u an %zu", dp.base, an);
    } else {
        const uint64_t pb = radix_parse_int_bytes(dp.base, count, rule);
        sbn4::frame g(guard + guard_room - pb, pb);
        vec back(radix_int_limbs(dp.base, count));
        CHECK(radix_parse_int(sbn4::exec{g}, back.data(), out.data() + 1, count, dp, rule));
        CHECK_MSG(compare(back, a) == 0, "radix format int round trip base %u an %zu", dp.base, an);
    }
    ++int_cases;
}
vec int_make(size_t an, unsigned pattern, unsigned base) {
    vec a(an);
    switch (pattern % 5) {
    case 0: for (auto &v : a) v = R(); break;
    case 1: for (auto &v : a) v = ~limb(0); break;
    case 2: a[an - 1] = 1; break;   // B^(an - 1)
    default: {   // base^k -+ 1 near an limbs
        vec p{1};
        while (p.size() < an || (p.size() == an && !p.back())) p.push_back(0), p.back() = mul_1(p.data(), p.size() - 1, base);
        p = trim(p);
        if (p.size() > an) {   // one step back
            u128 rem = 0;
            for (size_t i = p.size(); i-- > 0;) {
                const u128 cur = rem << 64 | p[i];
                p[i] = limb(cur / base);
                rem = cur % base;
            }
            p = trim(p);
        }
        a.assign(p.begin(), p.end());
        if (pattern % 5 == 3) {
            for (size_t j = 0; j < a.size() && a[j]-- == 0; ++j) {}
        } else {
            for (size_t j = 0; j < a.size() && ++a[j] == 0; ++j) {}
        }
        a = trim(a);
        break;
    }
    }
    if (!a.back() && a.size() > 1) a = trim(a);
    return a;
}

// The seam rule and the digit steps on synthetic inputs: every delta in [-2, 1] around both ends of b^8, and +-1 with
// wrap-around against integer arithmetic.
void seam_rule(const cr::DigitPlan &dp) {
    const uint64_t b8 = dp.b8;
    for (uint64_t f : {uint64_t(0), uint64_t(1), uint64_t(2), b8 / 2, b8 - 3, b8 - 2, b8 - 1, R() % b8})
        for (int64_t delta = -2; delta <= 1; ++delta) {
            const uint64_t o = uint64_t((int64_t(f) + delta + int64_t(b8)) % int64_t(b8));
            const int64_t s = int64_t(f) + delta;
            const int want = s < 0 ? -1 : s >= int64_t(b8) ? 1 : 0;
            CHECK_MSG(sbn4::plan::radix_seam_carry(o, f, b8) == want, "seam rule base %u f %llu delta %lld", dp.base,
                      (unsigned long long)f, (long long)delta);
        }
    for (unsigned trial = 0; trial < 64; ++trial)
        for (int dir : {1, -1}) {
            const size_t n = 1 + R.below(20);
            std::vector<unsigned> v(n);
            for (auto &d : v) d = trial == 0 ? 0 : trial == 1 ? dp.base - 1 : unsigned(R() % dp.base);
            std::vector<uint8_t> bytes(n);
            for (size_t j = 0; j < n; ++j) bytes[j] = dp.encode[v[j]];
            sbn4::plan::radix_step_digits(bytes.data(), n, dp, dir);
            // v +- 1 modulo base^n, digit by digit
            for (size_t j = n; j-- > 0;) {
                if (dir > 0) {
                    if (v[j] + 1 < dp.base) { ++v[j]; break; }
                    v[j] = 0;
                } else {
                    if (v[j]) { --v[j]; break; }
                    v[j] = dp.base - 1;
                }
            }
            bool same = true;
            for (size_t j = 0; j < n; ++j) same = same && bytes[j] == dp.encode[v[j]];
            CHECK_MSG(same, "step digits base %u dir %d", dp.base, dir);
        }
}

}  // namespace

// A team (section 8): the forked trees on w ranks give the one-rank digits byte for byte, each in a frame of exactly
// its quote on w ranks.
unsigned team_cases;
void on_team(sbn4::team *tm, unsigned w, const cr::DigitPlan &dp) {
    using namespace sbn4::plan;
    const mul_rule one_rank{&default_tuning(), 1, false}, ranks{&default_tuning(), w, false};
    for (size_t n : {size_t(900), size_t(4000), size_t(21000)}) {
        if (gate::tsan && n > 4000) break;   // the race detector: the forks, at smaller sizes
        vec y(n);
        for (auto &v : y) v = R();
        const uint64_t D = uint64_t(double(64 * n) / std::log2(double(dp.base)));
        std::vector<uint8_t> a(64 * radix_fragments(D)), b(a.size());
        for (int pass = 0; pass < 2; ++pass) {
            const mul_rule &rule = pass ? ranks : one_rank;
            const uint64_t bytes = radix_format_fraction_bytes(dp.base, D, n, rule);
            CHECK(bytes <= guard_room);
            sbn4::frame f(guard + guard_room - bytes, bytes);
            const sbn4::exec e = pass ? sbn4::exec{f, sbn4::team_view{tm, 0, w}} : sbn4::exec{f};
            (void)radix_format_fraction(e, (pass ? b : a).data(), y.data(), n, D, dp, rule);
            CHECK(f.used() == 0);
        }
        CHECK_MSG(!std::memcmp(a.data(), b.data(), size_t(D)), "radix format fraction on %u ranks, %zu limbs", w, n);
        y.back() |= 1;
        const uint64_t area = 64 * radix_int_fragments(dp.base, n);
        std::vector<uint8_t> c(area), d(area);
        size_t first[2];
        for (int pass = 0; pass < 2; ++pass) {
            const mul_rule &rule = pass ? ranks : one_rank;
            const uint64_t bytes = radix_format_int_bytes(dp.base, n, rule);
            CHECK(bytes <= guard_room);
            sbn4::frame f(guard + guard_room - bytes, bytes);
            const sbn4::exec e = pass ? sbn4::exec{f, sbn4::team_view{tm, 0, w}} : sbn4::exec{f};
            first[pass] = radix_format_int(e, (pass ? d : c).data(), y.data(), n, dp, rule);
            CHECK(f.used() == 0);
        }
        CHECK_MSG(first[0] == first[1] && !std::memcmp(c.data(), d.data(), size_t(area)), "radix format int on %u ranks, %zu limbs", w,
                  n);
        team_cases += 2;
    }
}

int main() {
    const double t0 = gate::seconds();
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;
    CHECK(reg.create(o).ok());
    guard = static_cast<uint8_t *>(mmap(nullptr, guard_room + 4096, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    CHECK(guard != MAP_FAILED && mprotect(guard + guard_room, 4096, PROT_NONE) == 0);
    const bool slow = gate::asan || gate::tsan;
    for (unsigned base : {3u, 5u, 7u, 10u, 12u, 36u, 63u}) {
        cr::DigitPlan values{}, text{};
        CHECK(cr::digit_plan_init(values, base, nullptr));
        CHECK(cr::digit_plan_init(text, base, reinterpret_cast<const uint8_t *>(alphabet)));
        seam_rule(values);
        seam_rule(text);
        for (uint64_t D = 1; D <= 200; ++D)
            for (unsigned pattern = 0; pattern < 6; ++pattern) {
                const size_t yn = 1 + size_t((D + pattern) % 5);
                one(make(yn, pattern, base, 1 + D % 7), D, pattern % 2 ? text : values);
            }
        for (size_t an = 1; an <= 40; ++an)
            for (unsigned pattern = 0; pattern < 5; ++pattern) integer(int_make(an, pattern, base), pattern % 2 ? text : values);
        integer(vec{0}, values);
        for (size_t an : {size_t(63), size_t(64), size_t(100), size_t(257), size_t(1000)})
            for (unsigned pattern = 0; pattern < 5; ++pattern) integer(int_make(an, pattern, base), text);
        if (base == 10)   // the reciprocal table's roots (F <= 40 fragments, to about 133 limbs) and the edge past it
            for (size_t an = 41; an <= 140; ++an) integer(int_make(an, an % 2, base), an % 3 ? text : values);
        for (uint64_t F : {3u, 7u, 16u, 17u, 31u, 33u, 64u, 100u})
            for (int64_t d : {-1, 0, 1})
                for (unsigned pattern = 0; pattern < 6; ++pattern) {
                    const uint64_t D = 64 * F + uint64_t(d);
                    const size_t yn = size_t(D * 6 / 64 + 2 + pattern);
                    one(make(yn, pattern, base, 3), D, text);
                }
    }
    cr::DigitPlan ascii{};
    CHECK(cr::digit_plan_init(ascii, 10, reinterpret_cast<const uint8_t *>("0123456789")));
    for (int i = 40; i <= (slow ? 56 : 80); ++i) {   // quarter octaves 2^10 .. 2^20 digits, decimal
        const uint64_t D = uint64_t(std::llround(std::pow(2.0, i / 4.0)));
        for (unsigned pattern : {0u, 1u, 4u}) {
            const size_t yn = size_t(double(D) * std::log2(10.0) / 64) + 2;
            one(make(yn, pattern, 10, 2), D, ascii);
        }
    }
    for (size_t an : {size_t(3000), size_t(12000), size_t(50000)})   // large integers, decimal, by the round trip
        for (unsigned pattern : {0u, 1u, 3u}) integer(int_make(an, pattern, 10), ascii);
    {   // teams of 2, 3 and 4 ranks (the gate's CPUs)
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        const unsigned most = cpus.size() >= 4 ? 4 : unsigned(cpus.size());
        if (most >= 2 && !gate::asan) {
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
            CHECK(cr::digit_plan_init(b36, 36, nullptr));
            for (unsigned w = 2; w <= most; ++w) on_team(tm, w, w == 3 ? b36 : dec);
            sbn4::team_destroy(tm);
        }
    }
    std::printf("radix_format_gate: %u fractions formatted (%u exact digit by digit, %u by the round-trip bound), %u integers; "
                "%.2f s; %u on teams\n", cases, exact_cases, bound_cases, int_cases, gate::seconds() - t0, team_cases);
    CHECK(exact_cases && (bound_cases || slow) && int_cases);   // sanitizers stop below the round-trip sizes
    return gate::finish("radix_format_gate");
}
